/* midge.c — tiny engine, immense models.
 *
 * Spec-driven CPU inference for MoE transformers whose routed experts are
 * streamed from disk via mmap (the OS page cache is the expert cache), while
 * the dense trunk stays hot. First-class target: openai/gpt-oss-20b/120b.
 *
 * Design notes:
 *  - decode is strictly S=1 (prefill feeds tokens one at a time): simple,
 *    correct, and the disk — not the batch — is the bottleneck on the target
 *    hardware anyway. Batched prefill is a roadmap item.
 *  - all math in f32; KV cache stored f16; weights dequantized on use.
 *  - the engine speaks token IDs only. Tokenization, chat templating and the
 *    OpenAI-style CLI live in the Python shell (./midge).
 *
 * Protocol (stdin/stdout, line-based):
 *   stdin:  "ids: 1 2 3 ..."   append tokens to the context (prefill)
 *           "gen: N"           generate up to N tokens from current context
 *           "tf: 1 2 3"        teacher-force; print last-position logits
 *           "tfall: 1 2 3"     teacher-force; print logits at every position
 *           "set: T P [seed]"  retune sampling (temp/top-p) keeping context
 *   stdout: "T <id>"           one generated token
 *           "L <v0> <v1> ..."  logits row
 *           "DONE <prompt_toks> <gen_toks> <seconds> <expert_loads>"
 *   stderr: "# ..." diagnostics
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdarg.h>
#include <math.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#else
static int omp_get_max_threads(void) { return 1; }
#endif
#include <errno.h>
#include "mjson.h"
#include "mten.h"
#include "mkern.h"

#define BATCH_MAX 64
#define MAX_TOPK 16

typedef struct {
    int64_t hidden, vocab, ffn;
    int n_layers, n_heads, n_kv_heads, head_dim;
    int n_experts, top_k;
    float alpha, limit;          /* clamped-swiglu params */
    int act_plain;               /* 1 = plain SwiGLU (silu(g)*u), 0 = gpt-oss clamp */
    int router_norm;             /* 1 = softmax over selected; 0 = full-softmax weights */
    int qk_norm;                 /* per-head RMSNorm on q,k before RoPE */
    int sliding_window;
    int sinks;
    float norm_eps;
    float rope_theta;
    int yarn;                    /* 0 = plain rope */
    float yarn_factor, yarn_beta_fast, yarn_beta_slow;
    int yarn_orig_ctx, yarn_truncate;
    float attn_scale;
    int *layer_sliding;          /* per layer: 1 = sliding attention */
} Spec;

typedef struct PI_s { float p; int i; } PI;

typedef struct {
    Spec s;
    WFile dense, experts;
    WExLayout exl;
    /* dense tensors */
    WT embed, lm_head;
    const float *final_norm;
    WT *wq, *wk, *wv, *wo, *router_w;          /* per layer */
    const float **bq, **bk, **bv, **bo, **router_b;
    const float **attn_norm, **mlp_norm, **sink;
    const float **qn, **kn;                     /* qk-norm weights [head_dim] */
    float *bx, *bxb, *bw;                       /* batched-prefill scratch */
    int *bsel;
    /* runtime */
    int ctx;
    uint16_t **kc, **vc;         /* per layer f16 KV; sliding layers use ring of window slots */
    int pos;                     /* tokens consumed so far */
    float *x, *xb, *q, *k, *v, *ao, *att, *hb, *hb2, *moe, *rl, *logits, *probs;
    float *rope_cos, *rope_sin;  /* [ctx][head_dim/2] */
    uint32_t *usage;             /* [n_layers][n_experts] */
    PI *pi;                      /* [vocab] sampling scratch, allocated once */
    uint64_t expert_loads;
    char dir[1024];
} Model;

/* F11: every allocation is checked. A machine deliberately running a
   model larger than RAM is exactly where malloc failure is plausible,
   and an unchecked NULL turns that into a segfault instead of a
   diagnostic. */
static void *xalloc(size_t n, int zero, const char *what) {
    void *p = zero ? calloc(1, n) : malloc(n);
    if (!p && n) {
        fprintf(stderr, "# out of memory allocating %zu bytes for %s\n", n, what);
        exit(5);
    }
    return p;
}
#define XM(n, what) xalloc((size_t)(n), 0, what)
#define XC(n, what) xalloc((size_t)(n), 1, what)

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* ------------------------------------------------------------------ spec */
static void spec_validate(Spec *s);

static void spec_load(Spec *s, WJ *j) {
    memset(s, 0, sizeof(*s));
    s->hidden = (int64_t)wj_numd(j, "hidden", 0);
    s->vocab = (int64_t)wj_numd(j, "vocab", 0);
    s->n_layers = (int)wj_numd(j, "n_layers", 0);
    s->n_heads = (int)wj_numd(j, "n_heads", 0);
    s->n_kv_heads = (int)wj_numd(j, "n_kv_heads", 0);
    s->head_dim = (int)wj_numd(j, "head_dim", 64);
    s->norm_eps = (float)wj_numd(j, "norm_eps", 1e-5);
    WJ *moe = wj_get(j, "moe");
    s->ffn = (int64_t)wj_numd(moe, "ffn", 0);
    s->n_experts = (int)wj_numd(moe, "experts", 0);
    s->top_k = (int)wj_numd(moe, "top_k", 0);
    s->alpha = (float)wj_numd(moe, "alpha", 1.702);
    s->limit = (float)wj_numd(moe, "limit", 7.0);
    const char *act = wj_strd(moe, "act", "swiglu_clamp");
    s->act_plain = act && !strcmp(act, "swiglu");
    s->router_norm = (int)wj_numd(moe, "router_norm", 1);
    WJ *attn = wj_get(j, "attn");
    s->sliding_window = (int)wj_numd(attn, "sliding_window", 0);
    s->sinks = (int)wj_numd(attn, "sinks", 0);
    s->qk_norm = (int)wj_numd(attn, "qk_norm", 0);
    s->attn_scale = (float)wj_numd(attn, "scale", 1.0 / sqrt((double)s->head_dim));
    /* Validate before the first spec-sized allocation: n_layers reaches
       calloc here, and an unchecked NULL would be dereferenced by the
       loop below. */
    spec_validate(s);
    s->layer_sliding = (int *)XC((size_t)s->n_layers * sizeof(int), "layer_sliding");
    WJ *lt = wj_get(attn, "layer_types");
    for (int i = 0; i < s->n_layers; i++) {
        WJ *e = wj_at(lt, i);
        s->layer_sliding[i] = e && e->str && strstr(e->str, "sliding") != NULL;
    }
    WJ *rope = wj_get(j, "rope");
    s->rope_theta = (float)wj_numd(rope, "theta", 10000.0);
    WJ *y = wj_get(rope, "yarn");
    if (y && y->type == 'o') {
        s->yarn = 1;
        s->yarn_factor = (float)wj_numd(y, "factor", 1.0);
        s->yarn_beta_fast = (float)wj_numd(y, "beta_fast", 32.0);
        s->yarn_beta_slow = (float)wj_numd(y, "beta_slow", 1.0);
        s->yarn_orig_ctx = (int)wj_numd(y, "orig_ctx", 4096);
        s->yarn_truncate = (int)wj_numd(y, "truncate", 0);
    }
}

/* Reject specs the engine cannot execute safely.
 *
 * Spec values are NOT trusted input: they are derived from the source
 * checkpoint's config.json (tools/spec_from_hf.py copies e.g.
 * num_experts_per_tok straight through), so a model published by anyone
 * else decides them. Every field that sizes a buffer or divides is
 * bounded here, before it can reach a kernel. */
static void spec_bad(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    fprintf(stderr, "# invalid spec: "); vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n"); va_end(ap);
    exit(3);
}

static void spec_validate(Spec *s) {
    if (s->hidden < 1)    spec_bad("hidden must be >= 1 (got %lld)", (long long)s->hidden);
    if (s->vocab < 1)     spec_bad("vocab must be >= 1 (got %lld)", (long long)s->vocab);
    if (s->ffn < 1)       spec_bad("moe.ffn must be >= 1 (got %lld)", (long long)s->ffn);
    if (s->n_layers < 1 || s->n_layers > (1 << 16))
        spec_bad("n_layers must be 1..%d (got %d)", 1 << 16, s->n_layers);
    if (s->n_experts < 1) spec_bad("moe.experts must be >= 1 (got %d)", s->n_experts);

    /* routing: sel[]/val[]/w[] are MAX_TOPK-sized, and a top_k above
       n_experts would leave unfilled slots holding expert id -1 */
    if (s->top_k < 1 || s->top_k > MAX_TOPK)
        spec_bad("moe.top_k must be 1..%d (got %d) — this engine's MAX_TOPK is %d",
                 MAX_TOPK, s->top_k, MAX_TOPK);
    if (s->top_k > s->n_experts)
        spec_bad("moe.top_k (%d) exceeds moe.experts (%d)", s->top_k, s->n_experts);

    /* attention: nh/nkv is a divide, and RoPE splits head_dim in half */
    if (s->n_heads < 1)    spec_bad("n_heads must be >= 1 (got %d)", s->n_heads);
    if (s->n_kv_heads < 1) spec_bad("n_kv_heads must be >= 1 (got %d)", s->n_kv_heads);
    if (s->head_dim < 2)   spec_bad("head_dim must be >= 2 (got %d)", s->head_dim);
    if (s->head_dim % 2)   spec_bad("head_dim must be even for RoPE (got %d)", s->head_dim);
    if (s->n_heads % s->n_kv_heads)
        spec_bad("n_heads (%d) must be a multiple of n_kv_heads (%d) for GQA",
                 s->n_heads, s->n_kv_heads);
    if (s->sliding_window < 0)
        spec_bad("attn.sliding_window must be >= 0 (got %d)", s->sliding_window);

    /* keep the derived buffer sizes inside a sane envelope so that
       hidden*ffn style products cannot overflow later arithmetic */
    const int64_t DIM_MAX = 1 << 20;
    if (s->hidden > DIM_MAX) spec_bad("hidden %lld exceeds the %lld limit", (long long)s->hidden, (long long)DIM_MAX);
    if (s->ffn > DIM_MAX)    spec_bad("moe.ffn %lld exceeds the %lld limit", (long long)s->ffn, (long long)DIM_MAX);
    if ((int64_t)s->n_heads * s->head_dim > DIM_MAX)
        spec_bad("n_heads * head_dim exceeds the %lld limit", (long long)DIM_MAX);
}

/* YaRN rope tables — must match tools/reference.py rope() exactly */
static void rope_init(Model *m) {
    Spec *s = &m->s;
    int hd = s->head_dim, half = hd / 2;
    m->rope_cos = (float *)XM((size_t)m->ctx * half * 4, "rope_cos");
    m->rope_sin = (float *)XM((size_t)m->ctx * half * 4, "rope_sin");
    double *inv = (double *)XM(half * sizeof(double), "rope inv_freq");
    double mscale = 1.0;
    for (int i = 0; i < half; i++)
        inv[i] = 1.0 / pow((double)s->rope_theta, (double)(2 * i) / hd);
    if (s->yarn) {
        double f = s->yarn_factor, base = s->rope_theta, orig = s->yarn_orig_ctx;
        double low = hd * log(orig / (s->yarn_beta_fast * 2.0 * M_PI)) / (2.0 * log(base));
        double high = hd * log(orig / (s->yarn_beta_slow * 2.0 * M_PI)) / (2.0 * log(base));
        if (s->yarn_truncate) { low = floor(low); high = ceil(high); }
        if (low < 0) low = 0;
        if (high > hd - 1) high = hd - 1;
        if (high == low) high = low + 0.001;
        for (int i = 0; i < half; i++) {
            double extrap = inv[i];
            double interp = inv[i] / f;
            double ramp = ((double)i - low) / (high - low);
            if (ramp < 0) ramp = 0;
            if (ramp > 1) ramp = 1;
            double mask = 1.0 - ramp;              /* 1 = keep extrapolation (high freq) */
            inv[i] = interp * (1.0 - mask) + extrap * mask;
        }
        mscale = 0.1 * log(f) + 1.0;
    }
    for (int p = 0; p < m->ctx; p++)
        for (int i = 0; i < half; i++) {
            double a = (double)p * inv[i];
            m->rope_cos[(size_t)p * half + i] = (float)(cos(a) * mscale);
            m->rope_sin[(size_t)p * half + i] = (float)(sin(a) * mscale);
        }
    free(inv);
}

static void rope_apply(Model *m, float *vec, int n_heads_v, int pos) {
    int hd = m->s.head_dim, half = hd / 2;
    const float *co = m->rope_cos + (size_t)pos * half;
    const float *si = m->rope_sin + (size_t)pos * half;
    for (int h = 0; h < n_heads_v; h++) {
        float *v = vec + (size_t)h * hd;
        for (int i = 0; i < half; i++) {
            float a = v[i], b = v[i + half];
            v[i] = a * co[i] - b * si[i];
            v[i + half] = b * co[i] + a * si[i];
        }
    }
}

/* ------------------------------------------------------------- load model */
/* Vectors are read for exactly `want` floats by wk_addbias/wk_rmsnorm, so
   a short one is an out-of-bounds read even when its own bytes are in
   range — it just borrows whatever tensor happens to sit after it. */
static const float *need_vec_n(WFile *f, const char *name, int64_t want) {
    WT t;
    if (wt_dense(f, name, &t) != 0) { fprintf(stderr, "# missing tensor %s\n", name); exit(3); }
    if (t.dt != DT_F32) { fprintf(stderr, "# tensor %s must be f32\n", name); exit(3); }
    if (t.cols != 0) {
        fprintf(stderr, "# tensor %s must be 1-D, got a [%lld,%lld] matrix\n",
                name, (long long)t.rows, (long long)t.cols);
        exit(3);
    }
    if (t.rows != want) {
        fprintf(stderr, "# vector %s has %lld entries but the spec requires %lld\n",
                name, (long long)t.rows, (long long)want);
        exit(3);
    }
    return (const float *)t.data;
}

static void need_mat(WFile *f, const char *name, WT *t) {
    if (wt_dense(f, name, t) != 0) { fprintf(stderr, "# missing tensor %s\n", name); exit(3); }
}

/* F2: the container declares tensor shapes; the spec sizes the buffers
   they are read into. If the two disagree the copy overruns, so this is
   checked for every tensor before any of them is touched. */
static void need_shape(const char *name, int64_t rows, int64_t want_rows,
                       int64_t cols, int64_t want_cols) {
    if (rows != want_rows || cols != want_cols) {
        fprintf(stderr, "# tensor %s has shape [%lld,%lld] but the spec requires "
                        "[%lld,%lld]\n", name, (long long)rows, (long long)cols,
                        (long long)want_rows, (long long)want_cols);
        exit(3);
    }
}

static void model_load(Model *m, const char *dir, int ctx) {
    snprintf(m->dir, sizeof(m->dir), "%s", dir);
    char p[1200];
    fprintf(stderr, "# loading %s\n", dir); fflush(stderr);
    snprintf(p, sizeof(p), "%s/dense.midge", dir);
    if (wf_open(&m->dense, p) != 0) { fprintf(stderr, "# cannot open %s: %s\n", p, strerror(errno)); exit(2); }
    snprintf(p, sizeof(p), "%s/experts.midge", dir);
    if (wf_open(&m->experts, p) != 0) { fprintf(stderr, "# cannot open %s: %s\n", p, strerror(errno)); exit(2); }
    fprintf(stderr, "# mapped experts (%.1f GB)\n", m->experts.size / 1e9); fflush(stderr);
    madvise(m->experts.map, m->experts.size, MADV_RANDOM);

    WJ *spec = wj_get(m->dense.hdr, "spec");
    if (!spec) { fprintf(stderr, "# dense.midge has no embedded spec\n"); exit(3); }
    spec_load(&m->s, spec);
    Spec *s = &m->s;

    const char *edt = wj_strd(m->experts.hdr, "dt", "?");
    int dt = wt_dt(edt);
    if (dt < 0) { fprintf(stderr, "# bad experts dtype %s\n", edt); exit(3); }
    wt_expert_layout(&m->exl, dt, s->hidden, s->ffn, s->n_experts);
    size_t total = (size_t)s->n_layers * m->exl.layer_stride;
    if (m->experts.base + total > m->experts.map + m->experts.size) {
        fprintf(stderr, "# experts.midge too small: need %zu data bytes\n", total); exit(3);
    }

    need_mat(&m->dense, "embed", &m->embed);
    need_mat(&m->dense, "lm_head", &m->lm_head);
    m->final_norm = need_vec_n(&m->dense, "final_norm", s->hidden);
    /* F2: a tensor whose declared shape disagrees with the spec would be
       copied into a spec-sized buffer — check before anything reads it. */
    need_shape("embed",   m->embed.rows,   s->vocab,  m->embed.cols,   s->hidden);
    need_shape("lm_head", m->lm_head.rows, s->vocab,  m->lm_head.cols, s->hidden);

    int L = s->n_layers;
    m->wq = XC(L * sizeof(WT), "wq"); m->wk = XC(L * sizeof(WT), "wk");
    m->wv = XC(L * sizeof(WT), "wv"); m->wo = XC(L * sizeof(WT), "wo");
    m->router_w = XC(L * sizeof(WT), "router_w");
    m->bq = XC(L * sizeof(void *), "bq"); m->bk = XC(L * sizeof(void *), "bk");
    m->bv = XC(L * sizeof(void *), "bv"); m->bo = XC(L * sizeof(void *), "bo");
    m->router_b = XC(L * sizeof(void *), "router_b");
    m->qn = XC(L * sizeof(void *), "q_norm");
    m->kn = XC(L * sizeof(void *), "k_norm");
    m->bx = XM((size_t)BATCH_MAX * s->hidden * 4, "prefill x");
    m->bxb = XM((size_t)BATCH_MAX * s->hidden * 4, "prefill xb");
    m->bw = XM((size_t)BATCH_MAX * MAX_TOPK * 4, "prefill weights");
    m->bsel = XM((size_t)BATCH_MAX * MAX_TOPK * sizeof(int), "prefill sel");
    m->attn_norm = XC(L * sizeof(void *), "attn_norm"); m->mlp_norm = XC(L * sizeof(void *), "mlp_norm");
    m->sink = XC(L * sizeof(void *), "sinks");
    const int64_t q_out = (int64_t)s->n_heads * s->head_dim;
    const int64_t kv_out = (int64_t)s->n_kv_heads * s->head_dim;
    for (int i = 0; i < L; i++) {
        char n[64];
        /* Every dense tensor is checked against the spec that sizes the
           buffer it feeds: matrices by shape, vectors by length. Both
           directions matter — a *short* vector is an out-of-bounds read
           even though its own bytes are inside the file. */
        #define GETM(field, fmt, R, C) \
            snprintf(n, sizeof(n), fmt, i); need_mat(&m->dense, n, &m->field[i]); \
            need_shape(n, m->field[i].rows, (R), m->field[i].cols, (C));
        #define GETV(field, fmt, N) \
            snprintf(n, sizeof(n), fmt, i); m->field[i] = need_vec_n(&m->dense, n, (N));
        GETM(wq, "L%d.attn.q", q_out,     s->hidden);
        GETM(wk, "L%d.attn.k", kv_out,    s->hidden);
        GETM(wv, "L%d.attn.v", kv_out,    s->hidden);
        GETM(wo, "L%d.attn.o", s->hidden, q_out);
        GETV(bq, "L%d.attn.q_b", q_out);  GETV(bk, "L%d.attn.k_b", kv_out);
        GETV(bv, "L%d.attn.v_b", kv_out); GETV(bo, "L%d.attn.o_b", s->hidden);
        GETV(attn_norm, "L%d.attn.norm", s->hidden);
        GETV(mlp_norm, "L%d.mlp.norm", s->hidden);
        GETM(router_w, "L%d.router.w", s->n_experts, s->hidden);
        GETV(router_b, "L%d.router.b", s->n_experts);
        if (s->sinks) { GETV(sink, "L%d.attn.sinks", s->n_heads); }
        if (s->qk_norm) { GETV(qn, "L%d.attn.q_norm", s->head_dim);
                          GETV(kn, "L%d.attn.k_norm", s->head_dim); }
        #undef GETM
        #undef GETV
    }

    /* runtime buffers */
    m->ctx = ctx;
    rope_init(m);
    int kv_dim = s->n_kv_heads * s->head_dim;
    int q_dim = s->n_heads * s->head_dim;
    m->kc = XC(L * sizeof(void *), "kv cache index"); m->vc = XC(L * sizeof(void *), "kv cache index");
    for (int i = 0; i < L; i++) {
        int cap = s->layer_sliding[i] && s->sliding_window > 0 && s->sliding_window < ctx
                  ? s->sliding_window : ctx;
        m->kc[i] = XM((size_t)cap * kv_dim * 2, "k cache");
        m->vc[i] = XM((size_t)cap * kv_dim * 2, "v cache");
    }
    m->x = XM(s->hidden * 4, "x"); m->xb = XM(s->hidden * 4, "xb");
    m->q = XM(q_dim * 4, "q"); m->k = XM(kv_dim * 4, "k"); m->v = XM(kv_dim * 4, "v");
    m->ao = XM(q_dim * 4, "attn out");
    m->att = XM((size_t)s->n_heads * ctx * 4, "attn scores");
    m->hb = XM(s->ffn * 4, "ffn buf"); m->hb2 = XM(s->ffn * 4, "ffn buf2");
    m->moe = XM(s->hidden * 4, "moe acc");
    m->rl = XM(s->n_experts * 4, "router logits");
    m->logits = XM(s->vocab * 4, "logits");
    m->probs = XM(s->vocab * 4, "probs");
    m->pi = XM((size_t)s->vocab * sizeof(PI), "sampling heap");
    m->usage = XC((size_t)L * s->n_experts * 4, "usage histogram");
    m->pos = 0;

    /* accumulate prior usage histogram if present */
    snprintf(p, sizeof(p), "%s/usage.bin", dir);
    FILE *uf = fopen(p, "rb");
    if (uf) {
        if (fread(m->usage, 4, (size_t)L * s->n_experts, uf) != (size_t)L * s->n_experts)
            memset(m->usage, 0, (size_t)L * s->n_experts * 4);
        fclose(uf);
    }
}

static void usage_save(Model *m) {
    char p[1200];
    snprintf(p, sizeof(p), "%s/usage.bin", m->dir);
    FILE *f = fopen(p, "wb");
    if (!f) return;
    fwrite(m->usage, 4, (size_t)m->s.n_layers * m->s.n_experts, f);
    fclose(f);
}

typedef struct { uint32_t c; int i; } CI;
static int ci_cmp(const void *a, const void *b) {
    uint32_t ca = ((const CI *)a)->c, cb = ((const CI *)b)->c;
    return ca < cb ? 1 : ca > cb ? -1 : 0;
}

/* warm the hottest experts into page cache, up to `gb` gigabytes */
static void preload_hot(Model *m, double gb) {
    if (gb <= 0) return;
    Spec *s = &m->s;
    int n = s->n_layers * s->n_experts;
    int *idx = XM((size_t)n * sizeof(int), "preload index");
    for (int i = 0; i < n; i++) idx[i] = i;
    /* simple selection by count, descending (insertion into budget) */
    uint32_t *u = m->usage;
    /* sort idx by u desc (qsort with global not reentrant; use comparator via wrapper array) */
    CI *ci = XM((size_t)n * sizeof(CI), "preload counts");
    for (int i = 0; i < n; i++) { ci[i].c = u[i]; ci[i].i = i; }
    qsort(ci, n, sizeof(CI), ci_cmp);
    size_t budget = (size_t)(gb * 1e9), used = 0, stride = m->exl.expert_stride;
    volatile uint8_t sink = 0;
    int warmed = 0;
    for (int i = 0; i < n && used + stride <= budget; i++) {
        if (ci[i].c == 0) break;
        int layer = ci[i].i / s->n_experts, e = ci[i].i % s->n_experts;
        uint8_t *base = m->experts.base + (size_t)layer * m->exl.layer_stride + (size_t)e * stride;
        madvise(base, stride, MADV_WILLNEED);
        for (size_t o = 0; o < stride; o += 4096) sink ^= base[o];
        used += stride; warmed++;
    }
    (void)sink;
    fprintf(stderr, "# preloaded %d hot experts (%.2f GB)\n", warmed, used / 1e9);
    free(ci); free(idx);
}

/* ---------------------------------------------------------------- forward */
static void attention(Model *m, int layer, int pos) {
    Spec *s = &m->s;
    int hd = s->head_dim, nh = s->n_heads, nkv = s->n_kv_heads;
    int kv_dim = nkv * hd, gq = nh / nkv;
    int sliding = s->layer_sliding[layer] && s->sliding_window > 0 && s->sliding_window < m->ctx;
    int cap = sliding ? s->sliding_window : m->ctx;

    wk_rmsnorm(m->x, m->attn_norm[layer], m->xb, s->hidden, s->norm_eps);
    wk_matvec(&m->wq[layer], m->xb, m->q); wk_addbias(m->q, m->bq[layer], (int64_t)nh * hd);
    wk_matvec(&m->wk[layer], m->xb, m->k); wk_addbias(m->k, m->bk[layer], kv_dim);
    wk_matvec(&m->wv[layer], m->xb, m->v); wk_addbias(m->v, m->bv[layer], kv_dim);
    if (s->qk_norm) {              /* per-head RMSNorm on q,k before RoPE */
        for (int h = 0; h < nh; h++)
            wk_rmsnorm(m->q + (size_t)h * hd, m->qn[layer], m->q + (size_t)h * hd,
                       hd, s->norm_eps);
        for (int h = 0; h < nkv; h++)
            wk_rmsnorm(m->k + (size_t)h * hd, m->kn[layer], m->k + (size_t)h * hd,
                       hd, s->norm_eps);
    }
    rope_apply(m, m->q, nh, pos);
    rope_apply(m, m->k, nkv, pos);

    int slot = pos % cap;
    uint16_t *kc = m->kc[layer], *vc = m->vc[layer];
    for (int i = 0; i < kv_dim; i++) {
        kc[(size_t)slot * kv_dim + i] = wk_to_f16(m->k[i]);
        vc[(size_t)slot * kv_dim + i] = wk_to_f16(m->v[i]);
    }

    int nctx = pos + 1 < cap ? pos + 1 : cap;   /* entries valid in cache */
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < nh; h++) {
        float *sc = m->att + (size_t)h * m->ctx;  /* per-head scratch */
        const float *qh = m->q + (size_t)h * hd;
        int kh = h / gq;
        float mx = -1e30f;
        for (int t = 0; t < nctx; t++) {
            const uint16_t *kt = kc + (size_t)t * kv_dim + (size_t)kh * hd;
            float d = wk_dot_f16(qh, kt, hd) * s->attn_scale;
            sc[t] = d;
            if (d > mx) mx = d;
        }
        float sinkv = s->sinks ? m->sink[layer][h] : -1e30f;
        if (sinkv > mx) mx = sinkv;
        float denom = s->sinks ? expf(sinkv - mx) : 0.f;
        for (int t = 0; t < nctx; t++) { sc[t] = expf(sc[t] - mx); denom += sc[t]; }
        float inv = 1.0f / denom;
        float *out = m->ao + (size_t)h * hd;
        memset(out, 0, hd * 4);
        for (int t = 0; t < nctx; t++) {
            float w = sc[t] * inv;
            const uint16_t *vt = vc + (size_t)t * kv_dim + (size_t)kh * hd;
            for (int i = 0; i < hd; i++) out[i] += w * wt_f16(vt[i]);
        }
    }
    /* o proj + residual */
    wk_matvec(&m->wo[layer], m->ao, m->xb);
    wk_addbias(m->xb, m->bo[layer], s->hidden);
    for (int64_t i = 0; i < s->hidden; i++) m->x[i] += m->xb[i];
}

/* top-k routing for the (already attention-updated) residual x.
   Writes normalized weights + expert ids; input is the raw residual. */
static void route_topk(Model *m, int layer, const float *x, float *xb,
                       int *sel, float *w) {
    Spec *s = &m->s;
    wk_rmsnorm(x, m->mlp_norm[layer], xb, s->hidden, s->norm_eps);
    wk_matvec(&m->router_w[layer], xb, m->rl);
    wk_addbias(m->rl, m->router_b[layer], s->n_experts);
    int k = s->top_k;                /* spec_validate(): 1 <= k <= min(MAX_TOPK, n_experts) */
    float val[MAX_TOPK];
    for (int j = 0; j < k; j++) { val[j] = -1e30f; sel[j] = -1; }
    for (int e = 0; e < s->n_experts; e++) {
        float v = m->rl[e];
        for (int j = 0; j < k; j++) {
            if (v > val[j]) {
                for (int q = k - 1; q > j; q--) { val[q] = val[q-1]; sel[q] = sel[q-1]; }
                val[j] = v; sel[j] = e;
                break;
            }
        }
    }
    for (int j = 0; j < k; j++)      /* defence in depth: never emit expert -1 */
        if (sel[j] < 0) { sel[j] = 0; val[j] = -1e30f; }
    float mx = val[0], den = 0.f;
    if (s->router_norm) {
        for (int i = 0; i < k; i++) { w[i] = expf(val[i] - mx); den += w[i]; }
        for (int i = 0; i < k; i++) w[i] /= den;
    } else {
        float fmx = m->rl[0];
        for (int e = 1; e < s->n_experts; e++) if (m->rl[e] > fmx) fmx = m->rl[e];
        float fden = 0.f;
        for (int e = 0; e < s->n_experts; e++) fden += expf(m->rl[e] - fmx);
        for (int i = 0; i < k; i++) w[i] = expf(val[i] - fmx) / fden;
    }
}

/* one expert's contribution: xb (normed) -> += weight * down(act(gate,up)) */
static void expert_apply(Model *m, int layer, int e, const float *xb,
                         float weight, float *x_out) {
    Spec *s = &m->s;
    if (e < 0 || e >= s->n_experts) return;
    m->usage[(size_t)layer * s->n_experts + e]++;
    m->expert_loads++;
    WT gate, up, down; const float *bg, *bu, *bd;
    wt_expert(&m->experts, &m->exl, layer, e, 0, &gate, &bg);
    wt_expert(&m->experts, &m->exl, layer, e, 1, &up, &bu);
    wt_expert(&m->experts, &m->exl, layer, e, 2, &down, &bd);
    wk_matvec(&gate, xb, m->hb);  wk_addbias(m->hb, bg, s->ffn);
    wk_matvec(&up, xb, m->hb2);   wk_addbias(m->hb2, bu, s->ffn);
    if (s->act_plain) {
        for (int64_t j = 0; j < s->ffn; j++) {
            float g = m->hb[j];
            m->hb[j] = g / (1.0f + expf(-g)) * m->hb2[j];
        }
    } else {
        for (int64_t j = 0; j < s->ffn; j++) {
            float g = m->hb[j], u = m->hb2[j];
            if (g > s->limit) g = s->limit;
            if (u > s->limit) u = s->limit;
            if (u < -s->limit) u = -s->limit;
            float act = g / (1.0f + expf(-s->alpha * g));
            m->hb[j] = act * (u + 1.0f);
        }
    }
    wk_matvec(&down, m->hb, m->moe);
    wk_addbias(m->moe, bd, s->hidden);
    for (int64_t j = 0; j < s->hidden; j++)
        x_out[j] += weight * m->moe[j];
}

static void moe(Model *m, int layer) {
    Spec *s = &m->s;
    wk_rmsnorm(m->x, m->mlp_norm[layer], m->xb, s->hidden, s->norm_eps);
    wk_matvec(&m->router_w[layer], m->xb, m->rl);
    wk_addbias(m->rl, m->router_b[layer], s->n_experts);

    /* top-k selection, then softmax over the selected logits */
    int sel[MAX_TOPK]; float val[MAX_TOPK];
    int k = s->top_k;
    for (int i = 0; i < k; i++) { sel[i] = -1; val[i] = -1e30f; }
    for (int e = 0; e < s->n_experts; e++) {
        float v = m->rl[e];
        if (v > val[k - 1]) {
            int j = k - 1;
            while (j > 0 && val[j - 1] < v) { val[j] = val[j - 1]; sel[j] = sel[j - 1]; j--; }
            val[j] = v; sel[j] = e;
        }
    }
    /* async prefetch: tell the kernel about ALL selected experts before
       computing the first, so disk readahead overlaps compute instead of
       page faults serializing with it. Advisory + idempotent when warm.
       MIDGE_NO_PREFETCH=1 disables (for A/B measurement). */
    static int no_prefetch = -1;
    if (no_prefetch < 0) no_prefetch = getenv("MIDGE_NO_PREFETCH") != NULL;
    if (!no_prefetch) {
        for (int i = 0; i < k; i++) {
            if (sel[i] < 0 || sel[i] >= s->n_experts) continue;
            uint8_t *base = m->experts.base
                + (size_t)layer * m->exl.layer_stride
                + (size_t)sel[i] * m->exl.expert_stride;
            madvise(base, m->exl.expert_stride, MADV_WILLNEED);
        }
    }

    float mx = val[0], den = 0.f, w[MAX_TOPK];
    if (s->router_norm) {          /* softmax over the selected logits */
        for (int i = 0; i < k; i++) { w[i] = expf(val[i] - mx); den += w[i]; }
        for (int i = 0; i < k; i++) w[i] /= den;
    } else {                       /* weights from full softmax, unnormalized */
        float fmx = m->rl[0];
        for (int e = 1; e < s->n_experts; e++) if (m->rl[e] > fmx) fmx = m->rl[e];
        float fden = 0.f;
        for (int e = 0; e < s->n_experts; e++) fden += expf(m->rl[e] - fmx);
        for (int i = 0; i < k; i++) w[i] = expf(val[i] - fmx) / fden;
    }

    memset(m->moe, 0, (size_t)s->hidden * 4);
    for (int i = 0; i < k; i++) {
        int e = sel[i];
        if (e < 0 || e >= s->n_experts) continue;   /* never index expert -1 */
        m->usage[(size_t)layer * s->n_experts + e]++;
        m->expert_loads++;
        WT gate, up, down; const float *bg, *bu, *bd;
        wt_expert(&m->experts, &m->exl, layer, e, 0, &gate, &bg);
        wt_expert(&m->experts, &m->exl, layer, e, 1, &up, &bu);
        wt_expert(&m->experts, &m->exl, layer, e, 2, &down, &bd);
        wk_matvec(&gate, m->xb, m->hb);  wk_addbias(m->hb, bg, s->ffn);
        wk_matvec(&up, m->xb, m->hb2);   wk_addbias(m->hb2, bu, s->ffn);
        if (s->act_plain) {
            for (int64_t j = 0; j < s->ffn; j++) {
                float g = m->hb[j];
                m->hb[j] = g / (1.0f + expf(-g)) * m->hb2[j];     /* silu(g)*u */
            }
        } else {
            for (int64_t j = 0; j < s->ffn; j++) {
                float g = m->hb[j], u = m->hb2[j];
                if (g > s->limit) g = s->limit;
                if (u > s->limit) u = s->limit;
                if (u < -s->limit) u = -s->limit;
                float act = g / (1.0f + expf(-s->alpha * g));
                m->hb[j] = act * (u + 1.0f);
            }
        }
        /* down proj into xb (reuse), weighted-accumulate into moe */
        float *tmp = m->hb2; (void)tmp;
        wk_matvec(&down, m->hb, m->xb);  /* xb reused; safe: hb holds input */
        wk_addbias(m->xb, bd, s->hidden);
        for (int64_t j = 0; j < s->hidden; j++) m->moe[j] += w[i] * m->xb[j];
        /* restore xb = normed input for next expert */
        if (i + 1 < k) wk_rmsnorm(m->x, m->mlp_norm[layer], m->xb, s->hidden, s->norm_eps);
    }
    for (int64_t j = 0; j < s->hidden; j++) m->x[j] += m->moe[j];
}

/* forward one token; if want_logits, fill m->logits */
static void forward(Model *m, int token, int want_logits) {
    Spec *s = &m->s;
    if (m->pos >= m->ctx) { fprintf(stderr, "# context full (%d)\n", m->ctx); exit(4); }
    if (token < 0 || token >= s->vocab) { fprintf(stderr, "# token %d out of range\n", token); exit(4); }
    wk_row(&m->embed, token, m->x);
    for (int layer = 0; layer < s->n_layers; layer++) {
        attention(m, layer, m->pos);
        moe(m, layer);
    }
    m->pos++;
    if (want_logits) {
        wk_rmsnorm(m->x, m->final_norm, m->xb, s->hidden, s->norm_eps);
        wk_matvec(&m->lm_head, m->xb, m->logits);
    }
}

/* Batched prefill: layer-major over a chunk of tokens; MoE applied
   expert-major so each routed expert's weights are touched once per
   layer for the whole chunk (page-cache reuse turns O(tokens*top_k)
   cold reads into O(unique experts)). Math is per-token identical to
   forward(): attention runs sequentially inside each layer, so every
   token sees exactly the KV state it would token-major.
   MIDGE_NO_BATCH=1 falls back to the per-token path. */
static void print_logits(Model *m);
static void forward_batch(Model *m, const int *toks, int n, int tfall,
                          int want_last) {
    Spec *s = &m->s;
    int h = s->hidden;
    for (int t = 0; t < n; t++) {
        if (m->pos + t >= m->ctx) { fprintf(stderr, "# context full (%d)\n", m->ctx); exit(4); }
        if (toks[t] < 0 || toks[t] >= s->vocab) { fprintf(stderr, "# token %d out of range\n", toks[t]); exit(4); }
        wk_row(&m->embed, toks[t], m->bx + (size_t)t * h);
    }
    for (int layer = 0; layer < s->n_layers; layer++) {
        for (int t = 0; t < n; t++) {
            memcpy(m->x, m->bx + (size_t)t * h, (size_t)h * 4);
            attention(m, layer, m->pos + t);
            memcpy(m->bx + (size_t)t * h, m->x, (size_t)h * 4);
        }
        for (int t = 0; t < n; t++)
            route_topk(m, layer, m->bx + (size_t)t * h,
                       m->bxb + (size_t)t * h,
                       m->bsel + t * MAX_TOPK, m->bw + t * MAX_TOPK);
        for (int e = 0; e < s->n_experts; e++) {
            int touched = 0;
            for (int t = 0; t < n; t++)
                for (int i = 0; i < s->top_k; i++)
                    if (m->bsel[t * MAX_TOPK + i] == e) {
                        if (!touched) {
                            uint8_t *base = m->experts.base
                                + (size_t)layer * m->exl.layer_stride
                                + (size_t)e * m->exl.expert_stride;
                            madvise(base, m->exl.expert_stride, MADV_WILLNEED);
                            touched = 1;
                        }
                        expert_apply(m, layer, e, m->bxb + (size_t)t * h,
                                     m->bw[t * MAX_TOPK + i],
                                     m->bx + (size_t)t * h);
                    }
        }
    }
    for (int t = 0; t < n; t++) {
        int want = tfall || (want_last && t == n - 1);
        if (want) {
            wk_rmsnorm(m->bx + (size_t)t * h, m->final_norm, m->xb, h, s->norm_eps);
            wk_matvec(&m->lm_head, m->xb, m->logits);
        }
        if (tfall) { m->pos++; print_logits(m); } 
    }
    if (!tfall) m->pos += n;
}

static void model_free(Model *m) {
    Spec *s = &m->s;
    for (int i = 0; i < s->n_layers; i++) { free(m->kc[i]); free(m->vc[i]); }
    free(m->kc); free(m->vc);
    free(m->wq); free(m->wk); free(m->wv); free(m->wo); free(m->router_w);
    free(m->bq); free(m->bk); free(m->bv); free(m->bo); free(m->router_b);
    free(m->qn); free(m->kn);
    free(m->attn_norm); free(m->mlp_norm); free(m->sink);
    free(m->bx); free(m->bxb); free(m->bw); free(m->bsel);
    free(m->x); free(m->xb); free(m->q); free(m->k); free(m->v);
    free(m->ao); free(m->att); free(m->hb); free(m->hb2); free(m->moe);
    free(m->rl); free(m->logits); free(m->probs); free(m->pi); free(m->usage);
    free(m->rope_cos); free(m->rope_sin);
    free(s->layer_sliding);
    wf_close(&m->dense); wf_close(&m->experts);
}

/* --------------------------------------------------------------- sampling */
static uint64_t rng_state = 0x853c49e6748fea9bULL;
static uint32_t rng_u32(void) {
    rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25; rng_state ^= rng_state >> 27;
    return (uint32_t)((rng_state * 0x2545F4914F6CDD1DULL) >> 32);
}
static float rng_f(void) { return (rng_u32() >> 8) / 16777216.0f; }

/* F12: top-p no longer full-sorts the vocabulary on every token.
   Build a max-heap in O(V), then pop only as far as the nucleus
   reaches. Selection set and descending order are identical to the
   previous qsort; the cost drops from O(V log V) with a comparator
   call per compare to O(V + k log V). */
static void pi_sift(PI *h, int64_t n, int64_t i) {
    for (;;) {
        int64_t l = 2 * i + 1, r = l + 1, b = i;
        if (l < n && h[l].p > h[b].p) b = l;
        if (r < n && h[r].p > h[b].p) b = r;
        if (b == i) break;
        PI t = h[i]; h[i] = h[b]; h[b] = t;
        i = b;
    }
}

static int sample(Model *m, float temp, float topp) {
    int64_t V = m->s.vocab;
    if (temp <= 0.f) {
        int best = 0; float bv = m->logits[0];
        for (int64_t i = 1; i < V; i++) if (m->logits[i] > bv) { bv = m->logits[i]; best = (int)i; }
        return best;
    }
    float mx = m->logits[0];
    for (int64_t i = 1; i < V; i++) if (m->logits[i] > mx) mx = m->logits[i];
    double den = 0;
    for (int64_t i = 0; i < V; i++) { m->probs[i] = expf((m->logits[i] - mx) / temp); den += m->probs[i]; }
    for (int64_t i = 0; i < V; i++) m->probs[i] /= (float)den;
    PI *h = m->pi;
    for (int64_t i = 0; i < V; i++) { h[i].p = m->probs[i]; h[i].i = (int)i; }
    for (int64_t i = V / 2 - 1; i >= 0; i--) pi_sift(h, V, i);
    /* heapsort-style pops: the j-th most probable ends up at h[V-1-j] */
    int64_t n = V, taken = 0;
    double cum = 0;
    while (n > 0) {
        PI t = h[0]; h[0] = h[n - 1]; h[n - 1] = t;
        n--; taken++;
        cum += h[n].p;
        pi_sift(h, n, 0);
        if (cum >= topp) break;
    }
    float r = rng_f() * (float)cum;
    double acc = 0;
    int pick = h[V - taken].i;                 /* least probable of the nucleus */
    for (int64_t j = 0; j < taken; j++) {
        acc += h[V - 1 - j].p;
        if (r <= acc) { pick = h[V - 1 - j].i; break; }
    }
    return pick;
}

/* ----------------------------------------------------------------- main */
static void print_logits(Model *m) {
    printf("L");
    for (int64_t i = 0; i < m->s.vocab; i++) printf(" %.7g", m->logits[i]);
    printf("\n");
}

static int run_bench(void) {
    /* standardized measurement of the actual expert kernel: q4g32
       matvec at gpt-oss expert shape, all cores. Prints effective
       GB/s of quantized weights streamed (data+scales). */
    const int64_t rows = 2880, cols = 2880;
    size_t db = (size_t)rows * cols / 2;
    size_t sb = (size_t)rows * (cols / 32) * 2;
    uint8_t *data = malloc(db);
    uint16_t *sc = malloc(sb);
    float *x = malloc(cols * 4), *y = malloc(rows * 4);
    if (!data || !sc || !x || !y) return 1;
    for (size_t i = 0; i < db; i++) data[i] = (uint8_t)(i * 2654435761u >> 24);
    for (size_t i = 0; i < sb / 2; i++) sc[i] = 0x2c00;   /* f16 ~0.0625 */
    for (int64_t i = 0; i < cols; i++) x[i] = 0.5f;
    WT w = {0};
    w.dt = DT_Q4G32; w.rows = rows; w.cols = cols;
    w.data = data; w.scales = (uint8_t *)sc;
    /* warmup + timed loop */
    for (int i = 0; i < 3; i++) wk_matvec(&w, x, y);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int iters = 0;
    double el = 0;
    do {
        wk_matvec(&w, x, y);
        iters++;
        clock_gettime(CLOCK_MONOTONIC, &t1);
        el = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    } while (el < 1.0);
    double gbps = (double)iters * (db + sb) / el / (1024.0 * 1024.0 * 1024.0);
    printf("BENCH q4g32_gbps=%.3f threads=%d\n", gbps, omp_get_max_threads());
    free(data); free(sc); free(x); free(y);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--bench")) return run_bench();
    const char *dir = NULL;
    int ctx = 4096, ngen_default = 512, stats = 1;
    float temp = 0.0f, topp = 0.9f;
    double preload_gb = 0;
    uint64_t seed = 42;
    int stops[64], n_stops = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) temp = atof(argv[++i]);
        else if (!strcmp(argv[i], "--topp") && i + 1 < argc) topp = atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--ngen") && i + 1 < argc) ngen_default = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--preload-gb") && i + 1 < argc) preload_gb = atof(argv[++i]);
        else if (!strcmp(argv[i], "--no-stats")) stats = 0;
        else if (!strcmp(argv[i], "--stop") && i + 1 < argc) {
            char *tok = strtok(argv[++i], ",");
            while (tok && n_stops < 64) { stops[n_stops++] = atoi(tok); tok = strtok(NULL, ","); }
        }
        else if (argv[i][0] != '-') dir = argv[i];
        else { fprintf(stderr, "# unknown arg %s\n", argv[i]); return 2; }
    }
    if (!dir) { fprintf(stderr, "usage: midged <model_dir> [--ctx N] [--temp F] [--topp F] [--seed N] [--ngen N] [--stop id,id] [--preload-gb F]\n"); return 2; }
    if (ctx < 1 || ctx > (1 << 22)) { fprintf(stderr, "# --ctx must be 1..%d (got %d)\n", 1 << 22, ctx); return 2; }
    if (ngen_default < 1) { fprintf(stderr, "# --ngen must be >= 1 (got %d)\n", ngen_default); return 2; }
    if (!(topp > 0.f) || topp > 1.f) { fprintf(stderr, "# --topp must be in (0,1] (got %g)\n", (double)topp); return 2; }
    if (preload_gb < 0) { fprintf(stderr, "# --preload-gb must be >= 0\n"); return 2; }
    rng_state = seed ? seed : 1;

    Model m; memset(&m, 0, sizeof(m));
    double t0 = now_s();
    setvbuf(stdout, NULL, _IOLBF, 0);      /* line-buffered protocol */
    printf("LOADING\n"); fflush(stdout);   /* alive before the slow part */
    model_load(&m, dir, ctx);
    preload_hot(&m, preload_gb);
    fprintf(stderr, "# midge ready in %.1fs · layers=%d experts=%d topk=%d hidden=%lld vocab=%lld ctx=%d expert_dt=%s\n",
            now_s() - t0, m.s.n_layers, m.s.n_experts, m.s.top_k,
            (long long)m.s.hidden, (long long)m.s.vocab, ctx,
            wj_strd(m.experts.hdr, "dt", "?"));
    printf("READY\n"); fflush(stdout);

    char *line = NULL; size_t cap = 0;
    int prompt_toks = 0;
    while (getline(&line, &cap, stdin) > 0) {
        char *nl = strchr(line, '\n'); if (nl) *nl = 0;
        if (!strncmp(line, "set:", 4)) {
            /* "set: <temp> <topp> [seed]" — retune sampling, keep context */
            char *p = line + 4;
            double t = strtod(p, &p), tp = strtod(p, &p);
            if (t < 0) t = 0;
            if (!(tp > 0) || tp > 1) tp = 1.0;        /* keep sampling well-defined */
            temp = (float)t; topp = (float)tp;
            while (*p == ' ') p++;
            if (*p) rng_state = strtoull(p, NULL, 10) | 1ull;
            printf("OK set\n"); fflush(stdout);
            continue;
        }
        if (!strncmp(line, "ids:", 4) || !strncmp(line, "tf:", 3) || !strncmp(line, "tfall:", 6)) {
            int tf = line[0] == 't';
            int tfall = !strncmp(line, "tfall:", 6);
            char *p = strchr(line, ':') + 1;
            double ts = now_s();
            int count = 0, cap0 = 64, bad = 0;
            int *toks = XM((size_t)cap0 * sizeof(int), "token buffer");
            while (*p) {
                while (*p == ' ') p++;
                if (!*p) break;
                if (count == cap0) {
                    int *grown = realloc(toks, (size_t)(cap0 * 2) * sizeof(int));
                    if (!grown) { free(toks); fprintf(stderr, "# out of memory reading ids\n"); exit(5); }
                    toks = grown; cap0 *= 2;
                }
                /* F7: strtol leaves the cursor put when there is no
                   conversion — without this the loop never terminates. */
                char *q = p;
                long v = strtol(p, &q, 10);
                if (q == p) { bad = 1; break; }
                p = q;
                toks[count++] = (int)v;
            }
            if (bad) {
                free(toks);
                fprintf(stderr, "# malformed token id in input line\n");
                printf("ERR bad token id\n"); fflush(stdout);
                continue;
            }
            prompt_toks += count;
            static int no_batch = -1;
            if (no_batch < 0) no_batch = getenv("MIDGE_NO_BATCH") != NULL;
            if (no_batch) {
                for (int i = 0; i < count; i++) {
                    forward(&m, toks[i], tfall || i == count - 1);
                    if (tfall) print_logits(&m);
                }
            } else {
                for (int off = 0; off < count; off += BATCH_MAX) {
                    int nb = count - off < BATCH_MAX ? count - off : BATCH_MAX;
                    forward_batch(&m, toks + off, nb, tfall,
                                  off + nb == count);
                }
            }
            free(toks);
            if (tf && !tfall) print_logits(&m);
            if (tf) { printf("DONE %d 0 %.3f %llu\n", count, now_s() - ts, (unsigned long long)m.expert_loads); fflush(stdout); continue; }
            fprintf(stderr, "# prefill %d toks in %.2fs (%.2f tok/s)\n", count, now_s() - ts,
                    count / (now_s() - ts + 1e-9));
            printf("OK %d\n", m.pos); fflush(stdout);
        } else if (!strncmp(line, "gen:", 4)) {
            int ngen = atoi(line + 4);
            if (ngen <= 0) ngen = ngen_default;
            double ts = now_s();
            uint64_t loads0 = m.expert_loads;
            int produced = 0, tok = -1;
            for (int i = 0; i < ngen && m.pos < m.ctx; i++) {
                tok = sample(&m, temp, topp);
                printf("T %d\n", tok); fflush(stdout);
                produced++;
                int is_stop = 0;
                for (int j = 0; j < n_stops; j++) if (stops[j] == tok) is_stop = 1;
                if (is_stop) break;
                forward(&m, tok, 1);
            }
            double dt = now_s() - ts;
            if (stats)
                fprintf(stderr, "# gen %d toks in %.2fs (%.2f tok/s) · %llu expert loads · pos=%d\n",
                        produced, dt, produced / (dt + 1e-9),
                        (unsigned long long)(m.expert_loads - loads0), m.pos);
            printf("DONE %d %d %.3f %llu\n", prompt_toks, produced, dt,
                   (unsigned long long)(m.expert_loads - loads0));
            fflush(stdout);
            usage_save(&m);
            prompt_toks = 0;
        } else if (!strcmp(line, "quit")) {
            break;
        }
    }
    usage_save(&m);
    free(line);
    model_free(&m);
    return 0;
}
