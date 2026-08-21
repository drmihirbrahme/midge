/* mten.h — midge container format (v1).
 *
 * A converted model directory contains:
 *   spec.json      — human-readable model spec (also embedded in dense.midge)
 *   dense.midge     — all resident (non-expert) tensors, JSON-indexed
 *   experts.midge   — routed expert weights at deterministic offsets (no index)
 *   tokenizer.json — copied from the source checkpoint (used by the Python CLI)
 *
 * File layout (both .midge files):
 *   [u64 LE header_len][header JSON][pad to 64][data...]
 *
 * dense.midge header: { "midge":1, "kind":"dense", "spec":{...},
 *   "tensors": { name: {"dt":"f32|q8r|q4g32|mxfp4", "shape":[r,c] or [n],
 *                        "off":..., "soff":...} } }
 *   Offsets are relative to the 64-aligned data start.
 *
 * experts.midge header: { "midge":1, "kind":"experts", "dt":"..." }
 *   Expert blob offsets are NOT stored; they are recomputed by
 *   wt_expert_layout(), which must match tools/midgepack.py exactly:
 *   for layer L in 0..n_layers: for expert E in 0..n_experts:
 *     for M in [gate, up, down]: append(data), append(scales), append(bias)
 *   each blob 64-byte aligned; expert stride = 64-aligned end.
 *
 * Quantized encodings:
 *   f32    — float32 row-major, no scales
 *   q8r    — int8 row-major, f32 scale per row; w = q * s
 *   q4g32  — packed uint8 (2 nibbles, low = even col), groups of 32 cols,
 *            f16 scale per group; w = (nibble - 8) * s
 *   mxfp4  — packed uint8 nibbles = FP4 E2M1 code, groups of 32 cols,
 *            f16 scale per group; w = LUT[nibble] * s
 */
#ifndef WTEN_H
#define WTEN_H
#include <stdint.h>
#include <stddef.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "mjson.h"

enum { DT_F32 = 0, DT_Q8R = 1, DT_Q4G32 = 2, DT_MXFP4 = 3 };

static const float WT_FP4_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float wt_f16(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u, b;
    if (e == 0) {
        if (m == 0) b = s << 31;
        else { e = 113; while (!(m & 1024u)) { m <<= 1; e--; } m &= 1023u; b = (s << 31) | (e << 23) | (m << 13); }
    } else if (e == 31) b = (s << 31) | 0x7f800000u | (m << 13);
    else b = (s << 31) | ((e + 112u) << 23) | (m << 13);
    float f; memcpy(&f, &b, 4); return f;
}

static inline int wt_dt(const char *s) {
    if (!s) return -1;
    if (!strcmp(s, "f32")) return DT_F32;
    if (!strcmp(s, "q8r")) return DT_Q8R;
    if (!strcmp(s, "q4g32")) return DT_Q4G32;
    if (!strcmp(s, "mxfp4")) return DT_MXFP4;
    return -1;
}

typedef struct {
    int dt;
    int64_t rows, cols;      /* vectors: rows = n, cols = 0 */
    const void *data;
    const void *scales;      /* NULL for f32 */
} WT;

typedef struct {
    int fd;
    uint8_t *map;
    size_t size;
    uint8_t *base;           /* 64-aligned data start */
    size_t dsize;            /* bytes available from base to end of file */
    WJ *hdr;
} WFile;

static inline size_t wt_align64(size_t x) { return (x + 63u) & ~(size_t)63u; }

/* Everything past the first 8 bytes of a .midge file is attacker-shaped
   if the model came from someone else, so header_len is bounded against
   the real file size before the parser ever sees it, and every failure
   path releases the fd and the mapping. */
static int wf_fail(WFile *f) {
    if (f->hdr) { wj_free(f->hdr); f->hdr = NULL; }
    if (f->map && f->map != MAP_FAILED) { munmap(f->map, f->size); f->map = NULL; }
    if (f->fd >= 0) { close(f->fd); f->fd = -1; }
    return -1;
}

static int wf_open(WFile *f, const char *path) {
    memset(f, 0, sizeof(*f));
    f->fd = open(path, O_RDONLY);
    if (f->fd < 0) return -1;
    struct stat st;
    if (fstat(f->fd, &st) != 0) return wf_fail(f);
    if (st.st_size < 8) {
        fprintf(stderr, "# %s is too small to be a .midge container\n", path);
        return wf_fail(f);
    }
    f->size = (size_t)st.st_size;
    f->map = (uint8_t *)mmap(NULL, f->size, PROT_READ, MAP_SHARED, f->fd, 0);
    if (f->map == MAP_FAILED) return wf_fail(f);
    uint64_t hl; memcpy(&hl, f->map, 8);
    if (hl > f->size - 8) {
        fprintf(stderr, "# %s declares a %llu-byte header but the file is %zu bytes\n",
                path, (unsigned long long)hl, f->size);
        return wf_fail(f);
    }
    size_t data_off = wt_align64(8 + (size_t)hl);
    if (data_off > f->size) {
        fprintf(stderr, "# %s header does not leave room for aligned data\n", path);
        return wf_fail(f);
    }
    f->hdr = wj_parse((const char *)f->map + 8, (size_t)hl);
    if (!f->hdr) {
        fprintf(stderr, "# %s has an unparseable header\n", path);
        return wf_fail(f);
    }
    f->base = f->map + data_off;
    f->dsize = f->size - data_off;        /* bytes addressable from base */
    return 0;
}

/* blob byte sizes for a [rows x cols] matrix in a given dtype */
static void wt_sizes(int dt, int64_t rows, int64_t cols, size_t *dbytes, size_t *sbytes) {
    switch (dt) {
        case DT_F32:   *dbytes = (size_t)rows * cols * 4; *sbytes = 0; break;
        case DT_Q8R:   *dbytes = (size_t)rows * cols;     *sbytes = (size_t)rows * 4; break;
        case DT_Q4G32:
        case DT_MXFP4: *dbytes = (size_t)rows * cols / 2; *sbytes = (size_t)rows * (cols / 32) * 2; break;
        default:       *dbytes = 0; *sbytes = 0;
    }
}

/* look up a dense tensor by name; returns 0 on success */
static int wt_dense(WFile *f, const char *name, WT *t) {
    WJ *tens = wj_get(f->hdr, "tensors");
    WJ *e = wj_get(tens, name);
    if (!e) return -1;
    t->dt = wt_dt(wj_strd(e, "dt", "f32"));
    if (t->dt < 0) {
        fprintf(stderr, "# tensor %s has an unknown dtype\n", name);
        return -1;
    }
    /* "shape" may be missing, empty, or hold non-numbers — wj_at returns
       NULL for all of those, and the old code dereferenced it blind. */
    WJ *sh = wj_get(e, "shape");
    WJ *r0 = wj_at(sh, 0);
    if (!r0 || r0->type != 'n') {
        fprintf(stderr, "# tensor %s has no usable \"shape\"\n", name);
        return -1;
    }
    WJ *r1 = wj_at(sh, 1);
    t->rows = (int64_t)r0->num;
    t->cols = (r1 && r1->type == 'n') ? (int64_t)r1->num : 0;
    /* 2^24 is far above any real dimension (gpt-oss vocab is ~201k) and
       keeps rows*cols*4 well inside size_t, so wt_sizes cannot wrap and
       under-report a blob's length to the bounds check below. */
    if (t->rows < 1 || t->cols < 0 ||
        t->rows > ((int64_t)1 << 24) || t->cols > ((int64_t)1 << 24)) {
        fprintf(stderr, "# tensor %s has an out-of-range shape [%lld,%lld]\n",
                name, (long long)t->rows, (long long)t->cols);
        return -1;
    }

    /* Offsets are relative to base and must address bytes that exist. */
    size_t db, sb;
    if (t->cols) {
        wt_sizes(t->dt, t->rows, t->cols, &db, &sb);
    } else {
        db = (size_t)t->rows * 4; sb = 0;        /* vectors are always f32 */
    }
    double doff = wj_numd(e, "off", -1), soff = wj_numd(e, "soff", -1);
    if (doff < 0 || doff > (double)f->dsize || (size_t)doff + db > f->dsize) {
        fprintf(stderr, "# tensor %s data [%.0f,+%zu) lies outside the %zu data bytes\n",
                name, doff, db, f->dsize);
        return -1;
    }
    t->data = f->base + (size_t)doff;
    if (soff >= 0) {
        if (soff > (double)f->dsize || (size_t)soff + sb > f->dsize) {
            fprintf(stderr, "# tensor %s scales [%.0f,+%zu) lie outside the %zu data bytes\n",
                    name, soff, sb, f->dsize);
            return -1;
        }
        t->scales = f->base + (size_t)soff;
    } else {
        t->scales = NULL;
    }
    if (t->cols && t->dt != DT_F32 && !t->scales) {
        fprintf(stderr, "# tensor %s is quantized but declares no scales\n", name);
        return -1;
    }
    return 0;
}

/* ---- deterministic expert layout (must match tools/midgepack.py) ---- */
typedef struct {
    int dt;
    int64_t hidden, ffn;
    /* per-expert relative offsets: [matrix 0=gate,1=up,2=down][part 0=data,1=scales,2=bias] */
    size_t off[3][3];
    size_t expert_stride;    /* 64-aligned per-expert size */
    size_t layer_stride;
} WExLayout;

static void wt_expert_layout(WExLayout *L, int dt, int64_t hidden, int64_t ffn, int64_t n_experts) {
    L->dt = dt; L->hidden = hidden; L->ffn = ffn;
    int64_t rows[3] = { ffn, ffn, hidden };   /* gate, up, down output dims */
    int64_t cols[3] = { hidden, hidden, ffn };
    size_t o = 0;
    for (int m = 0; m < 3; m++) {
        size_t db, sb;
        wt_sizes(dt, rows[m], cols[m], &db, &sb);
        L->off[m][0] = o; o = wt_align64(o + db);
        L->off[m][1] = o; o = wt_align64(o + sb);
        L->off[m][2] = o; o = wt_align64(o + (size_t)rows[m] * 4);  /* f32 bias */
    }
    L->expert_stride = wt_align64(o);
    L->layer_stride = L->expert_stride * (size_t)n_experts;
}

/* materialize WT views for one expert (m: 0=gate 1=up 2=down). bias_out gets f32*. */
static void wt_expert(WFile *f, const WExLayout *L, int layer, int expert, int m,
                      WT *t, const float **bias_out) {
    uint8_t *e = f->base + (size_t)layer * L->layer_stride + (size_t)expert * L->expert_stride;
    int64_t rows = (m == 2) ? L->hidden : L->ffn;
    int64_t cols = (m == 2) ? L->ffn : L->hidden;
    t->dt = L->dt; t->rows = rows; t->cols = cols;
    t->data = e + L->off[m][0];
    t->scales = (L->dt == DT_F32) ? NULL : (e + L->off[m][1]);
    *bias_out = (const float *)(e + L->off[m][2]);
}

static void wf_close(WFile *f) {
    if (f->hdr) { wj_free(f->hdr); f->hdr = NULL; }
    if (f->map && f->map != MAP_FAILED) { munmap(f->map, f->size); f->map = NULL; }
    if (f->fd >= 0) { close(f->fd); f->fd = -1; }
}

#endif /* WTEN_H */

