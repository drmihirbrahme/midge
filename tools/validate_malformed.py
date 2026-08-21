"""validate_malformed — the engine must refuse broken containers cleanly.

A `.midge` directory is not trusted input: users convert checkpoints
published by other people, and `midge check <any-hf-repo>` is the
advertised entry point. Every case below once crashed the engine with a
signal (SIGSEGV/SIGBUS) or hung it; each must now exit non-zero with a
diagnostic on stderr instead.

"Cleanly" means, precisely:
  * the process exits, rather than hanging;
  * it exits via a normal exit code, never a signal (negative returncode);
  * it says something on stderr about what is wrong.

Run via `make test-malformed`. Needs numpy (to build the fixtures with
the real converter, via tools/make_tiny.py + tools/convert.py).
"""
from __future__ import annotations
import json
import os
import shutil
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
TMP = os.path.join(ROOT, ".test-tmp")
WORK = os.path.join(TMP, "malformed")
ENGINE = os.environ.get("MIDGE_ENGINE") or os.path.join(ROOT, "midged")
TIMEOUT = 30


# ------------------------------------------------------------ fixtures
def align64(x: int) -> int:
    return (x + 63) & ~63


def read_container(path: str):
    b = open(path, "rb").read()
    hl = struct.unpack_from("<Q", b, 0)[0]
    return json.loads(b[8:8 + hl]), b[align64(8 + hl):]


def write_container(path: str, hdr: dict, data: bytes):
    hj = json.dumps(hdr).encode()
    out = struct.pack("<Q", len(hj)) + hj
    out += b"\0" * (align64(len(out)) - len(out))
    open(path, "wb").write(out + data)


def variant(name: str, good: str, mutate) -> str:
    """Copy the good model dir and apply `mutate` to its dense.midge."""
    d = os.path.join(WORK, name)
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(good, d)
    mutate(os.path.join(d, "dense.midge"))
    return d


def patch_header(fn):
    def apply(path):
        hdr, data = read_container(path)
        fn(hdr)
        write_container(path, hdr, data)
    return apply


def raw_header_len(value: int, truncate_to: int | None = None):
    def apply(path):
        b = bytearray(open(path, "rb").read())
        if truncate_to is not None:
            b = b[:truncate_to]
        struct.pack_into("<Q", b, 0, value)
        open(path, "wb").write(bytes(b))
    return apply


def deep_nesting(levels: int = 100_000):
    """Splice a deeply nested array into the header as raw text.

    Building the structure as a Python object first (json.loads on
    "["*N) blows Python's own recursion limit before the fixture is even
    written — which is the point of the case, but in the wrong process.
    Emitting the text directly keeps the deep nesting entirely on the
    engine's side of the fence, and works on every Python version.
    """
    def apply(path):
        hdr, data = read_container(path)
        hj = json.dumps(hdr)
        assert hj.endswith("}")
        hj = hj[:-1] + ',"junk":' + "[" * levels + "]" * levels + "}"
        b = hj.encode()
        out = struct.pack("<Q", len(b)) + b
        out += b"\0" * (align64(len(out)) - len(out))
        open(path, "wb").write(out + data)
    return apply


# ------------------------------------------------------------- the cases
def cases(good: str):
    """(id, description, model_dir, stdin) — each must fail cleanly."""
    run = "ids: 1 2 3\ngen: 2\nquit\n"
    return [
        ("F1", "top_k above MAX_TOPK",
         variant("topk32", good, patch_header(
             lambda h: h["spec"]["moe"].__setitem__("top_k", 32))), run),
        ("F6", "top_k above the expert count",
         variant("topk_gt_experts", good, patch_header(
             lambda h: h["spec"]["moe"].__setitem__("top_k", 8))), run),
        ("F9", "n_kv_heads = 0 (integer divide)",
         variant("nkv0", good, patch_header(
             lambda h: h["spec"].__setitem__("n_kv_heads", 0))), run),
        ("F9", "odd head_dim (RoPE halves it)",
         variant("odd_head_dim", good, patch_header(
             lambda h: h["spec"].__setitem__("head_dim", 33))), run),
        ("F2", "header_len larger than the file",
         variant("huge_header", good, raw_header_len(1 << 40)), run),
        ("F2", "header_len past a truncated file",
         variant("trunc_header", good, raw_header_len(1 << 30, truncate_to=2374)), run),
        ("F2", "tensor entry with no shape",
         variant("no_shape", good, patch_header(
             lambda h: h["tensors"]["embed"].pop("shape", None))), run),
        ("F2", "tensor offset outside the file",
         variant("bad_off", good, patch_header(
             lambda h: h["tensors"]["embed"].__setitem__("off", 1 << 40))), run),
        ("F2", "embed shape disagreeing with the spec",
         variant("shape_mismatch", good, patch_header(
             lambda h: h["tensors"]["embed"].__setitem__("shape", [128, 512]))), run),
        ("F2", "lm_head rows far above vocab",
         variant("lm_head_rows", good, patch_header(
             lambda h: h["tensors"]["lm_head"].__setitem__("shape", [99999, 64]))), run),
        ("F2", "unknown tensor dtype",
         variant("bad_dtype", good, patch_header(
             lambda h: h["tensors"]["embed"].__setitem__("dt", "not-a-dtype"))), run),
        ("F8", "100k-deep nested JSON header",
         variant("deep_json", good, deep_nesting()), run),
        # A *short* vector is in-bounds for its own bytes but the engine
        # reads spec-many floats from it, so it silently borrows whatever
        # tensor sits next in the file. These accepted cleanly until the
        # length check landed.
        ("F2", "bias vector shorter than the spec",
         variant("short_bias", good, patch_header(
             lambda h: h["tensors"]["L0.attn.q_b"].__setitem__("shape", [1]))), run),
        ("F2", "final_norm shorter than hidden",
         variant("short_norm", good, patch_header(
             lambda h: h["tensors"]["final_norm"].__setitem__("shape", [1]))), run),
        ("F2", "router bias shorter than the expert count",
         variant("short_router_b", good, patch_header(
             lambda h: h["tensors"]["L0.router.b"].__setitem__("shape", [1]))), run),
        ("F2", "a matrix supplied where a vector is required",
         variant("vec_is_matrix", good, patch_header(
             lambda h: h["tensors"]["final_norm"].__setitem__("shape", [8, 8]))), run),
        # F7 is an input bug, not a container bug: a good model, bad stdin.
        ("F7", "non-numeric token id must not hang",
         good, "ids: abc\nquit\n"),
    ]


def check(cid: str, desc: str, model_dir: str, stdin: str) -> str | None:
    """Returns None on pass, else a failure description."""
    try:
        p = subprocess.run([ENGINE, model_dir, "--ctx", "64"],
                           input=stdin, capture_output=True, text=True,
                           timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return f"hung (no exit within {TIMEOUT}s)"
    if p.returncode < 0:
        return f"died on signal {-p.returncode} instead of exiting"
    if cid == "F7":
        # this one must survive and keep serving, not exit
        if "bad token id" not in (p.stdout + p.stderr):
            return "accepted a malformed token id without complaint"
        return None
    if p.returncode == 0:
        return "exited 0 — the malformed container was accepted"
    if not p.stderr.strip():
        return f"exited {p.returncode} but printed no diagnostic"
    return None


def main() -> int:
    if not os.path.exists(ENGINE):
        print("[malformed] midged not built — run `make` first", file=sys.stderr)
        return 1

    good = os.path.join(TMP, "malformed-base")
    if not os.path.exists(os.path.join(good, "dense.midge")):
        hf = os.path.join(TMP, "malformed-hf")
        print("[malformed] building a reference model", flush=True)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools/make_tiny.py"), hf],
                       check=True, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools/convert.py"), hf, good],
                       check=True, stdout=subprocess.DEVNULL)
    os.makedirs(WORK, exist_ok=True)

    # the reference model itself must still work, or the suite proves nothing
    sane = subprocess.run([ENGINE, good, "--ctx", "64"],
                          input="ids: 1 2 3\ngen: 2\nquit\n",
                          capture_output=True, text=True, timeout=TIMEOUT)
    if sane.returncode != 0 or "DONE" not in sane.stdout:
        print("[malformed] FAIL  the unmodified reference model does not run",
              file=sys.stderr)
        print(sane.stderr[-800:], file=sys.stderr)
        return 1
    print("[malformed] reference model runs OK")

    failures = 0
    for cid, desc, model_dir, stdin in cases(good):
        why = check(cid, desc, model_dir, stdin)
        if why:
            failures += 1
            print(f"[malformed] {cid:<4} FAIL  {desc}: {why}")
        else:
            print(f"[malformed] {cid:<4} OK    {desc}")

    if failures:
        print(f"[malformed] {failures} case(s) failed")
        return 1
    print("[malformed] all cases refused cleanly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
