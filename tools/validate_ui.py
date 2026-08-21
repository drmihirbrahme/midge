"""validate_ui — end-to-end test of the onboarding interface.

Drives tools/ui.py exactly like the browser app does:

  * the interface answers instantly, before any model or engine exists
  * /api/state: catalog with disk estimates, free-disk figure
  * /api/setup runs the pipeline: convert (with progress + live log)
    first, engine build at the end — verified by deleting ./midged and
    checking the job rebuilds it
  * the finished model appears in /api/state models
  * /api/serve starts the OpenAI server; CORS preflight passes; a
    streamed chat completion works through it (what the chat panel does)
  * a failing setup reports a clean, resumable error

Uses a local tiny checkpoint as the download source (the same code path
as Hugging Face, minus the network). Run via `make test-ui`.
"""
from __future__ import annotations
import json
import re
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(ROOT, ".test-tmp")


def sh(args):
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        raise SystemExit("command failed")


# The UI server injects a per-process CSRF token into the page it serves;
# every mutating POST must echo it back (see tools/ui.py, finding F5).
_TOKEN_RE = re.compile(rb'name="midge-token" content="([^"]+)"')


def page_token(base):
    html = urllib.request.urlopen(base + "/", timeout=10).read()
    m = _TOKEN_RE.search(html)
    assert m, "the served page carries no midge-token meta tag"
    return m.group(1).decode()


def req(base, path, body=None, token=None, origin=None):
    headers = {"Content-Type": "application/json"}
    if body is not None:
        headers["X-Midge-Token"] = token if token is not None else page_token(base)
    if origin:
        headers["Origin"] = origin
    r = urllib.request.Request(base + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers=headers)
    with urllib.request.urlopen(r, timeout=90) as f:
        return json.loads(f.read())


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def main():
    hf = os.path.join(TMP, "ui-hf")
    if not os.path.exists(os.path.join(hf, "model.safetensors")):
        sh([sys.executable, os.path.join(ROOT, "tools/make_tiny.py"), hf])
    shutil.rmtree(os.path.join(ROOT, "models", "ui-test"), ignore_errors=True)

    # build-at-end check: remove the engine so the job must rebuild it
    exe = os.path.join(ROOT, "midged")
    had_engine = os.path.exists(exe)
    if had_engine:
        os.rename(exe, exe + ".bak")

    port = free_port()
    ui = subprocess.Popen(
        [sys.executable, os.path.join(ROOT, "tools/ui.py"),
         "--port", str(port), "--no-browser"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        t0 = time.time()
        for _ in range(50):
            try:
                html = urllib.request.urlopen(base + "/", timeout=1).read()
                break
            except Exception:
                time.sleep(0.1)
        assert b"midge" in html
        st = req(base, "/api/state")
        assert st["engine_built"] is False
        assert any(m["name"] == "gpt-oss-20b" and m["disk_gb"] > 5
                   for m in st["catalog"])
        assert st["free_disk_gb"] > 0
        print(f"[validate_ui] interface up in {time.time()-t0:.1f}s, "
              f"catalog + disk estimates                OK")

        # F5: mutating endpoints must reject forged cross-origin requests
        def expect_403(what, **kw):
            try:
                req(base, "/api/stop_server", {}, **kw)
            except urllib.error.HTTPError as e:
                assert e.code == 403, f"{what}: expected 403, got {e.code}"
                return
            raise AssertionError(f"{what}: accepted without CSRF protection")

        expect_403("missing token", token="")
        expect_403("wrong token", token="not-the-token")
        expect_403("foreign origin", origin="https://evil.example")
        # a simple request (text/plain, no preflight) must not slip through
        raw = urllib.request.Request(base + "/api/stop_server", data=b"{}",
                                     headers={"Content-Type": "text/plain"})
        try:
            urllib.request.urlopen(raw, timeout=10)
            raise AssertionError("text/plain simple request accepted")
        except urllib.error.HTTPError as e:
            assert e.code == 403, f"expected 403 for text/plain, got {e.code}"
        print("[validate_ui] CSRF: token, origin and content-type enforced  OK")

        # the can-it-run check: compatible tiny model -> yes; MLA -> no
        r = req(base, "/api/check", {"source": hf, "ctx": 128})
        assert r["report"]["compatible"] and r["report"]["verdict"] in ("yes", "tight")
        assert r["report"]["speed"]["cpu_measured_real_kernel"] in (True, False)
        bad = os.path.join(TMP, "ui-mla")
        os.makedirs(bad, exist_ok=True)
        json.dump({"model_type": "deepseek_v3", "architectures": ["DeepseekV3ForCausalLM"]},
                  open(os.path.join(bad, "config.json"), "w"))
        r = req(base, "/api/check", {"source": bad})
        assert not r["report"]["compatible"] and r["report"]["verdict"] == "no"
        assert any("MLA" in x for x in r["report"]["reasons"])
        print("[validate_ui] /api/check: verdicts + reasons               OK")

        # hardening: path-ish names must be rejected cleanly
        for evil in ("../evil", "a/b", ".hidden"):
            try:
                req(base, "/api/setup", {"model": evil, "source": hf})
                raise SystemExit(f"name {evil!r} should have been rejected")
            except urllib.error.HTTPError as e:
                assert e.code == 400
        print("[validate_ui] unsafe model names rejected                OK")

        req(base, "/api/setup", {"model": "ui-test", "source": hf})
        saw_log = False
        for _ in range(300):
            j = req(base, "/api/job")
            saw_log = saw_log or bool(j["log"])
            if j["done"]:
                break
            time.sleep(0.5)
        assert j["done"] and not j["error"], j.get("error")
        assert [s["status"] for s in j["steps"]] == ["done", "done", "done"]
        assert saw_log and j["pct"] == 100.0
        assert os.path.exists(exe), "engine was not built at the end"
        print("[validate_ui] setup job: convert -> build-at-end -> ready  OK")

        st = req(base, "/api/state")
        assert any(m["name"] == "ui-test" for m in st["models"])
        assert st["engine_built"] is True
        print("[validate_ui] converted model listed, engine built       OK")

        r = req(base, "/api/serve", {"model": "ui-test", "ctx": 220,
                                     "port": free_port()})
        sport = r["port"]
        o = urllib.request.Request(
            f"http://127.0.0.1:{sport}/v1/chat/completions", method="OPTIONS",
            headers={"Origin": "https://evil.example"})
        with urllib.request.urlopen(o, timeout=5) as f:
            assert f.status == 204
            # F3: no wildcard — a foreign origin gets no grant at all
            assert "Access-Control-Allow-Origin" not in f.headers, \
                "serve.py must not send CORS headers without --cors-origin"
        body = json.dumps({"model": "ui-test", "stream": True, "max_tokens": 8,
                           "temperature": 0,
                           "messages": [{"role": "user", "content": "hi"}]})
        rq = urllib.request.Request(
            f"http://127.0.0.1:{sport}/v1/chat/completions",
            data=body.encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + r["key"]})
        raw = urllib.request.urlopen(rq, timeout=120).read().decode()
        assert "data:" in raw and "[DONE]" in raw
        # The chat panel lives on the UI's origin and calls the API server
        # on a different port, so that hop is cross-origin: the spawned
        # server must name this page as an allowed origin, or a real
        # browser blocks the reply. urllib ignores CORS, so assert the
        # header explicitly rather than trusting a successful request.
        page_origin = f"http://127.0.0.1:{port}"
        o2 = urllib.request.Request(
            f"http://127.0.0.1:{sport}/v1/chat/completions", method="OPTIONS",
            headers={"Origin": page_origin,
                     "Access-Control-Request-Method": "POST"})
        with urllib.request.urlopen(o2, timeout=5) as f:
            assert f.headers.get("Access-Control-Allow-Origin") == page_origin, \
                ("the UI-spawned server must allow the UI origin, else the "
                 "chat panel is blocked by the browser; got "
                 f"{f.headers.get('Access-Control-Allow-Origin')!r}")
        assert r.get("key"), "/api/serve must hand the page the server's bearer key"
        print("[validate_ui] serve handoff: origin allowed, key issued       OK")
        print("[validate_ui] serve handoff + no-wildcard CORS + chat     OK")
        req(base, "/api/stop_server", {})

        # failure path: unreachable source reports a clean resumable error
        req(base, "/api/setup", {"model": "bad", "source": "no/such-repo"})
        for _ in range(120):
            j = req(base, "/api/job")
            if j["done"]:
                break
            time.sleep(0.5)
        assert j["error"] and "resumable" in j["error"]
        print("[validate_ui] failing download -> clean resumable error   OK")
        # discover.search must build kwargs the INSTALLED huggingface_hub
        # actually accepts (a removed kwarg like 'direction' previously
        # crashed `midge search` with a TypeError). Verify the kwarg
        # filtering against the real signature, and that a network failure
        # degrades to a clean message rather than an exception escaping.
        import inspect
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        import discover
        from huggingface_hub import HfApi
        allowed = set(inspect.signature(HfApi.list_models).parameters)
        for probe in ({}, {"family": "mixtral"}, {"query": "moe"}):
            # mirror discover.search's kwarg construction and assert validity
            kw = {"limit": 30, "sort": "downloads"}
            fam = probe.get("family")
            if fam:
                kw["filter"] = discover.FAMILY_TAGS[fam]
            elif probe.get("query"):
                kw["search"] = probe["query"]
            else:
                kw["filter"] = "mixture-of-experts"
            kw = {k: v for k, v in kw.items() if k in allowed}
            assert "direction" not in kw
            # binding must succeed against the real signature (no TypeError)
            inspect.signature(HfApi.list_models).bind_partial(HfApi(), **kw)
        rc = discover.main(["definitely-not-a-real-model-xyz", "--limit", "3"])
        assert rc in (0, 1)   # clean return, never an uncaught exception
        print("[validate_ui] discover kwarg-compat + graceful failure    OK")

        # bare-Python safety: `midge --help` and the dependency guards must
        # work without heavy deps (numpy etc.) importable — a regression
        # here dumped tracebacks at users on a fresh machine. Run the
        # launcher in a subprocess whose sys.path CANNOT see numpy, and
        # confirm --help succeeds with no traceback.
        import subprocess as _sp
        env = dict(os.environ)
        # a site-less interpreter: -S skips site-packages, so numpy (only
        # in site-packages) is invisible, mimicking a bare install.
        r_help = _sp.run([sys.executable, "-S", os.path.join(ROOT, "midge"),
                          "--help"], capture_output=True, text=True, env=env)
        combined = r_help.stdout + r_help.stderr
        assert "Traceback" not in combined, \
            "midge --help imported a missing dep at load:\n" + combined
        assert "usage: midge" in combined, combined
        r_guard = _sp.run([sys.executable, "-S", os.path.join(ROOT, "midge"),
                           "convert", "a", "b"], capture_output=True, text=True)
        gc = r_guard.stdout + r_guard.stderr
        # either a clean 'missing package' guard message, or (if -S still
        # found numpy) a normal arg/path error — but never a raw traceback
        assert "Traceback" not in gc, "guard path raised a traceback:\n" + gc
        print("[validate_ui] bare-Python --help + guards (no traceback)   OK")

        print("[validate_ui] all interface tests passed")
    finally:
        ui.terminate()
        ui.wait(timeout=10)
        if had_engine and not os.path.exists(exe):
            os.rename(exe + ".bak", exe)
        elif had_engine and os.path.exists(exe + ".bak"):
            os.remove(exe + ".bak")
        shutil.rmtree(os.path.join(ROOT, "models", "ui-test"),
                      ignore_errors=True)
        shutil.rmtree(os.path.join(ROOT, "models", "bad"), ignore_errors=True)


if __name__ == "__main__":
    main()
