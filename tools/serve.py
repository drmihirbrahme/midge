"""serve — a local OpenAI-compatible API server for midge.

    ./midge serve models/gpt-oss-20b --port 8420

exposes:

    GET  /v1/models
    POST /v1/chat/completions      (stream and non-stream)
    POST /v1/completions           (basic raw-prompt completions)
    GET  /health

so anything that speaks the OpenAI API — agent frameworks, the official
`openai` client libraries, curl — can drive midge:

    from openai import OpenAI
    client = OpenAI(base_url="http://127.0.0.1:8420/v1", api_key="midge")
    client.chat.completions.create(model="midge", messages=[...], stream=True)

Design notes (this is a CPU-streaming engine, not vLLM):

* One engine, one request at a time. Concurrent requests queue on a
  lock. Streaming is strongly recommended on slow hardware so clients
  see progress instead of timing out.
* **Session prefix caching.** The OpenAI API is stateless — clients
  resend the whole conversation every turn — but re-prefilling history
  is the most expensive thing a CPU engine can do. The server remembers
  the message list its context currently encodes; when a request merely
  *extends* it (the normal agent loop), only the new messages are
  prefilled. Anything else (edited history, a different conversation)
  transparently restarts the engine and prefills from scratch.
* gpt-oss "analysis" channel text is returned as `reasoning_content`
  (and streamed as `delta.reasoning_content`), the final channel as
  `content` — the convention agent frameworks already understand from
  other reasoning models.
* Stdlib only — no web framework required.

Implementation: stdlib http.server; harmony rendering shared with the
CLI (tools/harmony.py); engine access via tools/engine_client.py.
"""
from __future__ import annotations
import argparse
import json
import urllib.request
import os
import sys
import threading
import time
import uuid

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harmony import Harmony, strip_specials
from engine_client import EngineProc, EngineError
import midgepack as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------ tools
def ts_type(schema) -> str:
    """JSON schema -> TypeScript-ish type (harmony's tool declaration style)."""
    if not isinstance(schema, dict):
        return "any"
    if "enum" in schema:
        return " | ".join(json.dumps(v) for v in schema["enum"])
    t = schema.get("type")
    if t == "string":
        return "string"
    if t in ("number", "integer"):
        return "number"
    if t == "boolean":
        return "boolean"
    if t == "array":
        return ts_type(schema.get("items", {})) + "[]"
    if t == "object" or "properties" in schema:
        props = schema.get("properties", {})
        req = set(schema.get("required", []))
        parts = []
        for k, v in props.items():
            if v.get("description"):
                parts.append(f"// {v['description']}")
            parts.append(f"{k}{'' if k in req else '?'}: {ts_type(v)},")
        return "{\n" + "\n".join(parts) + "\n}"
    return "any"


def tools_developer_text(tools) -> str:
    L = ["# Tools", "", "## functions", "", "namespace functions {", ""]
    for t in tools:
        f = t.get("function", t)
        if f.get("description"):
            L.append(f"// {strip_specials(f['description'])}")
        params = f.get("parameters")
        fname = strip_specials(f.get("name", "tool")) or "tool"
        if params and params.get("properties"):
            L.append(f"type {fname} = (_: {ts_type(params)}) => any;")
        else:
            L.append(f"type {fname} = () => any;")
        L.append("")
    L.append("} // namespace functions")
    return "\n".join(L)


def canon(m) -> tuple:
    """Normalized message identity for session-cache comparison."""
    calls = tuple(sorted(
        (c.get("function", {}).get("name", ""),
         c.get("function", {}).get("arguments", ""))
        for c in (m.get("tool_calls") or [])))
    return (m.get("role", ""), m.get("content") or "", calls,
            m.get("tool_call_id") or "")


def render_messages(h: Harmony, msgs) -> list:
    """Harmony rendering that understands the OpenAI message shapes an
    agent sends: tool definitions, assistant tool_calls, tool results.

    F4: everything interpolated here is untrusted — not only user text but
    tool *output*, which in an agent loop is whatever a web page or file
    happened to contain. strip_specials() keeps control-token syntax from
    being encoded as real control tokens."""
    id2name = {}
    for m in msgs:
        for c in (m.get("tool_calls") or []):
            id2name[c.get("id")] = strip_specials(
                c.get("function", {}).get("name", "tool"))
    ids = []
    for m in msgs:
        role = strip_specials(m.get("role", "user")) or "user"
        content = strip_specials(m.get("content") or "")
        if role == "_tools":
            ids += h.enc(f"<|start|>developer<|message|>{content}<|end|>")
        elif role == "assistant" and m.get("tool_calls"):
            if content:
                ids += h.enc("<|start|>assistant<|channel|>analysis"
                             f"<|message|>{content}<|end|>")
            for c in m["tool_calls"]:
                f = c.get("function", {})
                fname = strip_specials(f.get("name", "tool")) or "tool"
                fargs = strip_specials(f.get("arguments", ""))
                ids += h.enc(
                    "<|start|>assistant<|channel|>commentary "
                    f"to=functions.{fname} <|constrain|>json"
                    f"<|message|>{fargs}<|call|>")
        elif role == "tool":
            name = id2name.get(m.get("tool_call_id"), "tool") or "tool"
            ids += h.enc(f"<|start|>functions.{name} to=assistant"
                         f"<|channel|>commentary<|message|>{content}<|end|>")
        elif role == "assistant":
            ids += h.enc(f"<|start|>assistant<|channel|>final"
                         f"<|message|>{content}<|end|>")
        else:
            ids += h.enc(f"<|start|>{role}<|message|>{content}<|end|>")
    ids += h.enc("<|start|>assistant")
    return ids


# ----------------------------------------------------------- harmony IO
class ChannelParser:
    """Incremental parser for generated harmony tokens: feeds back
    (channel, text_delta) pairs, decoding per-channel so multi-byte
    characters never split."""

    def __init__(self, h: Harmony):
        self.h = h
        self.rid = {v: k for k, v in h.id.items()}
        self.mode = "text"
        self.channel = "final"
        self.recipient = None
        self.buf, self.printed = [], 0
        self.header = []

    def feed(self, t: int):
        """Returns list of (channel, delta) emitted by this token."""
        out = []
        name = self.rid.get(t)
        if name is None:
            if self.mode == "channel":
                self.header.append(t)
            else:
                self.buf.append(t)
                text = self.h.tok.decode(self.buf, skip_special_tokens=False)
                new = text[self.printed:]
                if new:
                    kind = ("tool:" + self.recipient) if self.recipient \
                        else self.channel
                    out.append((kind, new))
                    self.printed = len(text)
            return out
        if name == "<|channel|>":
            self.header, self.mode = [], "channel"
        elif name == "<|message|>":
            if self.mode == "channel":
                self.channel = self.h.tok.decode(
                    self.header, skip_special_tokens=False).strip()
                self.recipient = None
                for part in self.channel.replace("<|constrain|>", " ").split():
                    if part.startswith("to=functions."):
                        self.recipient = part[len("to=functions."):]
            self.buf, self.printed, self.mode = [], 0, "text"
        elif name in ("<|end|>", "<|return|>", "<|call|>"):
            self.buf, self.printed = [], 0
            self.channel, self.mode = "final", "text"
            self.recipient = None
        elif name == "<|start|>":
            self.buf, self.printed, self.mode = [], 0, "text"
        return out


# --------------------------------------------------------------- backend
class _EngineThread:
    """All MLX work runs on ONE dedicated thread that owns the model.
    MLX default streams are thread-local (mlx >= 0.32 aborts the process
    if arrays are evaluated on a thread without a stream), and
    ThreadingHTTPServer dispatches every request on a fresh thread — so
    the adapter marshals calls here instead."""

    def __init__(self):
        import queue
        self.q = queue.Queue()
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _loop(self):
        while True:
            fn, box, done = self.q.get()
            try:
                box.append(fn())
            except BaseException as e:   # noqa: BLE001 — marshalled to caller
                box.append(e)
            done.set()

    def call(self, fn):
        box, done = [], threading.Event()
        self.q.put((fn, box, done))
        done.wait()
        if isinstance(box[0], BaseException):
            raise box[0]
        return box[0]


class MlxAdapter:
    """Adapts midge_mlx.MidgeMLX to the EngineProc interface the
    Session expects (prefill/generate/set_sampling/restart/n_ctx).
    Every model call is executed on the dedicated engine thread."""

    def __init__(self, args):
        sys.path.insert(0, ROOT)
        self.eng_thread = _EngineThread()

        def _build():
            from midge_mlx.model import MidgeMLX
            return MidgeMLX(args.model_dir, ctx=args.ctx,
                            dense_bits=args.dense_bits,
                            cache_gb=args.cache_gb, device=args.device)
        self.m = self.eng_thread.call(_build)
        print(f"[serve] mlx backend on {self.m.device}, kernels: "
              f"{self.m.caps}", file=sys.stderr)
        self.pending, self.n_ctx = [], 0
        self.temp, self.topp, self.seed = 0.7, 0.9, args.seed

    def set_sampling(self, temp, topp, seed=None):
        self.temp, self.topp = temp, topp
        if seed is not None:
            self.seed = seed

    def prefill(self, ids):
        def _run():
            for t in self.pending + list(ids):
                self.m.forward(t)
                self.n_ctx += 1
            self.pending = []
        self.eng_thread.call(_run)

    def generate(self, ngen, stop_ids, on_token, chunk=0):
        return self.eng_thread.call(
            lambda: self._generate(ngen, stop_ids, on_token, chunk))

    def _generate(self, ngen, stop_ids, on_token, chunk=0):
        stop_ids = set(stop_ids)
        self.seed += 1
        last = None
        for t in self.m.generate([], ngen, temp=self.temp, topp=self.topp,
                                 stop_ids=stop_ids, seed=self.seed):
            last = t
            cont = on_token(t)
            if t in stop_ids or cont is False:
                # model.generate yields before forwarding; on stop or
                # early break the token was never forwarded
                self.pending = [t]
                return last
            self.n_ctx += 1
        return last

    def restart(self):
        def _run():
            self.m.reset()
            self.pending, self.n_ctx = [], 0
        self.eng_thread.call(_run)



class Session:
    """One engine + the message list its KV context currently encodes."""

    def __init__(self, args):
        self.args = args
        with open(os.path.join(args.model_dir, "spec.json")) as f:
            self.spec = json.load(f)
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(
            os.path.join(args.model_dir, "tokenizer.json"))
        self.h = Harmony(self.tok, self.spec)
        if args.backend == "mlx":
            self.eng = MlxAdapter(args)
        else:
            self.eng = EngineProc(mp.engine_path(), args.model_dir,
                                  args.ctx, 1.0, 1.0, args.seed,
                                  self.h.stop_ids, args.preload_gb)
        self.msgs = []             # messages currently in the engine context
        self.lock = threading.Lock()
        self.model_name = os.path.basename(os.path.normpath(args.model_dir))

    # -- context management ------------------------------------------
    def _sync(self, messages):
        """Bring the engine context to `messages` + generation prefix,
        prefilling as little as possible. Returns (full_prompt_tokens,
        cached_tokens) — OpenAI usage semantics: prompt_tokens counts the
        whole conversation; cached_tokens is the part the session cache
        let us skip."""
        n = len(self.msgs)
        if n and len(messages) > n and \
                [canon(m) for m in messages[:n]] == [canon(m) for m in self.msgs]:
            delta = messages[n:]
        else:
            if self.msgs or self.eng.n_ctx:
                self.eng.restart()
            delta = messages
            self.msgs = []
        ids = render_messages(self.h, delta)
        cached = self.eng.n_ctx if self.msgs else 0
        if cached + len(ids) + 8 > self.args.ctx:
            raise EngineError(
                f"request needs {cached + len(ids)} prompt tokens but the "
                f"server context is {self.args.ctx} — start the server with "
                "a larger --ctx or shorten the conversation/tools")
        self.eng.prefill(ids)
        self.msgs = self.msgs + list(delta)
        return cached + len(ids), cached

    def chat(self, messages, max_tokens, temp, topp, stop_strs, on_event,
             seed=None):
        try:
            return self._chat(messages, max_tokens, temp, topp, stop_strs,
                              on_event, seed)
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception:
            # unknown engine state: reset so the next request works
            self.msgs = []
            try:
                self.eng.restart()
            except Exception:
                pass
            raise

    def _chat(self, messages, max_tokens, temp, topp, stop_strs, on_event,
              seed=None):
        """Run one chat turn. on_event(channel, delta) streams text.
        Returns (final_text, reasoning_text, finish_reason, usage)."""
        with self.lock:
            n_prompt, n_cached = self._sync(messages)
            self.eng.set_sampling(0.7 if temp is None else float(temp),
                                  0.9 if topp is None else float(topp),
                                  seed=int(seed) if seed is not None else None)
            parser = ChannelParser(self.h)
            final, reasoning, tool_args = [], [], []
            state = {"stopped": False, "n_gen": 0, "tool": None}

            def on_token(t):
                state["n_gen"] += 1
                for ch, delta in parser.feed(t):
                    if ch == "final":
                        final.append(delta)
                        if stop_strs and any(ss in "".join(final)
                                             for ss in stop_strs):
                            state["stopped"] = True
                            return False
                        on_event("final", delta)
                    elif ch.startswith("tool:"):
                        name = ch[5:]
                        if state["tool"] != name:
                            state["tool"] = name
                            on_event("tool_start", name)
                        tool_args.append(delta)
                        on_event("tool_args", delta)
                    else:
                        reasoning.append(delta)
                        on_event("reasoning", delta)
                return True

            budget = min(max_tokens, self.args.ctx - self.eng.n_ctx - 1)
            if budget <= 0:
                raise EngineError("context full — shorten history or raise --ctx")
            last = self.eng.generate(budget, self.h.stop_ids, on_token,
                                     chunk=self.args.chunk)
            final_text = "".join(final)
            reasoning_text = "".join(reasoning)
            tool_calls = []
            if state["stopped"]:
                fin = "stop"
                for ss in stop_strs:
                    i = final_text.find(ss)
                    if i >= 0:
                        final_text = final_text[:i]
                self.msgs = []
                self.eng.restart()      # context has extra tokens: resync later
            elif last in self.h.stop_ids and state["tool"]:
                fin = "tool_calls"
                call = {"id": "call_" + uuid.uuid4().hex[:20],
                        "type": "function",
                        "function": {"name": state["tool"],
                                     "arguments": "".join(tool_args)}}
                self.msgs = self.msgs + [
                    {"role": "assistant", "content": None,
                     "tool_calls": [call]}]
                tool_calls = [call]
            elif last in self.h.stop_ids:
                fin = "stop"            # clean end: context is reusable
                self.msgs = self.msgs + [
                    {"role": "assistant", "content": final_text}]
            else:
                fin = "length"          # partial reply in context: not reusable
                self.msgs = []
                self.eng.restart()
            usage = {"prompt_tokens": n_prompt,
                     "completion_tokens": state["n_gen"],
                     "total_tokens": n_prompt + state["n_gen"],
                     "prompt_tokens_details": {"cached_tokens": n_cached}}
            return final_text, reasoning_text, fin, usage, tool_calls


# ----------------------------------------------------------------- http
def now():
    return int(time.time())


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "midge"
    S: Session = None            # set at startup

    # -- helpers -------------------------------------------------------
    def _cors(self):
        """F3: no wildcard. Only an origin the operator named is echoed.

        Browsers are the only clients that send Origin; curl, the openai
        SDK and agent frameworks do not, so the default of sending no CORS
        headers at all costs them nothing. `Access-Control-Allow-Origin: *`
        on an unauthenticated local server let any page the user happened
        to visit drive the model — and, with --upstream set, spend the
        operator's API key."""
        allowed = self.S.args.cors_origin
        if not allowed:
            return
        origin = self.headers.get("Origin")
        if origin and (allowed == "*" or origin == allowed):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Expose-Headers", "X-Midge-Route")

    def _authed(self) -> bool:
        """F3: bearer-token check. No key configured = open, as before."""
        want = self.S.args.api_key
        if not want:
            return True
        got = self.headers.get("Authorization", "")
        if got.startswith("Bearer "):
            got = got[7:]
        # constant-time compare so the key can't be recovered by timing
        import hmac
        return hmac.compare_digest(got.strip(), want)

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _err(self, code, msg):
        self._json(code, {"error": {"message": msg, "type": "invalid_request_error"}})

    UPSTREAM_COOLDOWN = 30.0     # seconds of straight-local after a failure

    def _decide_route(self, body):
        """F3: a request may pin itself *more* private, never less.

        "midge_route" is a privacy control, so honouring "local" from any
        client is correct — that is the direction that keeps data on the
        machine. Honouring "cloud"/"auto" is not: it let a caller override
        the operator's policy and bill the operator's upstream key. Those
        values now only narrow what the operator already permitted."""
        want = body.pop("midge_route", None)
        mode = self.S.args.route
        if want == "local":
            return "local"
        if want in ("cloud", "auto") and mode == "local":
            return "local"           # operator said local-only; client cannot lift it
        if want in ("cloud", "auto"):
            mode = want
        if not self.S.args.upstream:
            return "local"
        if mode == "auto" and time.time() < getattr(self.S, "up_down_until", 0):
            return "local"           # breaker open: don't re-pay the timeout
        return mode

    def _relay_upstream(self, body, stream):
        """Forward to the upstream OpenAI-compatible API; stream verbatim."""
        a = self.S.args
        fwd = {k: v for k, v in body.items() if k != "midge_route"}
        if a.upstream_model:
            fwd["model"] = a.upstream_model
        hdrs = {"Content-Type": "application/json"}
        if a.upstream_key:
            hdrs["Authorization"] = "Bearer " + a.upstream_key
        req = urllib.request.Request(
            a.upstream.rstrip("/") + "/chat/completions",
            data=json.dumps(fwd).encode(), headers=hdrs)
        resp = urllib.request.urlopen(req, timeout=a.upstream_timeout)
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self._cors()
            self.send_header("X-Midge-Route", "cloud")
            self.end_headers()
            self.close_connection = True
            while True:
                chunk = resp.read(8192)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        else:
            data = json.loads(resp.read())
            data["midge_served_by"] = "cloud:" + str(data.get("model", "?"))
            payload = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self._cors()
            self.send_header("X-Midge-Route", "cloud")
            self.end_headers()
            self.wfile.write(payload)

    def _sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        # SSE bodies have no length framing: close delimits the stream
        self.send_header("Connection", "close")
        self._cors()
        self.end_headers()
        self.close_connection = True

    def _sse(self, obj):
        self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
        self.wfile.flush()

    def log_message(self, fmt, *a):
        print(f"[serve] {self.address_string()} {fmt % a}", file=sys.stderr)

    # -- routes --------------------------------------------------------
    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        if self.S.args.cors_origin:
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers",
                             "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.end_headers()

    MAX_BODY = 32 << 20          # 32 MiB: generous for chat, bounded for abuse

    def do_GET(self):
        if self.path != "/health" and not self._authed():
            return self._err(401, "missing or invalid API key")
        if self.path == "/health":
            return self._json(200, {"status": "ok",
                                    "model": self.S.model_name,
                                    "context_tokens": self.S.eng.n_ctx})
        if self.path in ("/v1/models", "/models"):
            return self._json(200, {"object": "list", "data": [{
                "id": self.S.model_name, "object": "model",
                "created": now(), "owned_by": "midge"}]})
        if self.path.startswith(("/v1/models/", "/models/")):
            name = self.path.rsplit("/", 1)[1]
            if name == self.S.model_name:
                return self._json(200, {"id": name, "object": "model",
                                        "created": now(), "owned_by": "midge"})
            return self._err(404, f"model {name!r} not found")
        self._err(404, f"no route {self.path}")

    def do_POST(self):
        if not self._authed():
            return self._err(401, "missing or invalid API key")
        try:
            n = int(self.headers.get("Content-Length", 0))
        except ValueError:
            return self._err(400, "bad Content-Length")
        if n < 0 or n > self.MAX_BODY:
            return self._err(413, f"request body exceeds {self.MAX_BODY} bytes")
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception as e:
            return self._err(400, f"bad JSON: {e}")
        if self.path in ("/v1/chat/completions", "/chat/completions"):
            return self.chat_completions(body)
        if self.path in ("/v1/completions", "/completions"):
            return self.completions(body)
        self._err(404, f"no route {self.path}")

    def chat_completions(self, body):
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            return self._err(400, "messages: non-empty list required")
        def _norm(m):
            out = {"role": m.get("role", "user"),
                   "content": _content_str(m.get("content", ""))}
            if m.get("tool_calls"):
                out["tool_calls"] = m["tool_calls"]
            if m.get("tool_call_id"):
                out["tool_call_id"] = m["tool_call_id"]
            return out
        msgs = [_norm(m) for m in msgs]
        if msgs[0]["role"] != "system":
            msgs = [{"role": "system",
                     "content": self.S.args.system}] + msgs
        route = self._decide_route(body)
        if route in ("cloud", "auto"):
            try:
                return self._relay_upstream(body, bool(body.get("stream")))
            except (BrokenPipeError, ConnectionResetError):
                raise
            except Exception as e:
                if route == "cloud":
                    return self._err(502, f"upstream failed: {e}")
                self.S.up_down_until = time.time() + self.UPSTREAM_COOLDOWN
                # auto: transparent local fallback
        tools = body.get("tools") or []
        if tools:
            sysmsg = msgs[0]
            if "Valid channels" not in sysmsg["content"]:
                sysmsg["content"] += (
                    "\n# Valid channels: analysis, commentary, final. "
                    "Channel must be added to every message.\n"
                    "Calls to these tools must go to the commentary "
                    "channel: 'functions'.")
            msgs.insert(1, {"role": "_tools",
                            "content": tools_developer_text(tools)})
        max_tokens = int(body.get("max_tokens")
                         or body.get("max_completion_tokens") or 1024)
        temp = body.get("temperature")
        topp = body.get("top_p")
        stop = body.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]
        stream = bool(body.get("stream"))
        # reasoning controls: the standard reasoning_effort field sets the
        # harmony "Reasoning:" level; "none" hides the analysis channel.
        # enable_thinking (extension) explicitly shows/hides it.
        effort = body.get("reasoning_effort")
        include_reasoning = bool(body.get("include_reasoning", True))
        if effort == "none":
            include_reasoning = False
            effort = "low"
        if "enable_thinking" in body:
            include_reasoning = bool(body["enable_thinking"])
        if effort in ("low", "medium", "high"):
            sysmsg = msgs[0]
            if "Reasoning:" not in sysmsg["content"]:
                sysmsg["content"] += f"\nReasoning: {effort}"
        rid = "chatcmpl-" + uuid.uuid4().hex[:24]
        base = {"id": rid, "object": "chat.completion.chunk",
                "created": now(), "model": self.S.model_name}

        if stream:
            self._sse_start()
            self._sse({**base, "choices": [{"index": 0, "delta":
                      {"role": "assistant", "content": ""},
                      "finish_reason": None}]})

            tstate = {"id": None}

            def on_event(ch, delta):
                try:
                    if ch == "final":
                        self._sse({**base, "choices": [{"index": 0,
                                  "delta": {"content": delta},
                                  "finish_reason": None}]})
                    elif ch == "tool_start":
                        tstate["id"] = "call_" + uuid.uuid4().hex[:20]
                        self._sse({**base, "choices": [{"index": 0, "delta": {
                                  "tool_calls": [{"index": 0, "id": tstate["id"],
                                                  "type": "function",
                                                  "function": {"name": delta,
                                                               "arguments": ""}}]},
                                  "finish_reason": None}]})
                    elif ch == "tool_args":
                        self._sse({**base, "choices": [{"index": 0, "delta": {
                                  "tool_calls": [{"index": 0,
                                                  "function": {"arguments": delta}}]},
                                  "finish_reason": None}]})
                    elif include_reasoning:
                        self._sse({**base, "choices": [{"index": 0,
                                  "delta": {"reasoning_content": delta},
                                  "finish_reason": None}]})
                except (BrokenPipeError, ConnectionResetError):
                    raise
            try:
                final, reasoning, fin, usage, tool_calls = self.S.chat(
                    msgs, max_tokens, temp, topp, stop, on_event,
                    seed=body.get("seed"))
            except (BrokenPipeError, ConnectionResetError):
                self.S.msgs = []
                self.S.eng.restart()
                return
            except EngineError as e:
                self._sse({**base, "choices": [],
                           "error": {"message": str(e)}})
                self.wfile.write(b"data: [DONE]\n\n")
                return
            usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
            self._sse({**base, "choices": [{"index": 0, "delta": {},
                      "finish_reason": fin}], "usage": usage})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        try:
            final, reasoning, fin, usage, tool_calls = self.S.chat(
                msgs, max_tokens, temp, topp, stop, lambda ch, d: None,
                seed=body.get("seed"))
        except EngineError as e:
            return self._err(500, str(e))
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        message = {"role": "assistant",
                   "content": None if tool_calls else final}
        if tool_calls:
            message["tool_calls"] = tool_calls
        if reasoning and include_reasoning:
            message["reasoning_content"] = reasoning
        self._json(200, {"id": rid, "object": "chat.completion",
                         "created": now(), "model": self.S.model_name,
                         "midge_served_by": "local",
                         "choices": [{"index": 0, "message": message,
                                      "finish_reason": fin}],
                         "usage": usage})

    def completions(self, body):
        prompt = body.get("prompt", "")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        msgs = [{"role": "system", "content": self.S.args.system},
                {"role": "user", "content": str(prompt)}]
        max_tokens = int(body.get("max_tokens") or 256)
        stop = body.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]
        try:
            final, _, fin, usage, _tc = self.S.chat(
                msgs, max_tokens, body.get("temperature"),
                body.get("top_p"), stop, lambda ch, d: None)
        except EngineError as e:
            return self._err(500, str(e))
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        self._json(200, {"id": "cmpl-" + uuid.uuid4().hex[:24],
                         "object": "text_completion", "created": now(),
                         "model": self.S.model_name,
                         "choices": [{"index": 0, "text": final,
                                      "finish_reason": fin,
                                      "logprobs": None}],
                         "usage": usage})


def _content_str(c):
    """Accept both plain-string and OpenAI content-part-list messages."""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c
                       if isinstance(p, dict) and p.get("type") == "text")
    return str(c)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="midge serve")
    ap.add_argument("model_dir")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8420)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--preload-gb", type=float, default=0)
    ap.add_argument("--backend", default="c", choices=["c", "mlx"],
                    help="c = midged subprocess; mlx = in-process MLX "
                         "(Apple Silicon Metal or CUDA via mlx[cuda])")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu"],
                    help="mlx backend only")
    ap.add_argument("--cache-gb", type=float, default=2.0,
                    help="mlx backend: expert LRU budget")
    ap.add_argument("--dense-bits", type=int, default=8,
                    choices=[4, 8, 16, 32], help="mlx backend")
    ap.add_argument("--chunk", type=int, default=8,
                    help="generation chunk size (stop strings are checked "
                         "between chunks)")
    ap.add_argument("--upstream", default=None, metavar="URL",
                    help="OpenAI-compatible base URL (e.g. https://api.openai.com/v1) "
                         "for hybrid routing: cloud speed when permitted, "
                         "local fallback always")
    ap.add_argument("--upstream-key", default=os.environ.get("MIDGE_UPSTREAM_KEY"),
                    help="API key for --upstream (or env MIDGE_UPSTREAM_KEY)")
    ap.add_argument("--upstream-timeout", type=float, default=30.0,
                    metavar="SEC", help="per-socket-op relay timeout "
                    "(streams may run longer while bytes keep flowing)")
    ap.add_argument("--upstream-model", default=None,
                    help="model name to request upstream")
    ap.add_argument("--route", default=None, choices=["local", "cloud", "auto"],
                    help="local = never leave this machine; cloud = always relay "
                         "(502 if upstream fails); auto = relay with transparent "
                         "local fallback. Default: auto if --upstream is set, "
                         "else local. Per-request override: \"midge_route\"")
    ap.add_argument("--api-key", default=os.environ.get("MIDGE_API_KEY"),
                    help="require this bearer token on every request "
                         "(or env MIDGE_API_KEY). Mandatory with --upstream, "
                         "so relay access is never anonymous.")
    ap.add_argument("--cors-origin", default=None, metavar="ORIGIN",
                    help="echo Access-Control-Allow-Origin for this exact "
                         "origin (e.g. http://localhost:3000). Off by default: "
                         "non-browser clients never need it, and a wildcard "
                         "lets any visited page use this server. \"*\" allows "
                         "all origins — only sensible together with --api-key.")
    ap.add_argument("--system", default="You are a helpful assistant.\n"
                    "Reasoning: low",
                    help="system prompt used when the client sends none")
    args = ap.parse_args(argv)
    if args.route is None:
        args.route = "auto" if args.upstream else "local"
    if args.route in ("cloud", "auto") and not args.upstream:
        ap.error(f"--route {args.route} requires --upstream")
    # F3: an anonymous server that can spend a cloud key is the finding.
    if args.upstream and not args.api_key:
        ap.error("--upstream requires --api-key (or env MIDGE_API_KEY): without "
                 "one, anything that can reach this port — including a web page "
                 "in your browser — can bill your upstream account. Use "
                 "--api-key \"$(python3 -c 'import secrets;print(secrets.token_urlsafe(24))')\"")
    if args.cors_origin == "*" and not args.api_key:
        ap.error("--cors-origin '*' requires --api-key: it lets any website "
                 "read this server's responses")

    Handler.S = Session(args)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[serve] {Handler.S.model_name} on http://{args.host}:{args.port}/v1"
          f" · ctx {args.ctx} · OpenAI-compatible"
          f" · auth {'on' if args.api_key else 'off'}"
          f" · cors {args.cors_origin or 'off'}", file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
