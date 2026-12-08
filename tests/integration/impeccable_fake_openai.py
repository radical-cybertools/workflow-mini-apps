"""A fake OpenAI-compatible model server for the agentic-impeccable tests: the live planner's
path (``--planner live``, Flowgentic's ``HTTPTransport``) runs in CI against it.

It answers each chat completion from a recorded fixture run (pre-flight F28): the reply's tool
calls are the calls the fixture run committed for the observation the request shows, found by
the latest observation's marker (its agent and ``obs`` hash). So a live run of the same config
and targets repeats the fixture's decisions. A warm-up call gets its level's fixed call. A
request with OpenRouter's ``provider`` field gets an OpenRouter-shaped reply: the requested
model, the provider that served it, and ``usage.cost``. It serves ``GET /v1/models`` and vLLM's
``GET /version``, and refuses a request without the key.

Only the standard library and the example's ``impeccable.prompts`` (no Flowgentic), so the test
module imports it at the top."""

import json
import threading
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from impeccable.prompts import WARMUP, WARMUP_CALLS, parse_marker

MODEL = "fake-qwen"
ROOT = "fake/Fake-Qwen-8B"
VLLM = "0.0.fake"
PROVIDER = "FakeCloud"
COST = 0.00025  # USD per OpenRouter-shaped reply


def latest_marker(messages) -> dict | None:
    """The marker of the request's latest observation, as the transports read it."""
    for m in reversed(messages):
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            try:
                return parse_marker(m["content"])
            except ValueError:
                continue
    return None


class _Http(ThreadingHTTPServer):
    daemon_threads = True


class FakeOpenAI:
    """The server, on 127.0.0.1, answering from ``decisions`` (a fixture run's
    ``decisions.jsonl`` records). ``endpoints`` and ``key`` are the paths of the endpoints file
    (one line, this server's ``/v1`` URL) and the key file, written into ``directory``.
    ``openrouter_key`` is the path of a second key file, OpenRouter's in the tests. ``bodies``
    keeps every chat request, and ``auth`` the key each one carried (``"key"`` or
    ``"openrouter_key"``). ``keys``: both keys' values, which no file the tests read may hold.
    ``answer(level, marker, body)``, when set, gives the calls (``[(name, args)]``) for an
    observation the decisions do not have, else the reply has no tool call. ``models``: what
    ``GET /v1/models`` lists (each entry's ``id`` and ``root``)."""

    def __init__(self, directory, decisions, *, key="fake-key-5f1c", openrouter_key="fake-or-9b2e"):
        self.keys = {key: "key", openrouter_key: "openrouter_key"}
        self.models = [{"id": MODEL, "root": ROOT}]
        self.bodies: list[dict] = []
        self.auth: list[str] = []
        self.answer = None
        self._failing: list[str] = []
        self._hold: dict[str, float] = {}  # what to hold ("warmup" or "all"), seconds
        self._released = threading.Event()
        self._n = 0
        self._lock = threading.Lock()
        self._decisions = defaultdict(list)
        for rec in decisions:
            self._decisions[rec["agent"], rec["obs_hash"]].append(rec)
        for recs in self._decisions.values():
            recs.sort(key=lambda r: r["index"])
        self.http = _Http(("127.0.0.1", 0), self._handler())
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}/v1"
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.endpoints = str(directory / "endpoints")
        self.key = str(directory / "api-key")
        self.openrouter_key = str(directory / "openrouter-key")
        Path(self.endpoints).write_text(self.url + "\n")
        Path(self.key).write_text(key + "\n")
        Path(self.openrouter_key).write_text(openrouter_key + "\n")

    def fail_always_for(self, prefix: str) -> None:
        """Answer 500 to every call whose observation's agent is ``prefix`` or one of its jobs
        (``T0`` names ``T0`` and ``T0/d3``)."""
        self._failing.append(prefix)

    def hold(self, what: str, seconds: float) -> None:
        """Hold the warm-up calls (``what="warmup"``) or every call (``"all"``) ``seconds``
        before answering, or until the server stops."""
        self._hold[what] = seconds

    def __enter__(self):
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._released.set()
        self.http.shutdown()
        self.http.server_close()

    # ---- answers

    def _fails(self, agent: str) -> bool:
        return any(agent == p or agent.startswith(p + "/") for p in self._failing)

    def _calls(self, body: dict, marker: dict | None) -> list[tuple[str, dict]]:
        names = {t["function"]["name"] for t in body.get("tools") or []}
        level = "coordinator" if "screen" in names else "executor"
        if marker is None:
            return []
        if marker["agent"] == WARMUP:
            return [WARMUP_CALLS[level]]
        recs = self._decisions.get((marker["agent"], marker["obs"]))
        if recs:
            return [(r["tool"], r["args"]) for r in recs]
        return list(self.answer(level, marker, body) or []) if self.answer else []

    def completion(self, body: dict) -> tuple[int, dict]:
        marker = latest_marker(body.get("messages") or [])
        agent = (marker or {}).get("agent", "")
        held = self._hold.get("all", self._hold.get("warmup") if agent == WARMUP else None)
        if held:
            self._released.wait(held)
        if self._fails(agent):
            return 500, {"error": {"message": "fake: failing on purpose"}}
        with self._lock:
            self._n += 1
            n = self._n
        calls = [
            {
                "id": f"chatcmpl-tool-{n}-{i}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            for i, (name, args) in enumerate(self._calls(body, marker))
        ]
        message = {"role": "assistant", "content": None if calls else "No call fits."}
        if calls:
            message["tool_calls"] = calls
        prompt = len(json.dumps(body["messages"])) // 4
        usage = {
            "prompt_tokens": prompt,
            "completion_tokens": 10 * len(calls) + 1,
            "total_tokens": prompt + 10 * len(calls) + 1,
            "prompt_tokens_details": {"cached_tokens": prompt // 2},
        }
        reply = {
            "id": f"chatcmpl-{n}",
            "object": "chat.completion",
            "model": MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if calls else "stop",
                }
            ],
            "usage": usage,
        }
        if "provider" in body:  # OpenRouter's request: its reply's shape
            reply.update(model=body["model"], provider=PROVIDER)
            usage["cost"] = COST
        return 200, reply

    def _handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return None

            def reply(self, status, body):
                data = json.dumps(body).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:  # the client gave up on a held call
                    pass

            def authorized(self) -> bool:
                said = self.headers.get("Authorization", "")
                if said.removeprefix("Bearer ") in server.keys:
                    self.key_name = server.keys[said.removeprefix("Bearer ")]
                    return True
                self.reply(401, {"error": {"message": "fake: wrong key"}})
                return False

            def do_GET(self):
                if self.path == "/version":
                    self.reply(200, {"version": VLLM})
                elif self.path == "/v1/models" and self.authorized():
                    data = [{**m, "object": "model", "parent": None} for m in server.models]
                    self.reply(200, {"object": "list", "data": data})
                elif self.path != "/v1/models":
                    self.reply(404, {"error": {"message": "fake: no such path"}})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path != "/v1/chat/completions":
                    self.reply(404, {"error": {"message": "fake: no such path"}})
                    return
                if not self.authorized():
                    return
                with server._lock:
                    server.bodies.append(body)
                    server.auth.append(self.key_name)
                self.reply(*server.completion(body))

        return Handler
