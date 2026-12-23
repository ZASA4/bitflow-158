"""Zero-dependency OpenAI-compatible verifiable local HTTP server."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .binding import (
    BACKEND_METAL,
    BACKEND_MT,
    BACKEND_NEON,
    BACKEND_SCALAR,
    BitFlowEngine,
    BitFlowError,
)

_BACKEND_MAP = {
    "scalar": BACKEND_SCALAR,
    "neon": BACKEND_NEON,
    "mt": BACKEND_MT,
    "metal": BACKEND_METAL,
}


class ServerState:
    def __init__(self, engine: BitFlowEngine) -> None:
        self.engine = engine
        self.lock = threading.Lock()


def _text_to_tokens(text: str, vocab_size: int) -> list[int]:
    if not text:
        return [1]
    return [((b % (vocab_size - 1)) + 1) for b in text.encode("utf-8")[:64]]


def _make_handler(state: ServerState) -> type[BaseHTTPRequestHandler]:
    class BitFlowHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                with state.lock:
                    caps = state.engine.hw_caps()
                    mhash = state.engine.model_hash()
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model_hash": mhash,
                        "hw_caps": caps,
                    },
                )
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                req = self._read_json()
            except Exception:
                self._send_json(400, {"error": "invalid_json"})
                return

            try:
                if self.path in ("/v1/completions", "/v1/chat/completions"):
                    bname = str(req.get("backend", "neon")).lower()
                    backend = _BACKEND_MAP.get(bname, BACKEND_NEON)
                    max_tokens = int(req.get("max_tokens", 8))
                    seed = int(req.get("seed", 42))
                    greedy = bool(req.get("greedy", True))
                    if self.path == "/v1/completions":
                        prompt_raw = req.get("prompt", [1, 2, 3])
                    else:
                        msgs = req.get("messages", [])
                        prompt_raw = " ".join(
                            str(m.get("content", "")) for m in msgs
                        ) or "hello"
                    with state.lock:
                        vocab = state.engine.config.vocab_size
                        use_spec = bool(req.get("speculative", False))
                        tok_s = 0.0
                        if isinstance(prompt_raw, list):
                            prompt = [int(t) % vocab for t in prompt_raw]
                            tokens, receipt = state.engine.generate(
                                prompt=prompt,
                                max_new_tokens=max_tokens,
                                backend=backend,
                                seed=seed,
                                greedy=greedy,
                            )
                        else:
                            tokens, tok_s, receipt = state.engine.generate_text(
                                prompt_text=str(prompt_raw),
                                max_new_tokens=max_tokens,
                                backend=backend,
                                use_speculative=use_spec,
                                seed=seed,
                            )
                    token_str = " ".join(str(t) for t in tokens)
                    if self.path == "/v1/completions":
                        self._send_json(
                            200,
                            {
                                "id": f"bf158-{receipt['merkle_root'][:12]}",
                                "object": "text_completion",
                                "backend": bname,
                                "tokens_per_sec": round(tok_s, 2),
                                "choices": [{"index": 0, "text": token_str, "tokens": tokens}],
                                "merkle_receipt": receipt,
                            },
                        )
                    else:
                        self._send_json(
                            200,
                            {
                                "id": f"bf158-chat-{receipt['merkle_root'][:12]}",
                                "object": "chat.completion",
                                "backend": bname,
                                "tokens_per_sec": round(tok_s, 2),
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": {"role": "assistant", "content": token_str},
                                        "tokens": tokens,
                                    }
                                ],
                                "merkle_receipt": receipt,
                            },
                        )
                    return

                if self.path == "/v1/verify":
                    receipt = req.get("merkle_receipt") or req.get("receipt")
                    if receipt is None:
                        self._send_json(400, {"verified": False, "error": "missing_receipt"})
                        return
                    with state.lock:
                        ok = state.engine.verify_receipt(receipt)
                    self._send_json(200 if ok else 400, {"verified": ok})
                    return

                if self.path == "/v1/ttt/adapt":
                    with state.lock:
                        dim = state.engine.config.dim
                        vocab = state.engine.config.vocab_size
                        x = [int(v) for v in req.get("x", [5] * dim)]
                        y = [int(v) for v in req.get("target_y", [20] * vocab)]
                        metrics = state.engine.ttt_adapt(x, y)
                        mhash = state.engine.model_hash()
                    self._send_json(200, {"metrics": metrics, "model_hash": mhash})
                    return

                if self.path == "/v1/ttt/rollback":
                    with state.lock:
                        state.engine.ttt_rollback()
                        mhash = state.engine.model_hash()
                    self._send_json(200, {"rolled_back": True, "model_hash": mhash})
                    return

                self._send_json(404, {"error": "not_found"})
            except (BitFlowError, ValueError, TypeError) as exc:
                self._send_json(400, {"error": str(exc)})

    return BitFlowHandler


def create_server(
    engine: BitFlowEngine, host: str = "127.0.0.1", port: int = 8080
) -> ThreadingHTTPServer:
    state = ServerState(engine)
    return ThreadingHTTPServer((host, port), _make_handler(state))
