"""Zero-dependency OpenAI-compatible verifiable local HTTP server with SSE."""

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

        def _write_sse(self, payload: dict[str, Any] | str) -> None:
            chunk = payload if isinstance(payload, str) else json.dumps(payload)
            self.wfile.write(f"data: {chunk}\n\n".encode("utf-8"))
            self.wfile.flush()

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                with state.lock:
                    caps = state.engine.hw_caps()
                    mhash = state.engine.model_hash()
                self._send_json(200, {"status": "ok", "model_hash": mhash, "hw_caps": caps})
                return
            self._send_json(404, {"error": "not_found"})

        def _handle_sse(
            self,
            prompt_text: str,
            max_tokens: int,
            backend: int,
            bname: str,
            use_spec: bool,
            seed: int,
            is_chat: bool,
        ) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            emitted: list[int] = []

            def _emit(tok_id: int, piece: str) -> bool:
                emitted.append(tok_id)
                if is_chat:
                    evt = {
                        "object": "chat.completion.chunk",
                        "backend": bname,
                        "choices": [{"index": 0, "delta": {"content": piece}, "token": tok_id}],
                    }
                else:
                    evt = {
                        "object": "text_completion",
                        "backend": bname,
                        "choices": [{"index": 0, "text": piece, "token": tok_id}],
                    }
                self._write_sse(evt)
                return True

            with state.lock:
                tok_s, receipt = state.engine.generate_stream(
                    prompt_text=prompt_text,
                    on_token=_emit,
                    max_new_tokens=max_tokens,
                    backend=backend,
                    use_speculative=use_spec,
                    seed=seed,
                )
            self._write_sse(
                {
                    "id": f"bf158-{receipt['merkle_root'][:12]}",
                    "object": "chat.completion.chunk" if is_chat else "text_completion",
                    "backend": bname,
                    "tokens": emitted,
                    "tokens_per_sec": round(tok_s, 2),
                    "finish_reason": "stop",
                    "merkle_receipt": receipt,
                }
            )
            self._write_sse("[DONE]")

        def do_POST(self) -> None:  # noqa: N802
            try:
                req = self._read_json()
            except Exception:
                self._send_json(400, {"error": "invalid_json"})
                return

            try:
                if self.path in ("/v1/completions", "/v1/chat/completions"):
                    is_chat = self.path == "/v1/chat/completions"
                    bname = str(req.get("backend", "neon")).lower()
                    backend = _BACKEND_MAP.get(bname, BACKEND_NEON)
                    max_tokens = int(req.get("max_tokens", 8))
                    seed = int(req.get("seed", 42))
                    greedy = bool(req.get("greedy", True))
                    use_spec = bool(req.get("speculative", False))
                    stream = bool(req.get("stream", False))
                    if not is_chat:
                        prompt_raw = req.get("prompt", [1, 2, 3])
                    else:
                        msgs = req.get("messages", [])
                        prompt_raw = " ".join(str(m.get("content", "")) for m in msgs) or "hello"

                    if stream:
                        p_str = (
                            " ".join(str(t) for t in prompt_raw)
                            if isinstance(prompt_raw, list)
                            else str(prompt_raw)
                        )
                        self._handle_sse(p_str, max_tokens, backend, bname, use_spec, seed, is_chat)
                        return

                    with state.lock:
                        vocab = state.engine.config.vocab_size
                        tok_s = 0.0
                        if isinstance(prompt_raw, list):
                            prompt = [int(t) % vocab for t in prompt_raw]
                            tokens, receipt = state.engine.generate(
                                prompt=prompt, max_new_tokens=max_tokens,
                                backend=backend, seed=seed, greedy=greedy,
                            )
                        else:
                            tokens, tok_s, receipt = state.engine.generate_text(
                                prompt_text=str(prompt_raw), max_new_tokens=max_tokens,
                                backend=backend, use_speculative=use_spec, seed=seed,
                            )
                    token_str = " ".join(str(t) for t in tokens)
                    if not is_chat:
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
