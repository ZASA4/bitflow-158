"""Zero-dependency OpenAI-compatible verifiable HTTP server (SSE + Ed25519 + Prometheus)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .binding import (
    BACKEND_AUTO, BACKEND_I2S_SDOT, BACKEND_METAL, BACKEND_METAL_GRAPH,
    BACKEND_MT, BACKEND_NEON, BACKEND_SCALAR, BitFlowEngine, BitFlowError,
)

_BACKEND_MAP = {
    "scalar": BACKEND_SCALAR, "neon": BACKEND_NEON, "mt": BACKEND_MT,
    "metal": BACKEND_METAL, "i2s": BACKEND_I2S_SDOT,
    "metal-graph": BACKEND_METAL_GRAPH, "auto": BACKEND_AUTO,
}


class ServerState:
    def __init__(self, engine: BitFlowEngine) -> None:
        self.engine = engine
        self.lock = threading.Lock()
        self.last_tok_s = 0.0
        self.active_batch = 0
        self.ttt_max_drift = 0
        self.verified_attestations = 0
        self.radix_hits = 0
        self.radix_total = 0

    def prometheus_text(self) -> str:
        ratio = (self.radix_hits / self.radix_total) if self.radix_total > 0 else 0.0
        return (
            "# TYPE bitflow_tokens_per_second gauge\n"
            f"bitflow_tokens_per_second {self.last_tok_s:.2f}\n"
            "# TYPE bitflow_radix_prefix_hit_ratio gauge\n"
            f"bitflow_radix_prefix_hit_ratio {ratio:.4f}\n"
            "# TYPE bitflow_active_batch_size gauge\n"
            f"bitflow_active_batch_size {self.active_batch}\n"
            "# TYPE bitflow_ttt_max_drift gauge\n"
            f"bitflow_ttt_max_drift {self.ttt_max_drift}\n"
            "# TYPE bitflow_verified_attestations_total counter\n"
            f"bitflow_verified_attestations_total {self.verified_attestations}\n"
        )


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
            if self.path == "/v1/attestation/pubkey":
                with state.lock:
                    pk = state.engine.attestation_pubkey_hex()
                self._send_json(200, {"algorithm": "ed25519", "pubkey_hex": pk})
                return
            if self.path == "/metrics":
                with state.lock:
                    body = state.prometheus_text().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_json(404, {"error": "not_found"})

        def _handle_sse(self, prompt_text: str, max_tokens: int, backend: int,
                        bname: str, use_spec: bool, seed: int, is_chat: bool) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            emitted: list[int] = []

            def _emit(tok_id: int, piece: str) -> bool:
                emitted.append(tok_id)
                delta = {"delta": {"content": piece}, "token": tok_id} if is_chat else {"text": piece, "token": tok_id}
                self._write_sse({"object": "chat.completion.chunk" if is_chat else "text_completion", "backend": bname, "choices": [{"index": 0, **delta}]})
                return True

            with state.lock:
                tok_s, receipt = state.engine.generate_stream(
                    prompt_text=prompt_text, on_token=_emit, max_new_tokens=max_tokens,
                    backend=backend, use_speculative=use_spec, seed=seed,
                )
                att = state.engine.sign_receipt(receipt)
                state.last_tok_s = tok_s
            self._write_sse({
                "id": f"bf158-{receipt['merkle_root'][:12]}",
                "object": "chat.completion.chunk" if is_chat else "text_completion",
                "backend": bname, "tokens": emitted, "tokens_per_sec": round(tok_s, 2),
                "finish_reason": "stop", "merkle_receipt": receipt, "attestation": att,
            })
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
                    seed, greedy = int(req.get("seed", 42)), bool(req.get("greedy", True))
                    use_spec, stream = bool(req.get("speculative", False)), bool(req.get("stream", False))
                    prompt_raw = req.get("prompt", [1, 2, 3]) if not is_chat else (
                        " ".join(str(m.get("content", "")) for m in req.get("messages", [])) or "hello"
                    )
                    if stream:
                        p_str = " ".join(str(t) for t in prompt_raw) if isinstance(prompt_raw, list) else str(prompt_raw)
                        self._handle_sse(p_str, max_tokens, backend, bname, use_spec, seed, is_chat)
                        return
                    with state.lock:
                        vocab, tok_s = state.engine.config.vocab_size, 0.0
                        if isinstance(prompt_raw, list):
                            prompt = [int(t) % vocab for t in prompt_raw]
                            tokens, receipt = state.engine.generate(prompt=prompt, max_new_tokens=max_tokens, backend=backend, seed=seed, greedy=greedy)
                        else:
                            tokens, tok_s, receipt = state.engine.generate_text(prompt_text=str(prompt_raw), max_new_tokens=max_tokens, backend=backend, use_speculative=use_spec, seed=seed)
                        att = state.engine.sign_receipt(receipt)
                        state.last_tok_s = tok_s
                    token_str = " ".join(str(t) for t in tokens)
                    base = {"id": f"bf158-{receipt['merkle_root'][:12]}", "backend": bname,
                            "tokens_per_sec": round(tok_s, 2), "merkle_receipt": receipt, "attestation": att}
                    if not is_chat:
                        self._send_json(200, {**base, "object": "text_completion", "choices": [{"index": 0, "text": token_str, "tokens": tokens}]})
                    else:
                        self._send_json(200, {**base, "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": token_str}, "tokens": tokens}]})
                    return

                if self.path == "/v1/verify":
                    att = req.get("attestation")
                    if att is not None:
                        with state.lock:
                            pk = str(req.get("pubkey_hex") or state.engine.attestation_pubkey_hex())
                            ok = state.engine.verify_attestation(att, pk)
                            if ok:
                                state.verified_attestations += 1
                        self._send_json(200 if ok else 400, {"verified": ok, "valid": ok, "algorithm": "ed25519"})
                        return
                    receipt = req.get("merkle_receipt") or req.get("receipt")
                    if receipt is None:
                        self._send_json(400, {"verified": False, "valid": False, "error": "missing_receipt"})
                        return
                    with state.lock:
                        ok = state.engine.verify_receipt(receipt)
                        if ok:
                            state.verified_attestations += 1
                    self._send_json(200 if ok else 400, {"verified": ok, "valid": ok})
                    return

                if self.path == "/v1/ttt/adapt":
                    with state.lock:
                        dim, vocab = state.engine.config.dim, state.engine.config.vocab_size
                        x = [int(v) for v in req.get("x", [5] * dim)]
                        y = [int(v) for v in req.get("target_y", [20] * vocab)]
                        metrics = state.engine.ttt_adapt(x, y)
                        state.ttt_max_drift = metrics["max_abs_drift"]
                        mhash = state.engine.model_hash()
                    self._send_json(200, {"metrics": metrics, "model_hash": mhash})
                    return

                if self.path == "/v1/ttt/rollback":
                    with state.lock:
                        state.engine.ttt_rollback()
                        state.ttt_max_drift = 0
                        mhash = state.engine.model_hash()
                    self._send_json(200, {"rolled_back": True, "model_hash": mhash})
                    return

                self._send_json(404, {"error": "not_found"})
            except (BitFlowError, ValueError, TypeError) as exc:
                self._send_json(400, {"error": str(exc)})

    return BitFlowHandler


def create_server(engine: BitFlowEngine, host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), _make_handler(ServerState(engine)))
