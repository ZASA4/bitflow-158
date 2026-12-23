"""High-level Python bindings for libbitflow (stdlib only)."""

from __future__ import annotations

import ctypes
import json
from typing import Any

from .abi_loader import (
    BACKEND_AUTO,
    BACKEND_I2S_SDOT,
    BACKEND_METAL,
    BACKEND_METAL_GRAPH,
    BACKEND_MT,
    BACKEND_NEON,
    BACKEND_SCALAR,
    TOKEN_CB_TYPE,
    BitFlowError,
    ModelConfig,
    load_cdll,
)

__all__ = [
    "BACKEND_AUTO",
    "BACKEND_I2S_SDOT",
    "BACKEND_METAL",
    "BACKEND_METAL_GRAPH",
    "BACKEND_MT",
    "BACKEND_NEON",
    "BACKEND_SCALAR",
    "BitFlowEngine",
    "BitFlowError",
    "ModelConfig",
]


class BitFlowEngine:
    """High-level wrapper over a single BitFlow-158 model handle."""

    def __init__(
        self,
        config: ModelConfig | None = None,
        seed: int = 0x158B17F1,
        model_path: str | None = None,
        lib_path: str | None = None,
    ) -> None:
        self._lib = load_cdll(lib_path)
        self._handle = ctypes.c_void_p()
        if model_path is not None:
            rc = self._lib.bf158_load_model(
                model_path.encode("utf-8"), ctypes.byref(self._handle)
            )
            if rc != 0:
                raise BitFlowError(rc, "load_model")
            self.config = config or ModelConfig()
        else:
            cfg = config or ModelConfig()
            c_cfg = cfg.to_struct()
            rc = self._lib.bf158_create_synth_model(
                ctypes.byref(c_cfg), seed, ctypes.byref(self._handle)
            )
            if rc != 0:
                raise BitFlowError(rc, "create_synth_model")
            self.config = cfg

    def close(self) -> None:
        if self._handle:
            self._lib.bf158_destroy_model(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> BitFlowEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self.close()

    def save_model(self, path: str) -> None:
        rc = self._lib.bf158_save_model(self._handle, path.encode("utf-8"))
        if rc != 0:
            raise BitFlowError(rc, "save_model")

    def hw_caps(self) -> dict[str, Any]:
        buf = ctypes.create_string_buffer(1024)
        rc = self._lib.bf158_hw_caps_json(self._handle, buf, len(buf))
        if rc != 0:
            raise BitFlowError(rc, "hw_caps_json")
        return json.loads(buf.value.decode("utf-8"))

    def model_hash(self) -> str:
        buf = ctypes.create_string_buffer(128)
        rc = self._lib.bf158_model_hash_hex(self._handle, buf, len(buf))
        if rc != 0:
            raise BitFlowError(rc, "model_hash_hex")
        return buf.value.decode("utf-8")

    def generate(
        self,
        prompt: list[int],
        max_new_tokens: int = 8,
        backend: int = BACKEND_NEON,
        seed: int = 0,
        greedy: bool = True,
    ) -> tuple[list[int], dict[str, Any]]:
        if not prompt:
            raise ValueError("prompt must be non-empty")
        p_arr = (ctypes.c_uint32 * len(prompt))(*prompt)
        out_cap = max(1, max_new_tokens)
        out_arr = (ctypes.c_uint32 * out_cap)()
        out_len = ctypes.c_size_t(0)
        receipt_buf = ctypes.create_string_buffer(16384)
        rc = self._lib.bf158_generate(
            self._handle, p_arr, len(prompt), max_new_tokens, backend, seed,
            1 if greedy else 0, out_arr, out_cap, ctypes.byref(out_len),
            receipt_buf, len(receipt_buf),
        )
        if rc != 0:
            raise BitFlowError(rc, "generate")
        return [int(out_arr[i]) for i in range(out_len.value)], json.loads(
            receipt_buf.value.decode("utf-8")
        )

    def ttt_adapt(self, x: list[int], target_y: list[int]) -> dict[str, int]:
        x_arr = (ctypes.c_int8 * len(x))(*x)
        y_arr = (ctypes.c_int64 * len(target_y))(*target_y)
        pre, post, drift = ctypes.c_int64(0), ctypes.c_int64(0), ctypes.c_int32(0)
        rc = self._lib.bf158_ttt_adapt(
            self._handle, x_arr, len(x), y_arr, len(target_y),
            ctypes.byref(pre), ctypes.byref(post), ctypes.byref(drift),
        )
        if rc != 0:
            raise BitFlowError(rc, "ttt_adapt")
        return {
            "pre_loss": int(pre.value),
            "post_loss": int(post.value),
            "max_abs_drift": int(drift.value),
        }

    def ttt_rollback(self) -> None:
        rc = self._lib.bf158_ttt_rollback(self._handle)
        if rc != 0:
            raise BitFlowError(rc, "ttt_rollback")

    def verify_receipt(self, receipt: dict[str, Any] | str) -> bool:
        raw = receipt if isinstance(receipt, str) else json.dumps(receipt)
        return self._lib.bf158_verify_receipt(raw.encode("utf-8")) == 0

    def encode_text(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        cap = max(16, len(raw) + 8)
        buf = (ctypes.c_uint32 * cap)()
        out_len = ctypes.c_size_t(0)
        rc = self._lib.bf158_encode_text(raw, buf, cap, ctypes.byref(out_len))
        if rc != 0:
            raise BitFlowError(rc, "encode_text")
        return [int(buf[i]) for i in range(out_len.value)]

    def decode_tokens(self, tokens: list[int]) -> str:
        arr = (ctypes.c_uint32 * max(1, len(tokens)))(*tokens) if tokens else (ctypes.c_uint32 * 1)()
        cap = max(64, len(tokens) * 8 + 16)
        buf = ctypes.create_string_buffer(cap)
        out_len = ctypes.c_size_t(0)
        rc = self._lib.bf158_decode_tokens(arr, len(tokens), buf, cap, ctypes.byref(out_len))
        if rc != 0:
            raise BitFlowError(rc, "decode_tokens")
        return buf.raw[: out_len.value].decode("utf-8", errors="replace")

    def generate_text(
        self,
        prompt_text: str,
        max_new_tokens: int = 8,
        backend: int = BACKEND_NEON,
        use_speculative: bool = False,
        seed: int = 0,
    ) -> tuple[list[int], float, dict[str, Any]]:
        out_cap = max(1, max_new_tokens)
        out_arr = (ctypes.c_uint32 * out_cap)()
        out_len = ctypes.c_size_t(0)
        tok_s = ctypes.c_double(0.0)
        receipt_buf = ctypes.create_string_buffer(16384)
        rc = self._lib.bf158_generate_text(
            self._handle, prompt_text.encode("utf-8"), max_new_tokens, backend,
            1 if use_speculative else 0, seed, out_arr, out_cap,
            ctypes.byref(out_len), ctypes.byref(tok_s), receipt_buf, len(receipt_buf),
        )
        if rc != 0:
            raise BitFlowError(rc, "generate_text")
        return (
            [int(out_arr[i]) for i in range(out_len.value)],
            float(tok_s.value),
            json.loads(receipt_buf.value.decode("utf-8")),
        )

    @staticmethod
    def convert_safetensors(
        in_path: str, out_path: str, lib_path: str | None = None
    ) -> dict[str, int]:
        lib = load_cdll(lib_path)
        n_tensors = ctypes.c_uint64(0)
        n_bytes = ctypes.c_uint64(0)
        rc = lib.bf158_convert_safetensors(
            in_path.encode("utf-8"),
            out_path.encode("utf-8"),
            ctypes.byref(n_tensors),
            ctypes.byref(n_bytes),
        )
        if rc != 0:
            raise BitFlowError(rc, "convert_safetensors")
        return {
            "tensors_converted": int(n_tensors.value),
            "bytes_written": int(n_bytes.value),
        }

    def generate_stream(
        self,
        prompt_text: str,
        on_token: Any,
        max_new_tokens: int = 8,
        backend: int = BACKEND_NEON,
        use_speculative: bool = False,
        seed: int = 0,
    ) -> tuple[float, dict[str, Any]]:
        def _trampoline(tok_id: int, piece: bytes | None, length: int, _: Any) -> int:
            txt = (piece[:length] if piece else b"").decode("utf-8", errors="replace")
            res = on_token(int(tok_id), txt)
            return 0 if res is None or bool(res) else 1

        cb = TOKEN_CB_TYPE(_trampoline)
        tok_s = ctypes.c_double(0.0)
        receipt_buf = ctypes.create_string_buffer(16384)
        rc = self._lib.bf158_generate_stream(
            self._handle, prompt_text.encode("utf-8"), max_new_tokens, backend,
            1 if use_speculative else 0, seed, cb, None,
            ctypes.byref(tok_s), receipt_buf, len(receipt_buf),
        )
        if rc != 0:
            raise BitFlowError(rc, "generate_stream")
        return float(tok_s.value), json.loads(receipt_buf.value.decode("utf-8"))

    @staticmethod
    def convert_gguf(in_path: str, out_path: str, lib_path: str | None = None) -> dict[str, int]:
        lib = load_cdll(lib_path)
        n_t, n_b = ctypes.c_uint64(0), ctypes.c_uint64(0)
        rc = lib.bf158_convert_gguf(in_path.encode("utf-8"), out_path.encode("utf-8"), ctypes.byref(n_t), ctypes.byref(n_b))
        if rc != 0:
            raise BitFlowError(rc, "convert_gguf")
        return {"tensors_converted": int(n_t.value), "bytes_written": int(n_b.value)}

    def attestation_pubkey_hex(self) -> str:
        buf = ctypes.create_string_buffer(128)
        rc = self._lib.bf158_attestation_pubkey_hex(self._handle, buf, len(buf))
        if rc != 0:
            raise BitFlowError(rc, "attestation_pubkey_hex")
        return buf.value.decode("utf-8")

    def sign_receipt(self, receipt: dict[str, Any] | str) -> dict[str, Any]:
        raw = receipt if isinstance(receipt, str) else json.dumps(receipt)
        buf = ctypes.create_string_buffer(32768)
        rc = self._lib.bf158_sign_receipt(self._handle, raw.encode("utf-8"), buf, len(buf))
        if rc != 0:
            raise BitFlowError(rc, "sign_receipt")
        return json.loads(buf.value.decode("utf-8"))

    def verify_attestation(self, cert: dict[str, Any] | str, pubkey_hex: str) -> bool:
        raw = cert if isinstance(cert, str) else json.dumps(cert)
        return self._lib.bf158_verify_attestation(raw.encode("utf-8"), pubkey_hex.encode("utf-8")) == 0

    def batch_generate(self, prompts: list[str], max_new_tokens: int = 8, backend: int = BACKEND_MT, seed: int = 42) -> dict[str, Any]:
        arr = (ctypes.c_char_p * len(prompts))(*[p.encode("utf-8") for p in prompts])
        buf = ctypes.create_string_buffer(max(65536, len(prompts) * 16384))
        rc = self._lib.bf158_batch_generate(self._handle, arr, len(prompts), max_new_tokens, backend, seed, buf, len(buf))
        if rc != 0:
            raise BitFlowError(rc, "batch_generate")
        return json.loads(buf.value.decode("utf-8"))
