"""Typed ctypes bindings for libbitflow (Python 3.12+ stdlib only)."""

from __future__ import annotations

import ctypes
import json
import pathlib
import sys
from dataclasses import dataclass
from typing import Any

BACKEND_SCALAR = 0
BACKEND_NEON = 1
BACKEND_MT = 2
BACKEND_METAL = 3


class BitFlowError(RuntimeError):
    """Raised when a libbitflow C ABI call returns a non-zero status."""

    def __init__(self, code: int, action: str) -> None:
        super().__init__(f"libbitflow {action} failed with status code {code}")
        self.code = code


class _ModelCfgStruct(ctypes.Structure):
    _fields_ = [
        ("vocab_size", ctypes.c_uint32),
        ("dim", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("n_layers", ctypes.c_uint32),
        ("n_heads", ctypes.c_uint32),
        ("n_kv_heads", ctypes.c_uint32),
        ("max_seq_len", ctypes.c_uint32),
    ]


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 64
    dim: int = 32
    hidden_dim: int = 64
    n_layers: int = 2
    n_heads: int = 4
    n_kv_heads: int = 2
    max_seq_len: int = 128

    def to_struct(self) -> _ModelCfgStruct:
        return _ModelCfgStruct(
            self.vocab_size,
            self.dim,
            self.hidden_dim,
            self.n_layers,
            self.n_heads,
            self.n_kv_heads,
            self.max_seq_len,
        )


def _discover_library(explicit_path: str | None = None) -> pathlib.Path:
    if explicit_path:
        p = pathlib.Path(explicit_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"libbitflow not found at {explicit_path}")
    ext = "dylib" if sys.platform == "darwin" else "so"
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "build" / f"libbitflow.{ext}",
        pathlib.Path.cwd() / "build" / f"libbitflow.{ext}",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        f"Could not find libbitflow.{ext}; run 'make shlib' first."
    )


def _load_cdll(lib_path: str | None = None) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_discover_library(lib_path)))
    vp = ctypes.c_void_p
    i32 = ctypes.c_int32
    u32 = ctypes.c_uint32
    u64 = ctypes.c_uint64
    sz = ctypes.c_size_t
    cp = ctypes.c_char_p

    lib.bf158_create_synth_model.argtypes = [
        ctypes.POINTER(_ModelCfgStruct),
        u64,
        ctypes.POINTER(vp),
    ]
    lib.bf158_create_synth_model.restype = i32
    lib.bf158_load_model.argtypes = [cp, ctypes.POINTER(vp)]
    lib.bf158_load_model.restype = i32
    lib.bf158_destroy_model.argtypes = [vp]
    lib.bf158_destroy_model.restype = None
    lib.bf158_save_model.argtypes = [vp, cp]
    lib.bf158_save_model.restype = i32
    lib.bf158_generate.argtypes = [
        vp,
        ctypes.POINTER(u32),
        sz,
        sz,
        u32,
        u64,
        i32,
        ctypes.POINTER(u32),
        sz,
        ctypes.POINTER(sz),
        cp,
        sz,
    ]
    lib.bf158_generate.restype = i32
    lib.bf158_ttt_adapt.argtypes = [
        vp,
        ctypes.POINTER(ctypes.c_int8),
        sz,
        ctypes.POINTER(ctypes.c_int64),
        sz,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(i32),
    ]
    lib.bf158_ttt_adapt.restype = i32
    lib.bf158_ttt_rollback.argtypes = [vp]
    lib.bf158_ttt_rollback.restype = i32
    lib.bf158_verify_receipt.argtypes = [cp]
    lib.bf158_verify_receipt.restype = i32
    lib.bf158_hw_caps_json.argtypes = [vp, cp, sz]
    lib.bf158_hw_caps_json.restype = i32
    lib.bf158_model_hash_hex.argtypes = [vp, cp, sz]
    lib.bf158_model_hash_hex.restype = i32
    return lib


class BitFlowEngine:
    """High-level wrapper over a single BitFlow-158 model handle."""

    def __init__(
        self,
        config: ModelConfig | None = None,
        seed: int = 0x158B17F1,
        model_path: str | None = None,
        lib_path: str | None = None,
    ) -> None:
        self._lib = _load_cdll(lib_path)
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
            self._handle,
            p_arr,
            len(prompt),
            max_new_tokens,
            backend,
            seed,
            1 if greedy else 0,
            out_arr,
            out_cap,
            ctypes.byref(out_len),
            receipt_buf,
            len(receipt_buf),
        )
        if rc != 0:
            raise BitFlowError(rc, "generate")
        tokens = [int(out_arr[i]) for i in range(out_len.value)]
        receipt = json.loads(receipt_buf.value.decode("utf-8"))
        return tokens, receipt

    def ttt_adapt(self, x: list[int], target_y: list[int]) -> dict[str, int]:
        x_arr = (ctypes.c_int8 * len(x))(*x)
        y_arr = (ctypes.c_int64 * len(target_y))(*target_y)
        pre = ctypes.c_int64(0)
        post = ctypes.c_int64(0)
        drift = ctypes.c_int32(0)
        rc = self._lib.bf158_ttt_adapt(
            self._handle,
            x_arr,
            len(x),
            y_arr,
            len(target_y),
            ctypes.byref(pre),
            ctypes.byref(post),
            ctypes.byref(drift),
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
        rc = self._lib.bf158_verify_receipt(raw.encode("utf-8"))
        return rc == 0
