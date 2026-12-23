"""Typed ctypes loader & C ABI signatures for libbitflow."""

from __future__ import annotations

import ctypes
import pathlib
import sys
from dataclasses import dataclass

BACKEND_SCALAR = 0
BACKEND_NEON = 1
BACKEND_MT = 2
BACKEND_METAL = 3
BACKEND_I2S_SDOT = 4
BACKEND_METAL_GRAPH = 5
BACKEND_AUTO = 6


class BitFlowError(RuntimeError):
    """Raised when a libbitflow C ABI call returns a non-zero status."""

    def __init__(self, code: int, action: str) -> None:
        super().__init__(f"libbitflow {action} failed with status code {code}")
        self.code = code


class ModelCfgStruct(ctypes.Structure):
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

    def to_struct(self) -> ModelCfgStruct:
        return ModelCfgStruct(
            self.vocab_size,
            self.dim,
            self.hidden_dim,
            self.n_layers,
            self.n_heads,
            self.n_kv_heads,
            self.max_seq_len,
        )


def discover_library(explicit_path: str | None = None) -> pathlib.Path:
    if explicit_path:
        p = pathlib.Path(explicit_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"libbitflow not found at {explicit_path}")
    ext = "dylib" if sys.platform == "darwin" else "so"
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    for c in (repo_root / "build" / f"libbitflow.{ext}", pathlib.Path.cwd() / "build" / f"libbitflow.{ext}"):
        if c.is_file():
            return c
    raise FileNotFoundError(f"Could not find libbitflow.{ext}; run 'make shlib' first.")


def load_cdll(lib_path: str | None = None) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(discover_library(lib_path)))
    vp, i32, u32, u64, sz, cp = (
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_char_p,
    )
    lib.bf158_create_synth_model.argtypes = [ctypes.POINTER(ModelCfgStruct), u64, ctypes.POINTER(vp)]
    lib.bf158_create_synth_model.restype = i32
    lib.bf158_load_model.argtypes = [cp, ctypes.POINTER(vp)]
    lib.bf158_load_model.restype = i32
    lib.bf158_destroy_model.argtypes = [vp]
    lib.bf158_destroy_model.restype = None
    lib.bf158_save_model.argtypes = [vp, cp]
    lib.bf158_save_model.restype = i32
    lib.bf158_generate.argtypes = [
        vp, ctypes.POINTER(u32), sz, sz, u32, u64, i32,
        ctypes.POINTER(u32), sz, ctypes.POINTER(sz), cp, sz,
    ]
    lib.bf158_generate.restype = i32
    lib.bf158_ttt_adapt.argtypes = [
        vp, ctypes.POINTER(ctypes.c_int8), sz, ctypes.POINTER(ctypes.c_int64), sz,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(i32),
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
    lib.bf158_encode_text.argtypes = [cp, ctypes.POINTER(u32), sz, ctypes.POINTER(sz)]
    lib.bf158_encode_text.restype = i32
    lib.bf158_decode_tokens.argtypes = [ctypes.POINTER(u32), sz, cp, sz, ctypes.POINTER(sz)]
    lib.bf158_decode_tokens.restype = i32
    lib.bf158_generate_text.argtypes = [
        vp, cp, sz, u32, i32, u64,
        ctypes.POINTER(u32), sz, ctypes.POINTER(sz),
        ctypes.POINTER(ctypes.c_double), cp, sz,
    ]
    lib.bf158_generate_text.restype = i32
    lib.bf158_convert_safetensors.argtypes = [
        cp, cp, ctypes.POINTER(u64), ctypes.POINTER(u64),
    ]
    lib.bf158_convert_safetensors.restype = i32
    cb_type = ctypes.CFUNCTYPE(i32, u32, cp, sz, vp)
    lib.bf158_generate_stream.argtypes = [
        vp, cp, sz, u32, i32, u64, cb_type, vp,
        ctypes.POINTER(ctypes.c_double), cp, sz,
    ]
    lib.bf158_generate_stream.restype = i32
    lib.bf158_convert_gguf.argtypes = [
        cp, cp, ctypes.POINTER(u64), ctypes.POINTER(u64),
    ]
    lib.bf158_convert_gguf.restype = i32
    lib.bf158_attestation_pubkey_hex.argtypes = [vp, cp, sz]
    lib.bf158_attestation_pubkey_hex.restype = i32
    lib.bf158_sign_receipt.argtypes = [vp, cp, cp, sz]
    lib.bf158_sign_receipt.restype = i32
    lib.bf158_verify_attestation.argtypes = [cp, cp]
    lib.bf158_verify_attestation.restype = i32
    lib.bf158_batch_generate.argtypes = [
        vp, ctypes.POINTER(cp), sz, sz, u32, u64, cp, sz,
    ]
    lib.bf158_batch_generate.restype = i32
    return lib


TOKEN_CB_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int32, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p
)
