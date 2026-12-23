# BitFlow-158

[![CI](https://github.com/ZASA4/bitflow-158/actions/workflows/ci.yml/badge.svg)](https://github.com/ZASA4/bitflow-158/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/ZASA4/bitflow-158)](https://github.com/ZASA4/bitflow-158/releases/tag/v1.0.0)

Zero-dependency, mathematically closed, multiplier-free 1.58-bit ternary (`{-1, 0, +1}`) neural inference, bounded-drift Test-Time Training (TTT), and cryptographically verifiable execution engine in C++20, ARM64 NEON, Apple Metal, and Python 3.12+ standard library.

## Architecture (v1.0.0)

- **Shannon-optimal `trit5` + `TILE16` Layout**: Packs 5 trits into 1 byte (`3^5 = 243 <= 256`, `1.60` bpw = `99.06%` of $\log_2 3$) interleaved across 16-row `TILE16` slices with strict rejection of illegal states `243..255`.
- **Division-free Base-3 Hardware Register LUTs**: Exact identity `q = (b * 57) >> 9` (`q == b / 9` for all `b in [0, 242]`) and `r = b - 9 * q` drives ARM64 NEON `vqtbl2q_u8`/`vqtbl1q_u8` lookups over split `27+9` activation LUTs with zero floating-point ops and zero division instructions.
- **Persistent Atomic-Barrier Thread Pool**: Cache-line padded (`alignas(64)`) C++20 atomic epoch barriers with spin-before-wait dispatch `TILE16` NEON kernels across all CPU cores with zero heap allocation per call.
- **Apple Metal Unified-Memory Compute**: Persistent `MTLResourceStorageModeShared` buffer registration, single-command-buffer batching, SRAM-cached Base-3 `char4` unpack tables + chunked activations, and exact `int64_t` accumulation.
- **Single-Pass Batched GEMM & Speculative Self-Verification**: Reads each `TILE16` weight byte once across `gamma + 1` tokens in `forward_batch`, paired with an early-exit layer-0 draft head for lossless exact-match speculative decoding.
- **Fused QKV & SwiGLU + Deterministic Fixed-Point Ops**: Shares one activation LUT across QKV and gate/up projections; pure-integer Q16.16 RMSNorm (`isqrt64`) and Bhaskara RoPE eliminate cross-OS `libm` drift.
- **`.bf158` Zero-Copy `mmap` & Paged KV-Cache**: Native `TILE16` tensor layout with eager or lazy-verified Castagnoli CRC32C streaming plus refcounted copy-on-write GQA KV prefix forking.
- **Sparse Undo-Log TTT-Ternary**: Multiplier-free online adaptation with `int16_t` latent shadow accumulators, Lyapunov L-infinity drift clamping, and sparse byte-level undo rollback (`memcmp == 0`).
- **Cryptographic Merkle Receipts & Zero-Dep UTF-8 BPE**: FIPS 180-4 SHA-256 Merkle commitments over `(model_hash, input_tokens_hash, per_layer_hashes, output_logits_hash)` and a bijective byte-level BPE tokenizer supporting ASCII, Arabic, code, JSON, and raw binary.

## Measured Hardware Benchmarks (`benchmarks/latest.json`)

Measured on `Apple M3 Pro` (`arm64`, 12 CPU threads, Release `-O3`, LLM-scale `4096 x 11008` matrix, 12-layer `dim=512, hidden=1024` transformer):

| Metric | Value | Speedup vs Scalar |
| --- | --- | --- |
| Encoding Density / Shannon Efficiency | `1.6000` bpw / `99.0600%` | — |
| Scalar GEMV Oracle | `0.8898` GB/s | `1.00x` |
| ARM64 NEON `vqtbl2q`/`vqtbl1q` TILE16 (1T) | `10.9584` GB/s | **`12.32x`** |
| Apple Metal Unified-Memory TILE16 | `25.2393` GB/s | **`28.36x`** |
| Multi-Thread Atomic-Barrier TILE16 (12T) | `46.8736` GB/s | **`52.68x`** |
| Batched Ternary GEMM (`B = 8` effective) | `38.9285` GB/s | — |
| Cross-Backend Hamming Distance | `0` (`bit_exact_verified: true`) | — |
| Speculative Decode (12L target / 1L draft, `gamma = 8`) | `449.97` tok/s vs `278.70` tok/s | **`1.61x`** (`exact_match: true`) |
| `.bf158` Lazy-Verified Cold `mmap` Load | `912.54` us | — |
| KV-Cache Prefix Fork Bytes Copied | `0` bytes | — |
| TTT Step Latency (5,000 steps bounded) | `0.2684` us (`rollback_exact: true`) | — |
| Merkle Receipt Verify / 500-Trial Tamper Detection | `5.6217` us / `1.0000` (`100%`) | — |

## Verification (8 Gates)

```bash
./scripts/verify.sh
```

Enforces micro-cell law (`<= 300` lines/file), zero-slop scan, `-std=c++20 -Wall -Wextra -Werror` across Release/ASan+UBSan/TSan/shared-lib/bench, 1,000-case hostile `.bf158` fuzzing, 1,000-case differential cross-backend property fuzzing, TSan concurrency checks, Python/HTTP multilingual E2E tests, and strict hardware roofline regression floors.

## CLI & Verifiable Local HTTP Server

```bash
python3 -m runtime.bitflow.cli caps
python3 -m runtime.bitflow.cli generate --text "Hello مرحبا BitFlow-158" --max-tokens 8 --backend mt --speculative
python3 -m runtime.bitflow.cli ttt --steps 4
python3 -m runtime.bitflow.cli serve --host 127.0.0.1 --port 8080
```

Endpoints: `GET /health`, `POST /v1/completions`, `POST /v1/chat/completions`, `POST /v1/verify`, `POST /v1/ttt/adapt`, `POST /v1/ttt/rollback`.
