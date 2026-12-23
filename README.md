# BitFlow-158

[![CI](https://github.com/ZASA4/bitflow-158/actions/workflows/ci.yml/badge.svg)](https://github.com/ZASA4/bitflow-158/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/ZASA4/bitflow-158)](https://github.com/ZASA4/bitflow-158/releases/tag/v1.0.0)

Zero-dependency, mathematically closed, multiplier-free 1.58-bit ternary (`{-1, 0, +1}`) neural inference, bounded-drift Test-Time Training (TTT), and cryptographically verifiable execution engine in C++20, ARM64 NEON, Apple Metal, and Python 3.12+ standard library.

## Architecture

- **Shannon-optimal `trit5` codec**: Packs 5 trits into 1 byte (`3^5 = 243 <= 256`, `1.60` bits/weight = `99.06%` of $\log_2 3$) with exhaustive bijectivity and strict rejection of illegal states `243..255`.
- **0-bit cross-backend determinism**: Exact `int64_t` superaccumulation guarantees `memcmp == 0` across Scalar, Multi-Thread work-stealing pool (`1/2/4/8+` threads), ARM64 NEON (`vqtbl1q_s8` LUT), and Apple Metal (`MSL` unified-memory compute shaders), with zero floating-point multiplications in ternary GEMV/GEMM hot loops.
- **Deterministic fixed-point operators**: Pure-integer Q16.16 RMSNorm (`isqrt64`), Bhaskara RoPE tables, and piecewise-linear SiLU/SwiGLU eliminating cross-OS `libm` drift.
- **Zero-copy `.bf158` format & paged KV-cache**: 64-byte aligned `mmap` binary format protected by Castagnoli CRC32C (header, descriptor table, and payload) plus refcounted GQA KV pages with `O(1)` copy-on-write prefix forking.
- **Bounded-drift TTT-Ternary**: Online multiplier-free adaptation using `int16_t` latent shadow accumulators, hysteresis deadzone, L-infinity Lyapunov drift clamping, and exact `O(1)` rollback.
- **Cryptographic inference receipts**: Zero-dependency FIPS 180-4 SHA-256 Merkle commitments over `(model_hash, input_tokens_hash, per_layer_hashes, output_logits_hash)` with `100%` single-bit tamper detection.
- **Lossless speculative self-verification**: Early-exit ternary draft verified against full target logits with paged KV rollback, preserving exact token-for-token greedy parity.

## Measured Hardware Benchmarks (`benchmarks/latest.json`)

Measured on `Apple M3 Pro` (`arm64`, 12 CPU threads, Release `-O3`):

| Metric | Value |
| --- | --- |
| Encoding Density / Shannon Efficiency | `1.6000` bpw / `99.0600%` |
| Scalar GEMV Throughput | `0.8354` GB/s |
| ARM64 NEON LUT GEMV Throughput | `0.9900` GB/s |
| Multi-Thread GEMV Throughput (12 threads) | `2.4486` GB/s |
| Apple Metal GEMV Throughput (`Apple M3 Pro`) | `0.5762` GB/s |
| Cross-Backend Hamming Distance | `0` (`bit_exact_verified: true`) |
| `.bf158` Cold `mmap` Load Latency | `306.2920` us |
| KV-Cache Prefix Fork Bytes Copied | `0` bytes |
| TTT Adaptation Step Latency (1,000 steps bounded) | `0.6311` us (`rollback_exact: true`) |
| Merkle Receipt Verify Latency | `2.3698` us |
| Single-Bit Tamper Detection Rate | `1.0000` (`100%`) |
| Speculative Decode Exact Match / Speedup | `true` / `0.5753x` (tiny synthetic model) |

## Verification (8 Gates)

Run the full contract (micro-cell line limit, zero-slop scan, strict `-Wall -Wextra -Werror` builds across Release/ASan+UBSan/TSan/shared-lib/bench, hostile `.bf158` fuzzer, concurrency race check, 0-bit parity, Python/HTTP E2E, and hardware benchmark invariant validation):

```bash
./scripts/verify.sh
```

## CLI & Verifiable Local HTTP Server

```bash
# Hardware capabilities
python3 -m runtime.bitflow.cli caps

# Deterministic generation with cryptographic Merkle receipt
python3 -m runtime.bitflow.cli generate --prompt 1,2,3 --max-tokens 8 --backend neon

# Bounded TTT adaptation + exact rollback proof
python3 -m runtime.bitflow.cli ttt --steps 4

# Start OpenAI-compatible verifiable local server
python3 -m runtime.bitflow.cli serve --host 127.0.0.1 --port 8080
```

Endpoints: `GET /health`, `POST /v1/completions`, `POST /v1/chat/completions`, `POST /v1/verify`, `POST /v1/ttt/adapt`, `POST /v1/ttt/rollback`.
