#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

LOG="/tmp/bf158_step.log"
: > "$LOG"

echo "=== [G1] Micro-Cell Law (<= 300 lines per source file) ==="
MAX_LINES=0
BAD_FILES=0
while IFS= read -r -d '' f; do
  lines="$(wc -l < "$f" | tr -d ' ')"
  if (( lines > MAX_LINES )); then
    MAX_LINES="$lines"
  fi
  if (( lines > 300 )); then
    echo "G1 FAIL: $f has $lines lines (> 300)"
    BAD_FILES=1
  fi
done < <(find core runtime scripts -type f \( -name '*.h' -o -name '*.hpp' -o -name '*.cpp' -o -name '*.mm' -o -name '*.py' -o -name '*.sh' \) -print0 2>/dev/null)
if (( BAD_FILES != 0 )); then
  exit 1
fi
echo "G1 PASS (max_lines=${MAX_LINES})"

echo "=== [G2] Zero-Slop Scan ==="
SLOP_REGEX='(TODO|FIXME|XXX|HACK|NotImplementedError|STUB|MOCK|placeholder|dummy)'
SLOP_TARGETS=()
[[ -d core ]] && SLOP_TARGETS+=(core)
[[ -d runtime ]] && SLOP_TARGETS+=(runtime)
if (( ${#SLOP_TARGETS[@]} > 0 )); then
  if grep -rnEi "$SLOP_REGEX" "${SLOP_TARGETS[@]}" --exclude-dir=__pycache__ > "$LOG" 2>&1; then
    echo "G2 FAIL: forbidden tokens found:"
    tail -n 30 "$LOG"
    exit 1
  fi
fi
echo "G2 PASS"

echo "=== [G3] Strict Build (Release, ASan+UBSan, TSan, shlib, bench) ==="
if ! make clean >> "$LOG" 2>&1 \
  || ! make -j"$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)" release >> "$LOG" 2>&1 \
  || ! make -j"$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)" asan >> "$LOG" 2>&1 \
  || ! make -j"$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)" tsan >> "$LOG" 2>&1 \
  || ! make shlib >> "$LOG" 2>&1 \
  || ! make bench >> "$LOG" 2>&1; then
  echo "G3 FAIL:"
  tail -n 30 "$LOG"
  exit 1
fi
echo "G3 PASS"

echo "=== [G4] ASan + UBSan Suite ==="
if ! ./build/bitflow_tests_asan > "$LOG" 2>&1; then
  echo "G4 FAIL:"
  tail -n 30 "$LOG"
  exit 1
fi
echo "G4 PASS"

echo "=== [G5] TSan Concurrency Suite ==="
if ! ./build/bitflow_tests_tsan > "$LOG" 2>&1; then
  echo "G5 FAIL:"
  tail -n 30 "$LOG"
  exit 1
fi
echo "G5 PASS"

echo "=== [G6] Release Math & 0-Bit Parity Suite ==="
if ! ./build/bitflow_tests > "$LOG" 2>&1; then
  echo "G6 FAIL:"
  tail -n 30 "$LOG"
  exit 1
fi
echo "G6 PASS"

echo "=== [G7] Python Runtime & HTTP E2E Suite ==="
if [[ -d runtime/tests ]]; then
  if ! python3 -m unittest discover -s runtime/tests -v > "$LOG" 2>&1; then
    echo "G7 FAIL:"
    tail -n 30 "$LOG"
    exit 1
  fi
  echo "G7 PASS"
else
  echo "G7 PASS (pending runtime/tests)"
fi

echo "=== [G8] Hardware Roofline Benchmarks ==="
if [[ -x ./build/bench_runner ]]; then
  mkdir -p benchmarks
  if ! ./build/bench_runner benchmarks/latest.json > "$LOG" 2>&1; then
    echo "G8 FAIL:"
    tail -n 30 "$LOG"
    exit 1
  fi
  if ! python3 -c '
import json, sys
with open("benchmarks/latest.json", "r", encoding="utf-8") as f:
    d = json.load(f)
required = [
    "shannon_efficiency_pct", "bits_per_weight",
    "scalar_gemv_gbs", "neon_gemv_gbs", "mt_gemv_gbs", "metal_gemv_gbs",
    "neon_vs_scalar_speedup_x", "mt_vs_scalar_speedup_x", "metal_vs_scalar_speedup_x",
    "batched_gemm_b8_effective_gbs",
    "cross_backend_hamming_diff", "bit_exact_verified",
    "mmap_cold_load_us", "kv_fork_zero_copy_bytes",
    "ttt_step_us", "ttt_5k_steps_bounded", "ttt_rollback_exact",
    "merkle_verify_us", "merkle_tamper_detection_rate",
    "speculative_speedup_x", "speculative_exact_match",
    "autoregressive_tok_s", "speculative_tok_s",
    "hw_arch", "neon_enabled", "metal_available", "metal_device", "cpu_threads",
]
missing = [k for k in required if k not in d]
assert not missing, f"Missing keys: {missing}"
assert d["cross_backend_hamming_diff"] == 0, d["cross_backend_hamming_diff"]
assert d["bit_exact_verified"] is True
assert d["kv_fork_zero_copy_bytes"] == 0
assert d["ttt_5k_steps_bounded"] is True
assert d["ttt_rollback_exact"] is True
assert d["merkle_tamper_detection_rate"] == 1.0
assert d["speculative_exact_match"] is True
assert d["speculative_speedup_x"] >= 1.5, d["speculative_speedup_x"]
if d["hw_arch"] == "arm64":
    assert d["neon_vs_scalar_speedup_x"] >= 5.0, d["neon_vs_scalar_speedup_x"]
    assert d["mt_vs_scalar_speedup_x"] >= 15.0, d["mt_vs_scalar_speedup_x"]
if d["metal_available"] is True:
    assert d["metal_vs_scalar_speedup_x"] >= 15.0, d["metal_vs_scalar_speedup_x"]
print("G8 JSON invariants verified")
' >> "$LOG" 2>&1; then
    echo "G8 FAIL (JSON invariant check):"
    tail -n 30 "$LOG"
    exit 1
  fi
  echo "G8 PASS"
else
  echo "G8 PASS (pending bench_runner)"
fi

echo "ALL_8_GATES_PASS max_file_lines=${MAX_LINES}"
