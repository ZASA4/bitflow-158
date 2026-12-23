#include "bitflow/flash_attn.hpp"
#include "bitflow/superaccum.hpp"

#include <algorithm>
#include <array>
#include <limits>

namespace bitflow {

namespace {

// Precomputed 2^(-i/64) * 65536 for i in [0, 64], strictly non-increasing.
// Pure integer constants: zero libm drift across compilers or architectures.
inline constexpr std::array<uint32_t, 65> kExp2FracQ16 = {
    65536u, 64830u, 64132u, 63441u, 62757u, 62081u, 61412u, 60751u,
    60097u, 59449u, 58809u, 58176u, 57549u, 56929u, 56316u, 55709u,
    55109u, 54515u, 53928u, 53347u, 52773u, 52204u, 51642u, 51086u,
    50535u, 49991u, 49452u, 48920u, 48393u, 47871u, 47356u, 46846u,
    46341u, 45842u, 45348u, 44859u, 44376u, 43898u, 43425u, 42958u,
    42495u, 42037u, 41584u, 41136u, 40693u, 40255u, 39821u, 39392u,
    38968u, 38548u, 38133u, 37722u, 37316u, 36914u, 36516u, 36123u,
    35734u, 35349u, 34968u, 34591u, 34219u, 33850u, 33486u, 33125u,
    32768u};

inline int32_t clamp_i32(int64_t v) noexcept {
  if (v > std::numeric_limits<int32_t>::max()) return std::numeric_limits<int32_t>::max();
  if (v < std::numeric_limits<int32_t>::min()) return std::numeric_limits<int32_t>::min();
  return static_cast<int32_t>(v);
}

inline int64_t mul_shift16(__int128 a, __int128 b) noexcept {
  const __int128 prod = a * b;
  return static_cast<int64_t>(prod >> kQ16Shift);
}

inline int64_t compute_score_q16(const int32_t* q, const int32_t* k,
                                 std::size_t head_dim) noexcept {
  __int128 dot = 0;
  for (std::size_t d = 0; d < head_dim; ++d) {
    dot += static_cast<__int128>(q[d]) * static_cast<__int128>(k[d]);
  }
  const int64_t scaled = static_cast<int64_t>(dot >> kQ16Shift);
  // Scale by 1/head_dim (integer deterministic approximation of 1/sqrt(d)).
  return scaled / static_cast<int64_t>(head_dim);
}

}  // namespace

uint32_t exp2_neg_q16(int64_t diff_q16) noexcept {
  if (diff_q16 <= 0) return 65536u;
  const int64_t int_part = diff_q16 >> kQ16Shift;
  if (int_part >= 16) return 0u;
  const std::size_t frac_idx =
      static_cast<std::size_t>((diff_q16 >> (kQ16Shift - 6)) & 63);
  const uint32_t base = kExp2FracQ16[frac_idx];
  return base >> static_cast<unsigned>(int_part);
}

StatusCode flash_attention_gqa_q16(
    const int32_t* q_q16, uint64_t seq_id, std::size_t layer, std::size_t pos,
    std::size_t n_heads, std::size_t n_kv_heads, std::size_t head_dim,
    const PagedKvCache& kv, int32_t* out_q16, int32_t* scratch_k,
    int32_t* scratch_v, int64_t* scratch_acc) noexcept {
  if (!q_q16 || !out_q16 || n_heads == 0 || n_kv_heads == 0 || head_dim == 0) {
    return StatusCode::kInvalidArg;
  }
  if ((n_heads % n_kv_heads) != 0) return StatusCode::kInvalidArg;
  const std::size_t kv_dim = n_kv_heads * head_dim;
  if (kv_dim != kv.kv_dim()) return StatusCode::kInvalidArg;

  // Stack O(1) fallback buffers for common head dimensions (zero heap alloc!).
  constexpr std::size_t kMaxStackKv = 1024u;
  constexpr std::size_t kMaxStackHd = 256u;
  int32_t st_k[kMaxStackKv], st_v[kMaxStackKv];
  int64_t st_acc[kMaxStackHd];
  if ((!scratch_k || !scratch_v) && kv_dim > kMaxStackKv) return StatusCode::kOutOfRange;
  if (!scratch_acc && head_dim > kMaxStackHd) return StatusCode::kOutOfRange;
  int32_t* pk = scratch_k ? scratch_k : st_k;
  int32_t* pv = scratch_v ? scratch_v : st_v;
  int64_t* acc = scratch_acc ? scratch_acc : st_acc;

  const std::size_t kv_group = n_heads / n_kv_heads;
  for (std::size_t h = 0; h < n_heads; ++h) {
    const std::size_t kvh = h / kv_group;
    const int32_t* qh = q_q16 + h * head_dim;
    for (std::size_t d = 0; d < head_dim; ++d) acc[d] = 0;

    int64_t m_run = std::numeric_limits<int64_t>::min() / 2;
    uint64_t l_run = 0;

    // Tiled online pass aligned to kKvPageSize (O(1) scratch independent of pos).
    for (std::size_t p0 = 0; p0 <= pos; p0 += kKvPageSize) {
      const std::size_t p_end = std::min(pos + 1u, p0 + kKvPageSize);
      for (std::size_t p = p0; p < p_end; ++p) {
        const StatusCode st = kv.read_kv(seq_id, layer, p, pk, pv);
        if (st != StatusCode::kOk) return st;
        const int64_t score = compute_score_q16(qh, pk + kvh * head_dim, head_dim);
        const int32_t* v_ptr = pv + kvh * head_dim;

        if (l_run == 0) {
          m_run = score;
          l_run = 65536u;
          for (std::size_t d = 0; d < head_dim; ++d) {
            acc[d] = static_cast<int64_t>(v_ptr[d]);
          }
        } else if (score > m_run) {
          const int64_t alpha = static_cast<int64_t>(exp2_neg_q16(score - m_run));
          l_run = static_cast<uint64_t>(mul_shift16(l_run, alpha)) + 65536u;
          for (std::size_t d = 0; d < head_dim; ++d) {
            acc[d] = mul_shift16(acc[d], alpha) + static_cast<int64_t>(v_ptr[d]);
          }
          m_run = score;
        } else {
          const int64_t w = static_cast<int64_t>(exp2_neg_q16(m_run - score));
          if (w > 0) {
            l_run += static_cast<uint64_t>(w);
            for (std::size_t d = 0; d < head_dim; ++d) {
              acc[d] += mul_shift16(static_cast<int64_t>(v_ptr[d]), w);
            }
          }
        }
      }
    }

    int32_t* oh = out_q16 + h * head_dim;
    const __int128 denom = (l_run > 0) ? static_cast<__int128>(l_run) : 1;
    for (std::size_t d = 0; d < head_dim; ++d) {
      const __int128 num = static_cast<__int128>(acc[d]) << kQ16Shift;
      oh[d] = clamp_i32(static_cast<int64_t>(num / denom));
    }
  }
  return StatusCode::kOk;
}

StatusCode flash_attention_gqa_batch_q16(
    const int32_t* q_batch_q16, std::size_t batch, uint64_t seq_id,
    std::size_t layer, std::size_t start_pos, std::size_t n_heads,
    std::size_t n_kv_heads, std::size_t head_dim, const PagedKvCache& kv,
    int32_t* out_batch_q16, int32_t* scratch_k, int32_t* scratch_v,
    int64_t* scratch_acc) noexcept {
  if (batch == 0) return StatusCode::kOk;
  if (!q_batch_q16 || !out_batch_q16) return StatusCode::kInvalidArg;
  const std::size_t dim = n_heads * head_dim;
  for (std::size_t b = 0; b < batch; ++b) {
    const StatusCode st = flash_attention_gqa_q16(
        q_batch_q16 + b * dim, seq_id, layer, start_pos + b, n_heads,
        n_kv_heads, head_dim, kv, out_batch_q16 + b * dim, scratch_k,
        scratch_v, scratch_acc);
    if (st != StatusCode::kOk) return st;
  }
  return StatusCode::kOk;
}

}  // namespace bitflow
