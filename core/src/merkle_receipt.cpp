#include "bitflow/merkle_receipt.hpp"

#include <sstream>

namespace bitflow {

namespace {

Sha256Digest hash_pair(const Sha256Digest& left,
                       const Sha256Digest& right) noexcept {
  Sha256 h;
  h.update(left.data(), left.size());
  h.update(right.data(), right.size());
  return h.finalize();
}

std::string extract_json_string(const std::string& json,
                                const std::string& key) {
  const std::string needle = "\"" + key + "\"";
  std::size_t p = json.find(needle);
  if (p == std::string::npos) return "";
  p = json.find(':', p + needle.size());
  if (p == std::string::npos) return "";
  const std::size_t q1 = json.find('"', p + 1);
  if (q1 == std::string::npos) return "";
  const std::size_t q2 = json.find('"', q1 + 1);
  if (q2 == std::string::npos) return "";
  return json.substr(q1 + 1, q2 - q1 - 1);
}

bool extract_json_array_strings(const std::string& json, const std::string& key,
                                std::vector<std::string>& out) {
  out.clear();
  const std::string needle = "\"" + key + "\"";
  std::size_t p = json.find(needle);
  if (p == std::string::npos) return false;
  const std::size_t a1 = json.find('[', p + needle.size());
  if (a1 == std::string::npos) return false;
  const std::size_t a2 = json.find(']', a1 + 1);
  if (a2 == std::string::npos) return false;
  std::size_t cur = a1 + 1;
  while (cur < a2) {
    const std::size_t q1 = json.find('"', cur);
    if (q1 == std::string::npos || q1 >= a2) break;
    const std::size_t q2 = json.find('"', q1 + 1);
    if (q2 == std::string::npos || q2 > a2) return false;
    out.push_back(json.substr(q1 + 1, q2 - q1 - 1));
    cur = q2 + 1;
  }
  return true;
}

}  // namespace

Sha256Digest compute_model_hash(const TernaryTransformer& model) {
  Sha256 h;
  const auto& c = model.config();
  h.update(reinterpret_cast<const uint8_t*>(&c), sizeof(c));
  const auto& emb = model.token_emb();
  h.update(reinterpret_cast<const uint8_t*>(emb.data()),
           emb.size() * sizeof(int32_t));
  const auto& rf = model.rms_final();
  h.update(reinterpret_cast<const uint8_t*>(rf.data()),
           rf.size() * sizeof(int32_t));
  const auto& lm = model.lm_head();
  h.update(lm.data(), lm.size());
  for (const auto& lw : model.layers()) {
    h.update(reinterpret_cast<const uint8_t*>(lw.rms_attn.data()),
             lw.rms_attn.size() * sizeof(int32_t));
    h.update(reinterpret_cast<const uint8_t*>(lw.rms_ffn.data()),
             lw.rms_ffn.size() * sizeof(int32_t));
    h.update(lw.wq.data(), lw.wq.size());
    h.update(lw.wk.data(), lw.wk.size());
    h.update(lw.wv.data(), lw.wv.size());
    h.update(lw.wo.data(), lw.wo.size());
    h.update(lw.w_gate.data(), lw.w_gate.size());
    h.update(lw.w_up.data(), lw.w_up.size());
    h.update(lw.w_down.data(), lw.w_down.size());
  }
  return h.finalize();
}

Sha256Digest merkle_root_span(Sha256Digest* buf, std::size_t n) noexcept {
  if (n == 0) return Sha256::hash(nullptr, 0);
  while (n > 1) {
    const std::size_t next_n = (n + 1) / 2;
    for (std::size_t i = 0; i < n; i += 2) {
      const auto& left = buf[i];
      const auto& right = (i + 1 < n) ? buf[i + 1] : buf[i];
      buf[i / 2] = hash_pair(left, right);
    }
    n = next_n;
  }
  return buf[0];
}

Sha256Digest compute_merkle_root(const std::vector<Sha256Digest>& leaves) {
  if (leaves.empty()) return Sha256::hash(nullptr, 0);
  if (leaves.size() <= 64u) {
    Sha256Digest buf[64];
    for (std::size_t i = 0; i < leaves.size(); ++i) buf[i] = leaves[i];
    return merkle_root_span(buf, leaves.size());
  }
  std::vector<Sha256Digest> buf = leaves;
  return merkle_root_span(buf.data(), buf.size());
}

MerkleReceipt build_receipt(const TernaryTransformer& model,
                            const std::vector<uint32_t>& input_tokens,
                            const ForwardTrace& trace,
                            const std::vector<int32_t>& output_logits) {
  MerkleReceipt r;
  r.model_hash = compute_model_hash(model);
  r.input_tokens_hash =
      Sha256::hash(reinterpret_cast<const uint8_t*>(input_tokens.data()),
                   input_tokens.size() * sizeof(uint32_t));
  r.layer_hashes.reserve(trace.layer_outputs.size());
  for (const auto& lo : trace.layer_outputs) {
    r.layer_hashes.push_back(
        Sha256::hash(reinterpret_cast<const uint8_t*>(lo.data()),
                     lo.size() * sizeof(int32_t)));
  }
  r.output_logits_hash =
      Sha256::hash(reinterpret_cast<const uint8_t*>(output_logits.data()),
                   output_logits.size() * sizeof(int32_t));

  std::vector<Sha256Digest> leaves;
  leaves.reserve(3 + r.layer_hashes.size());
  leaves.push_back(r.model_hash);
  leaves.push_back(r.input_tokens_hash);
  for (const auto& lh : r.layer_hashes) {
    leaves.push_back(lh);
  }
  leaves.push_back(r.output_logits_hash);
  r.merkle_root = compute_merkle_root(leaves);
  return r;
}

StatusCode verify_receipt(const MerkleReceipt& receipt) noexcept {
  const std::size_t total = 3 + receipt.layer_hashes.size();
  if (total <= 64u) {
    Sha256Digest leaves[64];
    std::size_t k = 0;
    leaves[k++] = receipt.model_hash;
    leaves[k++] = receipt.input_tokens_hash;
    for (const auto& lh : receipt.layer_hashes) leaves[k++] = lh;
    leaves[k++] = receipt.output_logits_hash;
    const Sha256Digest expected = merkle_root_span(leaves, k);
    return (expected == receipt.merkle_root) ? StatusCode::kOk
                                             : StatusCode::kTamperDetected;
  }
  std::vector<Sha256Digest> leaves;
  leaves.reserve(total);
  leaves.push_back(receipt.model_hash);
  leaves.push_back(receipt.input_tokens_hash);
  for (const auto& lh : receipt.layer_hashes) leaves.push_back(lh);
  leaves.push_back(receipt.output_logits_hash);
  const Sha256Digest expected = merkle_root_span(leaves.data(), leaves.size());
  return (expected == receipt.merkle_root) ? StatusCode::kOk
                                           : StatusCode::kTamperDetected;
}

std::string MerkleReceipt::to_json() const {
  std::ostringstream oss;
  oss << "{\"model_hash\":\"" << Sha256::to_hex(model_hash)
      << "\",\"input_tokens_hash\":\"" << Sha256::to_hex(input_tokens_hash)
      << "\",\"layer_hashes\":[";
  for (std::size_t i = 0; i < layer_hashes.size(); ++i) {
    if (i > 0) oss << ",";
    oss << "\"" << Sha256::to_hex(layer_hashes[i]) << "\"";
  }
  oss << "],\"output_logits_hash\":\"" << Sha256::to_hex(output_logits_hash)
      << "\",\"merkle_root\":\"" << Sha256::to_hex(merkle_root) << "\"}";
  return oss.str();
}

StatusCode parse_receipt_json(const std::string& json, MerkleReceipt& out) {
  const std::string mh = extract_json_string(json, "model_hash");
  const std::string ih = extract_json_string(json, "input_tokens_hash");
  const std::string oh = extract_json_string(json, "output_logits_hash");
  const std::string mr = extract_json_string(json, "merkle_root");
  std::vector<std::string> lhs;
  if (!Sha256::from_hex(mh, out.model_hash) ||
      !Sha256::from_hex(ih, out.input_tokens_hash) ||
      !Sha256::from_hex(oh, out.output_logits_hash) ||
      !Sha256::from_hex(mr, out.merkle_root) ||
      !extract_json_array_strings(json, "layer_hashes", lhs)) {
    return StatusCode::kInvalidArg;
  }
  out.layer_hashes.clear();
  out.layer_hashes.reserve(lhs.size());
  for (const auto& s : lhs) {
    Sha256Digest d{};
    if (!Sha256::from_hex(s, d)) return StatusCode::kInvalidArg;
    out.layer_hashes.push_back(d);
  }
  return StatusCode::kOk;
}

}  // namespace bitflow
