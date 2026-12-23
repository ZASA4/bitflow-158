#include "bitflow/tokenizer.hpp"

#include <array>
#include <cstring>

namespace bitflow {

namespace {

// Compact deterministic UTF-8 subword merge vocabulary (English, code, JSON,
// whitespace, and common Arabic UTF-8 byte bigrams).
constexpr std::array<const char*, 50> kCommonMerges = {
    "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd",
    "ti", "es", "or", "te", "of", "ed", "is", "it", "al", "ar",
    "st", "to", "nt", "ng", "se", "ha", "as", "ou", "io", "le",
    "  ", "\n ", "in", "the", "and", "for", "ing", "tion", "://", "->",
    "{\"", "\"}", "\",", ": ", "==", "!=", "const", "int", "return", "void",
};

}  // namespace

ByteBpeTokenizer::ByteBpeTokenizer() {
  pieces_.reserve(kBaseVocab + 64);
  pieces_.push_back("<pad>");
  pieces_.push_back("<bos>");
  pieces_.push_back("<eos>");
  pieces_.push_back("<sys>");
  pieces_.push_back("<usr>");
  pieces_.push_back("<asst>");
  for (uint32_t b = 0; b < 256u; ++b) {
    pieces_.emplace_back(1, static_cast<char>(b));
  }

  auto find_piece = [&](const std::string& p) -> int64_t {
    for (std::size_t i = kByteOffset; i < pieces_.size(); ++i) {
      if (pieces_[i] == p) return static_cast<int64_t>(i);
    }
    return -1;
  };

  for (const char* raw : kCommonMerges) {
    const std::string s(raw);
    if (s.size() < 2) continue;
    if (find_piece(s) >= 0) continue;
    // Split into longest existing prefix + suffix when building merge rule.
    if (s.size() == 2) {
      const uint32_t a = kByteOffset + static_cast<uint8_t>(s[0]);
      const uint32_t b = kByteOffset + static_cast<uint8_t>(s[1]);
      const uint32_t id = static_cast<uint32_t>(pieces_.size());
      pieces_.push_back(s);
      merges_.push_back({a, b, id});
    } else {
      const int64_t p_first = find_piece(s.substr(0, s.size() - 1));
      const uint32_t a = (p_first >= 0)
                             ? static_cast<uint32_t>(p_first)
                             : (kByteOffset + static_cast<uint8_t>(s[0]));
      const uint32_t b =
          (p_first >= 0)
              ? (kByteOffset + static_cast<uint8_t>(s.back()))
              : static_cast<uint32_t>(find_piece(s.substr(1)));
      if (p_first >= 0 || find_piece(s.substr(1)) >= 0) {
        const uint32_t id = static_cast<uint32_t>(pieces_.size());
        pieces_.push_back(s);
        merges_.push_back({a, b, id});
      }
    }
  }
}

std::vector<uint32_t> ByteBpeTokenizer::encode(const std::string& text,
                                               bool add_bos,
                                               bool add_eos) const {
  std::vector<uint32_t> toks;
  toks.reserve(text.size() + 2);
  if (add_bos) toks.push_back(kBosId);
  for (unsigned char ch : text) {
    toks.push_back(kByteOffset + static_cast<uint32_t>(ch));
  }

  // Apply deterministic merge rules in priority order.
  for (const auto& rule : merges_) {
    if (toks.size() < 2) break;
    std::size_t write_idx = 0;
    std::size_t read_idx = 0;
    while (read_idx < toks.size()) {
      if (read_idx + 1 < toks.size() && toks[read_idx] == rule.a &&
          toks[read_idx + 1] == rule.b) {
        toks[write_idx++] = rule.merged;
        read_idx += 2;
      } else {
        toks[write_idx++] = toks[read_idx++];
      }
    }
    toks.resize(write_idx);
  }

  if (add_eos) toks.push_back(kEosId);
  return toks;
}

std::string ByteBpeTokenizer::decode(const std::vector<uint32_t>& tokens,
                                     bool skip_special) const {
  std::string out;
  for (uint32_t id : tokens) {
    if (id >= pieces_.size()) continue;
    if (skip_special && id < kByteOffset) continue;
    out.append(pieces_[id]);
  }
  return out;
}

}  // namespace bitflow
