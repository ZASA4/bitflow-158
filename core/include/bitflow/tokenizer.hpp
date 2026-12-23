#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bitflow {

// Deterministic zero-dependency UTF-8 byte-level BPE tokenizer.
// Special control tokens: [0..5]
// Raw byte fallback tokens: [6..261] (exact byte value + 6)
// Embedded BPE merge tokens: [262..vocab_size()-1]
// Guarantees 100% bijective round-trip decode(encode(s)) == s for ANY byte
// sequence (ASCII, Arabic, code, JSON, emojis, malformed UTF-8).
class ByteBpeTokenizer {
 public:
  static constexpr uint32_t kPadId = 0;
  static constexpr uint32_t kBosId = 1;
  static constexpr uint32_t kEosId = 2;
  static constexpr uint32_t kSysId = 3;
  static constexpr uint32_t kUsrId = 4;
  static constexpr uint32_t kAsstId = 5;
  static constexpr uint32_t kByteOffset = 6;
  static constexpr uint32_t kBaseVocab = 262;

  ByteBpeTokenizer();

  uint32_t vocab_size() const noexcept {
    return static_cast<uint32_t>(pieces_.size());
  }

  std::vector<uint32_t> encode(const std::string& text,
                               bool add_bos = false,
                               bool add_eos = false) const;

  std::string decode(const std::vector<uint32_t>& tokens,
                     bool skip_special = true) const;

 private:
  struct MergeRule {
    uint32_t a;
    uint32_t b;
    uint32_t merged;
  };
  std::vector<std::string> pieces_;
  std::vector<MergeRule> merges_;
};

}  // namespace bitflow
