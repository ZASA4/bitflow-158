#include "bitflow/test_harness.hpp"
#include "bitflow/tokenizer.hpp"

#include <string>
#include <vector>

BF_TEST(tokenizer_lossless_roundtrip_multilingual_and_binary) {
  bitflow::ByteBpeTokenizer tok;
  BF_CHECK(tok.vocab_size() > bitflow::ByteBpeTokenizer::kBaseVocab);

  const std::vector<std::string> samples = {
      "",
      "Hello, BitFlow-158! The quick brown fox jumps over the lazy dog.",
      "مرحبا بك في محرك BitFlow-158 الذكي للذكاء الاصطناعي!",
      "int main() { const int x = 42; return x == 42 ? 0 : 1; }\n",
      "{\"status\":\"ok\",\"tokens\":[1,2,3]}",
      std::string("\x00\xff\xfe\x80\x81\xC0\xAF", 7),
  };

  for (const auto& s : samples) {
    const auto ids = tok.encode(s, false, false);
    const std::string dec = tok.decode(ids, true);
    BF_CHECK_EQ(dec, s);

    const auto with_ctrl = tok.encode(s, true, true);
    BF_CHECK_EQ(with_ctrl.front(), bitflow::ByteBpeTokenizer::kBosId);
    BF_CHECK_EQ(with_ctrl.back(), bitflow::ByteBpeTokenizer::kEosId);
    BF_CHECK_EQ(tok.decode(with_ctrl, true), s);
  }
}

BF_TEST(tokenizer_bpe_compression_works) {
  bitflow::ByteBpeTokenizer tok;
  const std::string text = "the return const int value in the function";
  const auto ids = tok.encode(text);
  BF_CHECK(ids.size() < text.size());
  BF_CHECK_EQ(tok.decode(ids), text);
}
