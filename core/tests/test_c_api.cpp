#include "bitflow/c_api.h"
#include "bitflow/test_harness.hpp"

#include <cstring>
#include <string>
#include <vector>

BF_TEST(c_api_full_lifecycle_and_safety) {
  BF_CHECK(bf158_verify_receipt(nullptr) != 0);
  BF_CHECK(bf158_ttt_rollback(nullptr) != 0);

  bf158_model_cfg_t cfg{32, 16, 32, 2, 4, 2, 64};
  bf158_handle_t* h = nullptr;
  BF_CHECK_EQ(bf158_create_synth_model(&cfg, 0xCA91158u, &h), 0);
  BF_CHECK(h != nullptr);

  char caps_buf[512]{};
  BF_CHECK_EQ(bf158_hw_caps_json(h, caps_buf, sizeof(caps_buf)), 0);
  BF_CHECK(std::string(caps_buf).find("\"arch\"") != std::string::npos);

  char hash_before[128]{};
  BF_CHECK_EQ(bf158_model_hash_hex(h, hash_before, sizeof(hash_before)), 0);
  BF_CHECK_EQ(std::strlen(hash_before), 64u);

  const uint32_t prompt[3] = {1, 2, 3};
  uint32_t out_tok[6]{};
  size_t out_len = 0;
  char receipt[4096]{};
  BF_CHECK_EQ(bf158_generate(h, prompt, 3, 6, 1, 7, 1, out_tok, 6, &out_len,
                             receipt, sizeof(receipt)),
              0);
  BF_CHECK_EQ(out_len, 6u);
  BF_CHECK_EQ(bf158_verify_receipt(receipt), 0);

  // Tamper one hex character in receipt.
  std::string bad(receipt);
  const std::size_t pos = bad.find("merkle_root") + 16;
  bad[pos] = (bad[pos] == '0') ? '1' : '0';
  BF_CHECK(bf158_verify_receipt(bad.c_str()) != 0);

  // TTT adapt + exact rollback restores identical model hash.
  std::vector<int8_t> x(cfg.dim, 5);
  std::vector<int64_t> target(cfg.vocab_size, 40);
  int64_t pre = 0, post = 0;
  int32_t drift = 0;
  BF_CHECK_EQ(bf158_ttt_adapt(h, x.data(), x.size(), target.data(),
                              target.size(), &pre, &post, &drift),
              0);
  BF_CHECK(drift <= 1);
  BF_CHECK_EQ(bf158_ttt_rollback(h), 0);

  char hash_after[128]{};
  BF_CHECK_EQ(bf158_model_hash_hex(h, hash_after, sizeof(hash_after)), 0);
  BF_CHECK_EQ(std::strcmp(hash_before, hash_after), 0);

  bf158_destroy_model(h);
}
