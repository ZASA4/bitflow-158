#ifndef BITFLOW_C_API_H
#define BITFLOW_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bf158_handle bf158_handle_t;

typedef struct bf158_model_cfg {
  uint32_t vocab_size;
  uint32_t dim;
  uint32_t hidden_dim;
  uint32_t n_layers;
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t max_seq_len;
} bf158_model_cfg_t;

int32_t bf158_create_synth_model(const bf158_model_cfg_t* cfg, uint64_t seed,
                                 bf158_handle_t** out_handle);

int32_t bf158_load_model(const char* path, bf158_handle_t** out_handle);

void bf158_destroy_model(bf158_handle_t* handle);

int32_t bf158_save_model(bf158_handle_t* handle, const char* path);

int32_t bf158_generate(bf158_handle_t* handle, const uint32_t* prompt,
                       size_t prompt_len, size_t max_new_tokens,
                       uint32_t backend, uint64_t seed, int32_t greedy,
                       uint32_t* out_tokens, size_t out_tokens_cap,
                       size_t* out_tokens_len, char* receipt_json_out,
                       size_t receipt_json_cap);

int32_t bf158_ttt_adapt(bf158_handle_t* handle, const int8_t* x, size_t x_len,
                        const int64_t* target_y, size_t y_len,
                        int64_t* out_pre_loss, int64_t* out_post_loss,
                        int32_t* out_max_drift);

int32_t bf158_ttt_rollback(bf158_handle_t* handle);

int32_t bf158_verify_receipt(const char* receipt_json);

int32_t bf158_hw_caps_json(bf158_handle_t* handle, char* out_json,
                           size_t out_cap);

int32_t bf158_model_hash_hex(bf158_handle_t* handle, char* out_hex,
                             size_t out_cap);

/* Phase 2 UTF-8 byte-level BPE tokenizer & text generation with telemetry. */
int32_t bf158_encode_text(const char* utf8_text, uint32_t* out_tokens,
                          size_t out_cap, size_t* out_len);

int32_t bf158_decode_tokens(const uint32_t* tokens, size_t tokens_len,
                            char* out_utf8, size_t out_cap, size_t* out_len);

int32_t bf158_generate_text(bf158_handle_t* handle, const char* prompt_utf8,
                            size_t max_new_tokens, uint32_t backend,
                            int32_t use_speculative, uint64_t seed,
                            uint32_t* out_tokens, size_t out_tokens_cap,
                            size_t* out_tokens_len, double* out_tok_per_sec,
                            char* receipt_json_out, size_t receipt_json_cap);

/* Phase 3 SafeTensors -> .bf158 converter and streaming token callback ABI. */
typedef int32_t (*bf158_token_cb_t)(uint32_t token_id, const char* piece_utf8,
                                    size_t piece_len, void* user_data);

int32_t bf158_convert_safetensors(const char* in_path, const char* out_path,
                                  uint64_t* out_tensors,
                                  uint64_t* out_bytes_written);

int32_t bf158_generate_stream(bf158_handle_t* handle, const char* prompt_utf8,
                              size_t max_new_tokens, uint32_t backend,
                              int32_t use_speculative, uint64_t seed,
                              bf158_token_cb_t cb, void* user_data,
                              double* out_tok_per_sec, char* receipt_json_out,
                              size_t receipt_json_cap);

/* Phase 4 GGUF v3 import, RFC 8032 Ed25519 attestation & continuous batching. */
int32_t bf158_convert_gguf(const char* in_path, const char* out_path,
                           uint64_t* out_tensors, uint64_t* out_bytes_written);

int32_t bf158_attestation_pubkey_hex(bf158_handle_t* handle, char* out_hex,
                                     size_t out_cap);

int32_t bf158_sign_receipt(bf158_handle_t* handle, const char* receipt_json,
                           char* out_cert_json, size_t out_cap);

int32_t bf158_verify_attestation(const char* cert_json, const char* pubkey_hex);

int32_t bf158_batch_generate(bf158_handle_t* handle,
                             const char* const* prompts_utf8,
                             size_t num_prompts, size_t max_new_tokens,
                             uint32_t backend, uint64_t seed,
                             char* out_json, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* BITFLOW_C_API_H */
