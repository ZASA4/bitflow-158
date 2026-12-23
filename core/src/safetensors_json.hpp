#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace bitflow::st_detail {

struct ParsedTensor {
  std::string name;
  std::string dtype;
  std::vector<uint64_t> shape;
  uint64_t begin = 0, end = 0;
};

class JsonCursor {
 public:
  explicit JsonCursor(std::string_view s) noexcept : s_(s) {}
  void ws() noexcept {
    while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\n' || s_[p_] == '\r')) ++p_;
  }
  bool eat(char ch) noexcept { ws(); if (p_ < s_.size() && s_[p_] == ch) { ++p_; return true; } return false; }
  bool peek(char ch) noexcept { ws(); return p_ < s_.size() && s_[p_] == ch; }
  bool eof() noexcept { ws(); return p_ >= s_.size(); }

  bool parse_string(std::string& out) {
    ws();
    if (p_ >= s_.size() || s_[p_] != '"') return false;
    ++p_;
    out.clear();
    while (p_ < s_.size()) {
      const char c = s_[p_++];
      if (c == '"') return true;
      if (c == '\\') {
        if (p_ >= s_.size()) return false;
        const char e = s_[p_++];
        if (e == '"' || e == '\\' || e == '/') out.push_back(e);
        else if (e == 'n') out.push_back('\n');
        else if (e == 'r') out.push_back('\r');
        else if (e == 't') out.push_back('\t');
        else return false;
      } else if (static_cast<unsigned char>(c) < 0x20u) {
        return false;
      } else {
        out.push_back(c);
      }
    }
    return false;
  }

  bool parse_u64(uint64_t& out) noexcept {
    ws();
    if (p_ >= s_.size() || s_[p_] < '0' || s_[p_] > '9') return false;
    uint64_t v = 0;
    while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') {
      const uint64_t d = static_cast<uint64_t>(s_[p_++] - '0');
      if (v > (std::numeric_limits<uint64_t>::max() - d) / 10u) return false;
      v = v * 10u + d;
    }
    out = v;
    return true;
  }

  bool skip_value(int depth = 0) {
    if (depth > 16) return false;
    ws();
    if (p_ >= s_.size()) return false;
    if (s_[p_] == '"') { std::string tmp; return parse_string(tmp); }
    if (s_[p_] == '{') {
      ++p_;
      if (eat('}')) return true;
      while (true) {
        std::string k;
        if (!parse_string(k) || !eat(':') || !skip_value(depth + 1)) return false;
        if (eat('}')) return true;
        if (!eat(',')) return false;
      }
    }
    if (s_[p_] == '[') {
      ++p_;
      if (eat(']')) return true;
      while (true) {
        if (!skip_value(depth + 1)) return false;
        if (eat(']')) return true;
        if (!eat(',')) return false;
      }
    }
    if (s_.substr(p_, 4) == "true") { p_ += 4; return true; }
    if (s_.substr(p_, 5) == "false") { p_ += 5; return true; }
    if (s_.substr(p_, 4) == "null") { p_ += 4; return true; }
    const std::size_t start = p_;
    while (p_ < s_.size() && (s_[p_] == '-' || s_[p_] == '+' || s_[p_] == '.' ||
           s_[p_] == 'e' || s_[p_] == 'E' || (s_[p_] >= '0' && s_[p_] <= '9'))) ++p_;
    return p_ > start;
  }

 private:
  std::string_view s_;
  std::size_t p_ = 0;
};

inline bool parse_u64_array(JsonCursor& jc, std::vector<uint64_t>& out) {
  out.clear();
  if (!jc.eat('[')) return false;
  if (jc.eat(']')) return true;
  while (true) {
    uint64_t v = 0;
    if (!jc.parse_u64(v)) return false;
    out.push_back(v);
    if (jc.eat(']')) return true;
    if (!jc.eat(',')) return false;
  }
}

inline bool parse_header(std::string_view json, std::vector<ParsedTensor>& out) {
  out.clear();
  JsonCursor jc(json);
  if (!jc.eat('{')) return false;
  if (jc.eat('}')) return jc.eof();
  while (true) {
    std::string name;
    if (!jc.parse_string(name) || !jc.eat(':')) return false;
    if (name == "__metadata__") {
      if (!jc.skip_value()) return false;
    } else {
      if (!jc.eat('{') || jc.peek('}')) return false;
      ParsedTensor pt;
      pt.name = std::move(name);
      bool has_dt = false, has_sh = false, has_off = false;
      while (true) {
        std::string key;
        if (!jc.parse_string(key) || !jc.eat(':')) return false;
        if (key == "dtype") { if (!jc.parse_string(pt.dtype)) return false; has_dt = true; }
        else if (key == "shape") { if (!parse_u64_array(jc, pt.shape)) return false; has_sh = true; }
        else if (key == "data_offsets") {
          std::vector<uint64_t> offs;
          if (!parse_u64_array(jc, offs) || offs.size() != 2u) return false;
          pt.begin = offs[0]; pt.end = offs[1]; has_off = true;
        } else {
          if (!jc.skip_value()) return false;
        }
        if (jc.eat('}')) break;
        if (!jc.eat(',')) return false;
      }
      if (!has_dt || !has_sh || !has_off) return false;
      out.push_back(std::move(pt));
    }
    if (jc.eat('}')) return jc.eof();
    if (!jc.eat(',')) return false;
  }
}

}  // namespace bitflow::st_detail
