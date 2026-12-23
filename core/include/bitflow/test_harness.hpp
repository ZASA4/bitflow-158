#pragma once

#include <cstdint>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace bitflow::test {

struct TestCase {
  std::string name;
  std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
  static std::vector<TestCase> cases;
  return cases;
}

struct Registrar {
  Registrar(const char* name, std::function<void()> fn) {
    registry().push_back(TestCase{name, std::move(fn)});
  }
};

class AssertionError : public std::runtime_error {
 public:
  explicit AssertionError(const std::string& msg) : std::runtime_error(msg) {}
};

inline void check_impl(bool cond, const char* expr, const char* file, int line) {
  if (!cond) {
    std::ostringstream oss;
    oss << file << ":" << line << ": check failed: " << expr;
    throw AssertionError(oss.str());
  }
}

template <typename A, typename B>
inline void check_eq_impl(const A& a, const B& b, const char* ea, const char* eb,
                          const char* file, int line) {
  if (!(a == b)) {
    std::ostringstream oss;
    oss << file << ":" << line << ": equality failed: " << ea << " (" << a
        << ") != " << eb << " (" << b << ")";
    throw AssertionError(oss.str());
  }
}

}  // namespace bitflow::test

#define BF_TEST(name)                                                       \
  static void bf_test_fn_##name();                                          \
  static ::bitflow::test::Registrar bf_test_reg_##name(#name,               \
                                                       bf_test_fn_##name);  \
  static void bf_test_fn_##name()

#define BF_CHECK(expr) \
  ::bitflow::test::check_impl(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

#define BF_CHECK_EQ(a, b) \
  ::bitflow::test::check_eq_impl((a), (b), #a, #b, __FILE__, __LINE__)
