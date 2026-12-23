#include "bitflow/test_harness.hpp"
#include "bitflow/types.hpp"

#include <cstring>
#include <iostream>
#include <string>

BF_TEST(bootstrap_hardware_caps) {
  const auto caps = bitflow::detect_hardware_caps();
  BF_CHECK(!caps.arch.empty());
  BF_CHECK(caps.cpu_threads >= 1u);
}

int main(int argc, char** argv) {
  std::string filter;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg.rfind("--filter=", 0) == 0) {
      filter = arg.substr(9);
    } else if (arg == "--filter" && i + 1 < argc) {
      filter = argv[++i];
    }
  }

  int passed = 0;
  int failed = 0;
  for (const auto& tc : bitflow::test::registry()) {
    if (!filter.empty() && tc.name.find(filter) == std::string::npos) {
      continue;
    }
    try {
      tc.fn();
      std::cout << "[PASS] " << tc.name << "\n";
      ++passed;
    } catch (const std::exception& ex) {
      std::cerr << "[FAIL] " << tc.name << ": " << ex.what() << "\n";
      ++failed;
    }
  }

  std::cout << "Summary: " << passed << " passed, " << failed << " failed\n";
  return failed == 0 ? 0 : 1;
}
