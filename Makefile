UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

CXX := c++
CXXFLAGS_COMMON := -std=c++20 -Wall -Wextra -Werror -pthread -Icore/include
OBJCXX_FLAGS := -fobjc-arc

BUILD_DIR := build
SRC_CPP := $(wildcard core/src/*.cpp)
TEST_CPP := $(wildcard core/tests/*.cpp)

ifeq ($(UNAME_S),Darwin)
  ifeq ($(UNAME_M),arm64)
    CXXFLAGS_COMMON += -mcpu=native
  endif
  PLATFORM_SRC := $(filter-out core/src/backend_gpu_portable.cpp,$(SRC_CPP))
  METAL_MM := $(wildcard core/src/backend_metal.mm)
  LDFLAGS_PLATFORM := -framework Metal -framework Foundation
  SHLIB_EXT := dylib
  SHLIB_FLAGS := -dynamiclib -install_name @rpath/libbitflow.dylib
else
  PLATFORM_SRC := $(SRC_CPP)
  METAL_MM :=
  LDFLAGS_PLATFORM :=
  SHLIB_EXT := so
  SHLIB_FLAGS := -shared -fPIC
endif

SRCS := $(PLATFORM_SRC) $(METAL_MM)
C_API_SRC := $(wildcard core/src/c_api.cpp)
BENCH_SRC := $(wildcard core/bench/bench_runner.cpp)

RELEASE_OBJ := $(patsubst core/src/%.mm,$(BUILD_DIR)/rel_%.o,$(patsubst core/src/%.cpp,$(BUILD_DIR)/rel_%.o,$(SRCS)))
RELEASE_TEST_OBJ := $(patsubst core/tests/%.cpp,$(BUILD_DIR)/rel_t_%.o,$(TEST_CPP))

ASAN_OBJ := $(patsubst core/src/%.mm,$(BUILD_DIR)/asan_%.o,$(patsubst core/src/%.cpp,$(BUILD_DIR)/asan_%.o,$(SRCS)))
ASAN_TEST_OBJ := $(patsubst core/tests/%.cpp,$(BUILD_DIR)/asan_t_%.o,$(TEST_CPP))

TSAN_OBJ := $(patsubst core/src/%.mm,$(BUILD_DIR)/tsan_%.o,$(patsubst core/src/%.cpp,$(BUILD_DIR)/tsan_%.o,$(SRCS)))
TSAN_TEST_OBJ := $(patsubst core/tests/%.cpp,$(BUILD_DIR)/tsan_t_%.o,$(TEST_CPP))

SHLIB_OBJ := $(patsubst core/src/%.mm,$(BUILD_DIR)/sh_%.o,$(patsubst core/src/%.cpp,$(BUILD_DIR)/sh_%.o,$(SRCS)))

.PHONY: all release asan tsan shlib bench clean

all: release asan tsan

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

# Release objects & binary
$(BUILD_DIR)/rel_%.o: core/src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_COMMON) -O3 -DNDEBUG -c $< -o $@

$(BUILD_DIR)/rel_%.o: core/src/%.mm | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_COMMON) $(OBJCXX_FLAGS) -O3 -DNDEBUG -c $< -o $@

$(BUILD_DIR)/rel_t_%.o: core/tests/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_COMMON) -O3 -DNDEBUG -c $< -o $@

release: $(RELEASE_OBJ) $(RELEASE_TEST_OBJ)
	$(CXX) $(CXXFLAGS_COMMON) -O3 $(RELEASE_OBJ) $(RELEASE_TEST_OBJ) $(LDFLAGS_PLATFORM) -o $(BUILD_DIR)/bitflow_tests

# ASan + UBSan objects & binary
$(BUILD_DIR)/asan_%.o: core/src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_COMMON) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -c $< -o $@

$(BUILD_DIR)/asan_%.o: core/src/%.mm | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_COMMON) $(OBJCXX_FLAGS) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -c $< -o $@

$(BUILD_DIR)/asan_t_%.o: core/tests/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_COMMON) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -c $< -o $@

asan: $(ASAN_OBJ) $(ASAN_TEST_OBJ)
	$(CXX) $(CXXFLAGS_COMMON) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer $(ASAN_OBJ) $(ASAN_TEST_OBJ) $(LDFLAGS_PLATFORM) -o $(BUILD_DIR)/bitflow_tests_asan

# TSan objects & binary
$(BUILD_DIR)/tsan_%.o: core/src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_COMMON) -O1 -g -fsanitize=thread -fno-omit-frame-pointer -c $< -o $@

$(BUILD_DIR)/tsan_%.o: core/src/%.mm | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_COMMON) $(OBJCXX_FLAGS) -O1 -g -fsanitize=thread -fno-omit-frame-pointer -c $< -o $@

$(BUILD_DIR)/tsan_t_%.o: core/tests/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_COMMON) -O1 -g -fsanitize=thread -fno-omit-frame-pointer -c $< -o $@

tsan: $(TSAN_OBJ) $(TSAN_TEST_OBJ)
	$(CXX) $(CXXFLAGS_COMMON) -O1 -g -fsanitize=thread -fno-omit-frame-pointer $(TSAN_OBJ) $(TSAN_TEST_OBJ) $(LDFLAGS_PLATFORM) -o $(BUILD_DIR)/bitflow_tests_tsan

# Shared library
$(BUILD_DIR)/sh_%.o: core/src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_COMMON) -O3 -DNDEBUG -fPIC -c $< -o $@

$(BUILD_DIR)/sh_%.o: core/src/%.mm | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_COMMON) $(OBJCXX_FLAGS) -O3 -DNDEBUG -fPIC -c $< -o $@

shlib: $(SHLIB_OBJ)
ifneq ($(strip $(C_API_SRC)),)
	$(CXX) $(CXXFLAGS_COMMON) -O3 $(SHLIB_FLAGS) $(SHLIB_OBJ) $(LDFLAGS_PLATFORM) -o $(BUILD_DIR)/libbitflow.$(SHLIB_EXT)
else
	@echo "No c_api.cpp yet; skipping shlib"
endif

# Benchmark binary
bench: $(RELEASE_OBJ)
ifneq ($(strip $(BENCH_SRC)),)
	$(CXX) $(CXXFLAGS_COMMON) -O3 -DNDEBUG $(RELEASE_OBJ) $(BENCH_SRC) $(LDFLAGS_PLATFORM) -o $(BUILD_DIR)/bench_runner
else
	@echo "No bench_runner.cpp yet; skipping bench"
endif

clean:
	rm -rf $(BUILD_DIR)
