CXX      := clang++
# zstd compresses the flight recorder's failure windows (brew install zstd).
ZSTD_PREFIX ?= $(shell brew --prefix zstd 2>/dev/null || echo /opt/homebrew)
CXXFLAGS := -std=c++20 -O3 -fobjc-arc -Wall -Wextra -I$(ZSTD_PREFIX)/include
LDFLAGS  := -framework Metal -framework Foundation $(ZSTD_PREFIX)/lib/libzstd.a

TARGET   := benchmarks/uma_cosim_bench
SRC      := benchmarks/uma_cosim_bench.mm

# UMA-VerifyPipe library (EXPERIMENT_SPEC.md Phase 1)
BUILD    := build
LIB      := $(BUILD)/libuma_verify.a
LIB_TEST := $(BUILD)/test_uma_pipe

.PHONY: all run clean lib test kernel-bench example

all: $(TARGET) $(LIB)

lib: $(LIB)

$(BUILD)/uma_verify_pipe.o: src/uma_verify_pipe.mm include/uma_verify_pipe.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -Iinclude -c $< -o $@

$(LIB): $(BUILD)/uma_verify_pipe.o
	rm -f $@
	ar rcs $@ $^

$(LIB_TEST): tests/test_uma_pipe.cpp $(LIB) include/uma_verify_pipe.h
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Iinclude -I$(ZSTD_PREFIX)/include $< $(LIB) $(LDFLAGS) -o $@

test: $(LIB_TEST)
	./$(LIB_TEST)

$(BUILD)/uma_kernel_bench: benchmarks/uma_kernel_bench.cpp $(LIB) include/uma_verify_pipe.h
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Iinclude $< $(LIB) $(LDFLAGS) -o $@

kernel-bench: $(BUILD)/uma_kernel_bench
	./$(BUILD)/uma_kernel_bench

$(BUILD)/minimal: examples/minimal.cpp $(LIB) include/uma_verify_pipe.h
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Iinclude $< $(LIB) $(LDFLAGS) -o $@

example: $(BUILD)/minimal
	./$(BUILD)/minimal

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $(SRC) $(LDFLAGS) -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)
	rm -rf $(BUILD)
