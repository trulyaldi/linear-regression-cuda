CXX = g++
NVCC = nvcc
CXXFLAGS = -O3 -march=native -std=c++17 -fopenmp
NVCCFLAGS = -O3 -std=c++17 -Xcompiler "-O3 -march=native -fopenmp"

SRC_DIR = src
BIN_DIR = bin
BUILD_DIR = build

CPU_OBJ = $(BUILD_DIR)/cpu_kernels_1.o
GPU_OBJ = $(BUILD_DIR)/gpu_kernels_1.o
EXECUTABLE = $(BIN_DIR)/part2

.PHONY: all clean

all: $(BUILD_DIR) $(BIN_DIR) $(EXECUTABLE)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(EXECUTABLE): $(CPU_OBJ) $(GPU_OBJ) $(SRC_DIR)/timing_harness_2.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $(CPU_OBJ) $(GPU_OBJ) $(SRC_DIR)/timing_harness_2.cu -lm

$(CPU_OBJ): $(SRC_DIR)/cpu_kernels_1.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<

$(GPU_OBJ): $(SRC_DIR)/gpu_kernels_1.cu
	$(NVCC) $(NVCCFLAGS) -c -o $@ $<

clean:
	rm -rf $(BUILD_DIR) $(BIN_DIR)