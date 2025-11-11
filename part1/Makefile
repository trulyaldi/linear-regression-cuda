# Compiler settings
CXX = g++
NVCC = nvcc
# Add -fopenmp for OpenMP support
CXXFLAGS = -O3 -march=native -std=c++17 -Wall -fopenmp
# More robust NVCC flags for different GPU architectures
NVCCFLAGS = -O3 -std=c++17 \
            -gencode=arch=compute_60,code=sm_60 \
            -gencode=arch=compute_70,code=sm_70 \
            -gencode=arch=compute_80,code=sm_80
# Add -Xcompiler -fopenmp to pass the flag to the host linker via nvcc
LDFLAGS = -L/usr/local/cuda/lib64 -lcudart -Xcompiler -fopenmp

# Directories
SRC_DIR = src
OBJ_DIR = obj
BIN_DIR = bin

# Source files, matching the names in your 'src' directory
CPP_SRCS = $(SRC_DIR)/cpu_kernels_1.cpp
CU_SRCS = $(SRC_DIR)/gpu_kernels_1.cu $(SRC_DIR)/timing_harness_1.cu

# Automatically generate object file names from source file names
OBJS = $(patsubst $(SRC_DIR)/%.cpp,$(OBJ_DIR)/%.o,$(CPP_SRCS)) \
       $(patsubst $(SRC_DIR)/%.cu,$(OBJ_DIR)/%.o,$(CU_SRCS))

# Executable name
TARGET = $(BIN_DIR)/part1

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS)
	@mkdir -p $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(LDFLAGS)
	@echo "Linked executable: $@"

# Rule to compile C++ files
$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp
	@mkdir -p $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@
	@echo "Compiled $< -> $@"

# Rule to compile CUDA files
$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cu
	@mkdir -p $(OBJ_DIR)
	$(NVCC) $(NVCCFLAGS) -Xcompiler "$(CXXFLAGS)" -c $< -o $@
	@echo "Compiled $< -> $@"

clean:
	@rm -rf $(OBJ_DIR) $(BIN_DIR) data/*.csv
	@echo "Cleaned build directories and CSV data."