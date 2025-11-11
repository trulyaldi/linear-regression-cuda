CXX := g++
NVCC := nvcc
CXXFLAGS := -O3 -march=native -std=c++17 -Wall
NVCCFLAGS := -O3 -std=c++17 \
	-gencode=arch=compute_60,code=sm_60 \
	-gencode=arch=compute_70,code=sm_70 \
	-gencode=arch=compute_80,code=sm_80 \
	-Xcompiler "-O3 -march=native"

SRCDIR := src
OBJDIR := obj
BINDIR := bin

SRCS := $(SRCDIR)/cpu_kernels.cpp $(SRCDIR)/gpu_kernels.cu $(SRCDIR)/timing_harness.cu
OBJS := $(OBJDIR)/cpu_kernels.o $(OBJDIR)/gpu_kernels.o $(OBJDIR)/timing_harness.o
BIN := $(BINDIR)/part0

.PHONY: all run clean

all: $(BIN)

$(OBJDIR):
	mkdir -p $(OBJDIR)

$(BINDIR):
	mkdir -p $(BINDIR)

$(OBJDIR)/cpu_kernels.o: $(SRCDIR)/cpu_kernels.cpp | $(OBJDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJDIR)/gpu_kernels.o: $(SRCDIR)/gpu_kernels.cu | $(OBJDIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(OBJDIR)/timing_harness.o: $(SRCDIR)/timing_harness.cu | $(OBJDIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BIN): $(OBJS) | $(BINDIR)
	$(NVCC) $(NVCCFLAGS) $^ -o $@

run: $(BIN)
	$(BIN)

clean:
	rm -rf $(OBJDIR) $(BINDIR)