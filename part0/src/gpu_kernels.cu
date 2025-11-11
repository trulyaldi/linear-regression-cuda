#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

__global__ void saxpy_gpu(int n, float a, const float* x, float* y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i] + y[i];
}

__global__ void dot_gpu_kernel(int n, const float* x, const float* y, float* partial) {
  __shared__ float cache[256];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  
  float sum = 0.0f;
  if (i < n) sum = x[i] * y[i];
  cache[threadIdx.x] = sum;
  __syncthreads();
  
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) cache[threadIdx.x] += cache[threadIdx.x + stride];
    __syncthreads();
  }
  
  if (threadIdx.x == 0) partial[blockIdx.x] = cache[0];
}

float dot_gpu_finalize(int num_blocks, float* partial_gpu) {
  float result = 0.0f;
  float* partial_cpu = new float[num_blocks];
  cudaMemcpy(partial_cpu, partial_gpu, num_blocks * sizeof(float), cudaMemcpyDeviceToHost);
  for (int i = 0; i < num_blocks; ++i) result += partial_cpu[i];
  delete[] partial_cpu;
  return result;
}