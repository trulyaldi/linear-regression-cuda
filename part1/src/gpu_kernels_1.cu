#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cmath>

constexpr int THREADS_PER_BLOCK = 256;

__global__ void saxpy_gpu(int n, float a, const float* x, float* y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    y[i] = a * x[i] + y[i];
  }
}

__global__ void matvec_gpu(int n, int d, const float* X, const float* b, float* y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float sum = 0.0f;
    for (int j = 0; j < d; ++j) {
      sum += X[i * d + j] * b[j];
    }
    y[i] = sum;
  }
}

__global__ void matvec_trans_gpu(int n, int d, const float* X, const float* b, float* y) {
  int j = blockIdx.x;
  if (j >= d) return;

  __shared__ float cache[THREADS_PER_BLOCK];
  float sum = 0.0f;

  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    sum += X[i * d + j] * b[i];
  }
  cache[threadIdx.x] = sum;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      cache[threadIdx.x] += cache[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    y[j] = cache[0];
  }
}

__global__ void calculate_residual_gpu(int n, const float* y_pred, const float* y_true, float* r) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    r[i] = y_pred[i] - y_true[i];
  }
}

__global__ void reduce_l2_norm_gpu(int n, const float* x, float* partial_sums) {
  __shared__ float cache[THREADS_PER_BLOCK];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  
  float val = 0.0f;
  if (i < n) val = x[i] * x[i];
  cache[threadIdx.x] = val;
  __syncthreads();
  
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) cache[threadIdx.x] += cache[threadIdx.x + stride];
    __syncthreads();
  }
  
  if (threadIdx.x == 0) partial_sums[blockIdx.x] = cache[0];
}

__global__ void finalize_reduction_gpu(int num_blocks, float* partial_sums, float* result) {
  __shared__ float cache[THREADS_PER_BLOCK];
  int i = threadIdx.x;
  
  float val = 0.0f;
  if (i < num_blocks) val = partial_sums[i];
  cache[i] = val;
  __syncthreads();
  
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (i < stride) cache[i] += cache[i + stride];
    __syncthreads();
  }
  
  if (i == 0) {
    result[0] = sqrtf(cache[0]);
  }
}

float finalize_reduction_cpu(int num_blocks, float* partial_gpu) {
  float result = 0.0f;
  float* partial_cpu = new float[num_blocks];
  cudaMemcpy(partial_cpu, partial_gpu, num_blocks * sizeof(float), cudaMemcpyDeviceToHost);
  for (int i = 0; i < num_blocks; ++i) result += partial_cpu[i];
  delete[] partial_cpu;
  return sqrtf(result);
}