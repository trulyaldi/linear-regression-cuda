#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <algorithm>

void saxpy_cpu(int n, float a, const float* x, float* y);
float dot_cpu(int n, const float* x, const float* y);

__global__ void saxpy_gpu(int n, float a, const float* x, float* y);
__global__ void dot_gpu_kernel(int n, const float* x, const float* y, float* partial);
float dot_gpu_finalize(int num_blocks, float* partial_gpu);

static void fill_random(int n, float* x, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (int i = 0; i < n; ++i) x[i] = dist(rng);
}

int main() {
  const uint32_t base_seed = 101;
  
  int sizes[] = {100000, 300000, 1000000, 3000000, 10000000};
  int num_sizes = 5;
  const float a = 2.0f;
  const int warmups = 3;
  const int trials = 10;
  
  printf("\n=== Validation (N=10000) ===\n");
  int val_n = 10000;
  float* val_x = (float*)malloc(val_n * sizeof(float));
  float* val_y = (float*)malloc(val_n * sizeof(float));
  float* val_y_cpu = (float*)malloc(val_n * sizeof(float));
  float* val_y_gpu_result = (float*)malloc(val_n * sizeof(float));
  
  fill_random(val_n, val_x, base_seed);
  fill_random(val_n, val_y, base_seed + 1);
  
  std::copy(val_y, val_y + val_n, val_y_cpu);
  saxpy_cpu(val_n, a, val_x, val_y_cpu);
  
  float* val_x_gpu, *val_y_gpu;
  cudaMalloc(&val_x_gpu, val_n * sizeof(float));
  cudaMalloc(&val_y_gpu, val_n * sizeof(float));
  
  std::copy(val_y, val_y + val_n, val_y_gpu_result);
  cudaMemcpy(val_x_gpu, val_x, val_n * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(val_y_gpu, val_y_gpu_result, val_n * sizeof(float), cudaMemcpyHostToDevice);
  
  int val_grid = (val_n + 255) / 256;
  saxpy_gpu<<<val_grid, 256>>>(val_n, a, val_x_gpu, val_y_gpu);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "SAXPY GPU error: %s\n", cudaGetErrorString(err));
    return 1;
  }
  
  cudaMemcpy(val_y_gpu_result, val_y_gpu, val_n * sizeof(float), cudaMemcpyDeviceToHost);
  
  float max_error = 0.0f;
  for (int i = 0; i < val_n; ++i) {
    max_error = fmaxf(max_error, fabsf(val_y_cpu[i] - val_y_gpu_result[i]));
  }
  printf("SAXPY validation: max_error=%.2e (tolerance=1e-5)\n", max_error);
  if (max_error > 1e-5) {
    fprintf(stderr, "VALIDATION FAILED\n");
    return 1;
  }
  
  fill_random(val_n, val_y, base_seed + 1);
  float cpu_dot = dot_cpu(val_n, val_x, val_y);
  
  float* val_partial_gpu;
  cudaMalloc(&val_partial_gpu, val_grid * sizeof(float));
  cudaMemcpy(val_x_gpu, val_x, val_n * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(val_y_gpu, val_y, val_n * sizeof(float), cudaMemcpyHostToDevice);
  dot_gpu_kernel<<<val_grid, 256>>>(val_n, val_x_gpu, val_y_gpu, val_partial_gpu);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "DOT GPU error: %s\n", cudaGetErrorString(err));
    return 1;
  }
  float gpu_dot = dot_gpu_finalize(val_grid, val_partial_gpu);
  
  float dot_error = fabsf(cpu_dot - gpu_dot) / (fabsf(cpu_dot) + 1e-8);
  printf("DOT validation: CPU=%.6f, GPU=%.6f, rel_error=%.2e\n", cpu_dot, gpu_dot, dot_error);
  if (dot_error > 1e-4) {
    fprintf(stderr, "VALIDATION FAILED\n");
    return 1;
  }
  
  cudaFree(val_x_gpu);
  cudaFree(val_y_gpu);
  cudaFree(val_partial_gpu);
  free(val_x);
  free(val_y);
  free(val_y_cpu);
  free(val_y_gpu_result);
  
  FILE* csv = fopen("results.csv", "w");
  if (!csv) {
    fprintf(stderr, "Error: cannot open results.csv\n");
    return 1;
  }
  fprintf(csv, "N,operation,cpu_capped,cpu_mean_ms,cpu_std_ms,gpu_e2e_mean_ms,gpu_e2e_std_ms,gpu_kernel_mean_ms,gpu_kernel_std_ms\n");
  
  for (int s = 0; s < num_sizes; ++s) {
    int N = sizes[s];
    printf("\nProcessing N = %d\n", N);
    
    float* x_cpu = (float*)malloc(N * sizeof(float));
    float* y_cpu = (float*)malloc(N * sizeof(float));
    float* y_ref = (float*)malloc(N * sizeof(float));
    
    fill_random(N, x_cpu, base_seed + 2);
    fill_random(N, y_cpu, base_seed + 3);
    std::copy(y_cpu, y_cpu + N, y_ref);
    
    std::vector<double> cpu_times;
    int cpu_capped = 0;
    
    printf("  SAXPY CPU...\n");
    for (int t = 0; t < warmups + trials; ++t) {
      std::copy(y_ref, y_ref + N, y_cpu);
      auto ts = std::chrono::steady_clock::now();
      saxpy_cpu(N, a, x_cpu, y_cpu);
      auto te = std::chrono::steady_clock::now();
      
      double dt = std::chrono::duration<double, std::milli>(te - ts).count();
      if (dt > 60000.0) {
        cpu_capped = 1;
        break;
      }
      if (t >= warmups) cpu_times.push_back(dt);
    }
    
    double cpu_mean = 0.0, cpu_std = 0.0;
    if (!cpu_capped && cpu_times.size() == trials) {
      for (double t : cpu_times) cpu_mean += t;
      cpu_mean /= trials;
      for (double t : cpu_times) cpu_std += (t - cpu_mean) * (t - cpu_mean);
      cpu_std = sqrt(cpu_std / trials);
    } else if (cpu_capped) {
      cpu_mean = 60001.0;
      cpu_std = -1.0;
    }
    
    printf("  SAXPY GPU...\n");
    float* x_gpu, *y_gpu;
    cudaMalloc(&x_gpu, N * sizeof(float));
    cudaMalloc(&y_gpu, N * sizeof(float));
    
    cudaEvent_t e2e_start, e2e_stop, kernel_start, kernel_stop;
    cudaEventCreate(&e2e_start);
    cudaEventCreate(&e2e_stop);
    cudaEventCreate(&kernel_start);
    cudaEventCreate(&kernel_stop);
    
    std::vector<double> gpu_e2e_times, gpu_kernel_times;
    int grid = (N + 255) / 256;
    
    for (int t = 0; t < warmups + trials; ++t) {
      cudaEventRecord(e2e_start);
      cudaMemcpy(x_gpu, x_cpu, N * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(y_gpu, y_ref, N * sizeof(float), cudaMemcpyHostToDevice);
      
      cudaEventRecord(kernel_start);
      saxpy_gpu<<<grid, 256>>>(N, a, x_gpu, y_gpu);
      cudaEventRecord(kernel_stop);
      
      cudaMemcpy(y_cpu, y_gpu, N * sizeof(float), cudaMemcpyDeviceToHost);
      cudaEventRecord(e2e_stop);
      
      cudaEventSynchronize(e2e_stop);
      
      if (t >= warmups) {
        float e2e_ms, kernel_ms;
        cudaEventElapsedTime(&e2e_ms, e2e_start, e2e_stop);
        cudaEventElapsedTime(&kernel_ms, kernel_start, kernel_stop);
        gpu_e2e_times.push_back(e2e_ms);
        gpu_kernel_times.push_back(kernel_ms);
      }
    }
    
    double gpu_e2e_mean = 0.0, gpu_e2e_std = 0.0;
    double gpu_kernel_mean = 0.0, gpu_kernel_std = 0.0;
    
    for (double t : gpu_e2e_times) gpu_e2e_mean += t;
    gpu_e2e_mean /= trials;
    for (double t : gpu_e2e_times) gpu_e2e_std += (t - gpu_e2e_mean) * (t - gpu_e2e_mean);
    gpu_e2e_std = sqrt(gpu_e2e_std / trials);
    
    for (double t : gpu_kernel_times) gpu_kernel_mean += t;
    gpu_kernel_mean /= trials;
    for (double t : gpu_kernel_times) gpu_kernel_std += (t - gpu_kernel_mean) * (t - gpu_kernel_mean);
    gpu_kernel_std = sqrt(gpu_kernel_std / trials);
    
    fprintf(csv, "%d,SAXPY,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", N, cpu_capped, cpu_mean, cpu_std, gpu_e2e_mean, gpu_e2e_std, gpu_kernel_mean, gpu_kernel_std);
    
    printf("  DOT CPU...\n");
    cpu_times.clear();
    cpu_capped = 0;
    
    for (int t = 0; t < warmups + trials; ++t) {
      auto ts = std::chrono::steady_clock::now();
      volatile float s = dot_cpu(N, x_cpu, y_cpu);
      (void)s;
      auto te = std::chrono::steady_clock::now();
      
      double dt = std::chrono::duration<double, std::milli>(te - ts).count();
      if (dt > 60000.0) {
        cpu_capped = 1;
        break;
      }
      if (t >= warmups) cpu_times.push_back(dt);
    }
    
    cpu_mean = 0.0;
    cpu_std = 0.0;
    if (!cpu_capped && cpu_times.size() == trials) {
      for (double t : cpu_times) cpu_mean += t;
      cpu_mean /= trials;
      for (double t : cpu_times) cpu_std += (t - cpu_mean) * (t - cpu_mean);
      cpu_std = sqrt(cpu_std / trials);
    } else if (cpu_capped) {
      cpu_mean = 60001.0;
      cpu_std = -1.0;
    }
    
    printf("  DOT GPU...\n");
    float* partial_gpu;
    cudaMalloc(&partial_gpu, grid * sizeof(float));
    
    gpu_e2e_times.clear();
    gpu_kernel_times.clear();
    
    for (int t = 0; t < warmups + trials; ++t) {
      cudaEventRecord(e2e_start);
      cudaMemcpy(x_gpu, x_cpu, N * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(y_gpu, y_cpu, N * sizeof(float), cudaMemcpyHostToDevice);
      
      cudaEventRecord(kernel_start);
      dot_gpu_kernel<<<grid, 256>>>(N, x_gpu, y_gpu, partial_gpu);
      cudaEventRecord(kernel_stop);
      
      float result = dot_gpu_finalize(grid, partial_gpu);
      (void)result;
      
      cudaEventRecord(e2e_stop);
      cudaEventSynchronize(e2e_stop);
      
      if (t >= warmups) {
        float e2e_ms, kernel_ms;
        cudaEventElapsedTime(&e2e_ms, e2e_start, e2e_stop);
        cudaEventElapsedTime(&kernel_ms, kernel_start, kernel_stop);
        gpu_e2e_times.push_back(e2e_ms);
        gpu_kernel_times.push_back(kernel_ms);
      }
    }
    
    gpu_e2e_mean = 0.0;
    gpu_e2e_std = 0.0;
    gpu_kernel_mean = 0.0;
    gpu_kernel_std = 0.0;
    
    for (double t : gpu_e2e_times) gpu_e2e_mean += t;
    gpu_e2e_mean /= trials;
    for (double t : gpu_e2e_times) gpu_e2e_std += (t - gpu_e2e_mean) * (t - gpu_e2e_mean);
    gpu_e2e_std = sqrt(gpu_e2e_std / trials);
    
    for (double t : gpu_kernel_times) gpu_kernel_mean += t;
    gpu_kernel_mean /= trials;
    for (double t : gpu_kernel_times) gpu_kernel_std += (t - gpu_kernel_mean) * (t - gpu_kernel_mean);
    gpu_kernel_std = sqrt(gpu_kernel_std / trials);
    
    fprintf(csv, "%d,DOT,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", N, cpu_capped, cpu_mean, cpu_std, gpu_e2e_mean, gpu_e2e_std, gpu_kernel_mean, gpu_kernel_std);
    
    cudaEventDestroy(e2e_start);
    cudaEventDestroy(e2e_stop);
    cudaEventDestroy(kernel_start);
    cudaEventDestroy(kernel_stop);
    
    cudaFree(x_gpu);
    cudaFree(y_gpu);
    cudaFree(partial_gpu);
    free(x_cpu);
    free(y_cpu);
    free(y_ref);
  }
  
  fclose(csv);
  printf("\nResults written to results.csv\n");
  return 0;
}