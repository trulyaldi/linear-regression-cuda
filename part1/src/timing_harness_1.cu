#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <algorithm>
#include <iostream>
#include <numeric>
#include <omp.h>

void matvec_cpu(int n, int d, const float* X, const float* b, float* y);
void matvec_trans_cpu(int n, int d, const float* X, const float* b, float* y);
void saxpy_cpu(int n, float a, const float* x, float* y);
void matvec_cpu_omp(int n, int d, const float* X, const float* b, float* y);
void matvec_trans_cpu_omp(int n, int d, const float* X, const float* b, float* y);
void saxpy_cpu_omp(int n, float a, const float* x, float* y);

__global__ void matvec_gpu(int n, int d, const float* X, const float* b, float* y);
__global__ void matvec_trans_gpu(int n, int d, const float* X, const float* b, float* y);
__global__ void calculate_residual_gpu(int n, const float* y_pred, const float* y_true, float* r);
__global__ void saxpy_gpu(int n, float a, const float* x, float* y);
__global__ void reduce_l2_norm_gpu(int n, const float* x, float* partial_sums);
__global__ void finalize_reduction_gpu(int num_blocks, float* partial_sums, float* result);

constexpr int THREADS_PER_BLOCK = 256;
constexpr int OMP_THREADS = 4;

void generate_data(int n, int d, float* X, float* y, float* beta_true, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (int i = 0; i < n * d; ++i) X[i] = dist(rng);
    for (int i = 0; i < d; ++i) beta_true[i] = dist(rng);
    std::vector<float> y_pred(n);
    matvec_cpu(n, d, X, beta_true, y_pred.data());
    float y_var = 0.0f;
    for(int i=0; i<n; ++i) y_var += y_pred[i] * y_pred[i];
    y_var /= n;
    float noise_std = sqrtf(y_var * (1.0f / 0.9f - 1.0f));
    std::normal_distribution<float> noise_dist(0.0f, noise_std);
    for (int i = 0; i < n; ++i) y[i] = y_pred[i] + noise_dist(rng);
}

int fbgd_cpu_serial(int n, int d, const float* X, const float* y, float* beta, float eta, int max_iters, float tol, std::vector<float>& history) {
    std::vector<float> y_pred(n), residual(n), grad(d);
    float g0_norm = -1.0;
    int iter = 0;
    for (iter = 0; iter < max_iters; ++iter) {
        matvec_cpu(n, d, X, beta, y_pred.data());
        for(int i=0; i<n; ++i) residual[i] = y_pred[i] - y[i];
        matvec_trans_cpu(n, d, X, residual.data(), grad.data());
        float g_norm = 0.0f;
        for(int i=0; i<d; ++i) g_norm += grad[i] * grad[i];
        g_norm = sqrtf(g_norm);
        if (iter == 0) g0_norm = g_norm;
        history.push_back(g_norm);
        if (g0_norm > 1e-9 && (g_norm / g0_norm < tol)) break;
        saxpy_cpu(d, -eta, grad.data(), beta);
    }
    return iter;
}

int fbgd_cpu_omp(int n, int d, const float* X, const float* y, float* beta, float eta, int max_iters, float tol) {
    std::vector<float> y_pred(n), residual(n), grad(d);
    float g0_norm = -1.0;
    int iter = 0;
    for (iter = 0; iter < max_iters; ++iter) {
        matvec_cpu_omp(n, d, X, beta, y_pred.data());
        #pragma omp parallel for
        for(int i=0; i<n; ++i) residual[i] = y_pred[i] - y[i];
        matvec_trans_cpu_omp(n, d, X, residual.data(), grad.data());
        float g_norm = 0.0f;
        #pragma omp parallel for reduction(+:g_norm)
        for(int i=0; i<d; ++i) g_norm += grad[i] * grad[i];
        g_norm = sqrtf(g_norm);
        if (iter == 0) g0_norm = g_norm;
        if (g0_norm > 1e-9 && (g_norm / g0_norm < tol)) break;
        saxpy_cpu_omp(d, -eta, grad.data(), beta);
    }
    return iter;
}

int fbgd_gpu(int n, int d, const float* X_gpu, const float* y_gpu, float* beta_gpu, float eta, int max_iters, float tol, std::vector<float>& history,
             float* y_pred_gpu, float* residual_gpu, float* grad_gpu, float* partial_sums_gpu, float* result_gpu) {
    int matvec_grid_size = (n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    int reduce_grid_size = (d + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    float g0_norm = -1.0;
    int iter = 0;
    for (iter = 0; iter < max_iters; ++iter) {
        matvec_gpu<<<matvec_grid_size, THREADS_PER_BLOCK>>>(n, d, X_gpu, beta_gpu, y_pred_gpu);
        calculate_residual_gpu<<<matvec_grid_size, THREADS_PER_BLOCK>>>(n, y_pred_gpu, y_gpu, residual_gpu);
        matvec_trans_gpu<<<d, THREADS_PER_BLOCK>>>(n, d, X_gpu, residual_gpu, grad_gpu);
        reduce_l2_norm_gpu<<<reduce_grid_size, THREADS_PER_BLOCK>>>(d, grad_gpu, partial_sums_gpu);
        finalize_reduction_gpu<<<1, THREADS_PER_BLOCK>>>(reduce_grid_size, partial_sums_gpu, result_gpu);
        
        float g_norm;
        cudaMemcpy(&g_norm, result_gpu, sizeof(float), cudaMemcpyDeviceToHost);
        
        if (iter == 0) g0_norm = g_norm;
        history.push_back(g_norm);
        if (g0_norm > 1e-9 && (g_norm / g0_norm < tol)) break;
        saxpy_gpu<<<(d + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK>>>(d, -eta, grad_gpu, beta_gpu);
    }
    return iter;
}

int main() {
    const uint32_t seed = 101;
    const int D = 16;
    const int N_vals[] = {30000, 300000, 3000000};
    const int num_sizes = sizeof(N_vals) / sizeof(N_vals[0]);
    const int N_max = N_vals[num_sizes - 1];

    const float eta = 1e-7;
    const int max_iters = 1000;
    const float stop_tol = 1e-4;
    const int warmups = 3;
    const int trials = 10;
    
    omp_set_num_threads(OMP_THREADS);
    printf("Settings: D=%d, eta=%.2e, max_iters=%d, tol=%.2e, OMP_THREADS=%d\n", D, eta, max_iters, stop_tol, OMP_THREADS);
    
    FILE* csv = fopen("data/part1_results.csv", "w");
    fprintf(csv, "N,D,impl,capped,mean_ms,std_ms,iters\n");
    
    FILE* conv_csv = fopen("data/part1_convergence.csv", "w");
    fprintf(conv_csv, "N,D,iter,grad_norm\n");

    printf("\nGenerating one large dataset for N_max = %d...\n", N_max);
    std::vector<float> X_max(N_max * D), y_max(N_max), beta_true(D);
    generate_data(N_max, D, X_max.data(), y_max.data(), beta_true.data(), seed);

    {
        printf("Generating convergence data for N = %d...\n", N_max);
        std::vector<float> beta_conv(D, 0.0f);
        std::vector<float> history;
        fbgd_cpu_serial(N_max, D, X_max.data(), y_max.data(), beta_conv.data(), eta, max_iters, stop_tol, history);
        for(size_t i=0; i<history.size(); ++i) {
            fprintf(conv_csv, "%d,%d,%zu,%.6e\n", N_max, D, i, history[i]);
        }
    }

    for (int s = 0; s < num_sizes; ++s) {
        int N = N_vals[s];
        printf("\nProcessing N = %d, D = %d\n", N, D);

        std::vector<float> X_cpu(X_max.begin(), X_max.begin() + N * D);
        std::vector<float> y_cpu(y_max.begin(), y_max.begin() + N);
        std::vector<float> beta_start(D, 0.0f);

        float *X_gpu, *y_gpu, *beta_gpu, *y_pred_gpu, *residual_gpu, *grad_gpu, *partial_sums_gpu, *result_gpu;
        cudaMalloc(&X_gpu, N * D * sizeof(float));
        cudaMalloc(&y_gpu, N * sizeof(float));
        cudaMalloc(&beta_gpu, D * sizeof(float));
        cudaMalloc(&y_pred_gpu, N * sizeof(float));
        cudaMalloc(&residual_gpu, N * sizeof(float));
        cudaMalloc(&grad_gpu, D * sizeof(float));
        cudaMalloc(&partial_sums_gpu, ((D + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK) * sizeof(float));
        cudaMalloc(&result_gpu, sizeof(float));

        cudaEvent_t e2e_start, e2e_stop, kernel_start, kernel_stop;
        cudaEventCreate(&e2e_start);
        cudaEventCreate(&e2e_stop);
        cudaEventCreate(&kernel_start);
        cudaEventCreate(&kernel_stop);

        printf("  GPU End-to-End & Kernel-Only...\n");
        std::vector<double> gpu_e2e_times, gpu_kernel_times;
        int gpu_iters = 0;
        
        for (int t = 0; t < warmups + trials; ++t) {
            cudaEventRecord(e2e_start);
            cudaMemcpy(X_gpu, X_cpu.data(), N * D * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(y_gpu, y_cpu.data(), N * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(beta_gpu, beta_start.data(), D * sizeof(float), cudaMemcpyHostToDevice);
            
            cudaEventRecord(kernel_start);
            std::vector<float> history;
            gpu_iters = fbgd_gpu(N, D, X_gpu, y_gpu, beta_gpu, eta, max_iters, stop_tol, history, y_pred_gpu, residual_gpu, grad_gpu, partial_sums_gpu, result_gpu);
            cudaEventRecord(kernel_stop);
            
            std::vector<float> beta_final(D);
            cudaMemcpy(beta_final.data(), beta_gpu, D * sizeof(float), cudaMemcpyDeviceToHost);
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
        double gpu_e2e_mean = std::accumulate(gpu_e2e_times.begin(), gpu_e2e_times.end(), 0.0) / trials;
        double gpu_kernel_mean = std::accumulate(gpu_kernel_times.begin(), gpu_kernel_times.end(), 0.0) / trials;
        double e2e_sq_sum = std::inner_product(gpu_e2e_times.begin(), gpu_e2e_times.end(), gpu_e2e_times.begin(), 0.0);
        double kernel_sq_sum = std::inner_product(gpu_kernel_times.begin(), gpu_kernel_times.end(), gpu_kernel_times.begin(), 0.0);
        double gpu_e2e_std = std::sqrt(e2e_sq_sum / trials - gpu_e2e_mean * gpu_e2e_mean);
        double gpu_kernel_std = std::sqrt(kernel_sq_sum / trials - gpu_kernel_mean * gpu_kernel_mean);
        fprintf(csv, "%d,%d,GPU_E2E,0,%.4f,%.4f,%d\n", N, D, gpu_e2e_mean, gpu_e2e_std, gpu_iters);
        fprintf(csv, "%d,%d,GPU_Kernel,0,%.4f,%.4f,%d\n", N, D, gpu_kernel_mean, gpu_kernel_std, gpu_iters);

        printf("  CPU Serial...\n");
        int cpu_capped = 0;
        int cpu_iters = 0;
        double cpu_mean = 0.0, cpu_std = 0.0;
        const double cap_ms = 60000.0;
        printf("    (Serial cap: %.0f ms / 60 s)\n", cap_ms);

        std::vector<double> cpu_times;
        for (int t = 0; t < warmups + trials; ++t) {
            std::vector<float> beta_cpu = beta_start;
            std::vector<float> history;
            auto ts = std::chrono::steady_clock::now();
            cpu_iters = fbgd_cpu_serial(N, D, X_cpu.data(), y_cpu.data(), beta_cpu.data(), eta, max_iters, stop_tol, history);
            auto te = std::chrono::steady_clock::now();
            double dt_ms = std::chrono::duration<double, std::milli>(te - ts).count();
            
            if (t >= warmups) cpu_times.push_back(dt_ms);
            
            if (dt_ms > cap_ms) {
                cpu_capped = 1;
                break;
            }
        }

        if (cpu_capped) {
            fprintf(csv, "%d,%d,CPU_Serial,1,capped,capped,%d\n", N, D, cpu_iters);
        } else if (cpu_times.size() == trials) {
            cpu_mean = std::accumulate(cpu_times.begin(), cpu_times.end(), 0.0) / trials;
            double sq_sum = std::inner_product(cpu_times.begin(), cpu_times.end(), cpu_times.begin(), 0.0);
            cpu_std = std::sqrt(sq_sum / trials - cpu_mean * cpu_mean);
            fprintf(csv, "%d,%d,CPU_Serial,0,%.4f,%.4f,%d\n", N, D, cpu_mean, cpu_std, cpu_iters);
        } else {
            fprintf(csv, "%d,%d,CPU_Serial,1,incomplete,incomplete,%d\n", N, D, cpu_iters);
        }

        printf("  CPU OpenMP\n");
        int omp_iters = 0;
        double omp_mean = 0.0, omp_std = 0.0;
        std::vector<double> omp_times;
        for (int t = 0; t < warmups + trials; ++t) {
            std::vector<float> beta_cpu = beta_start;
            auto ts = std::chrono::steady_clock::now();
            omp_iters = fbgd_cpu_omp(N, D, X_cpu.data(), y_cpu.data(), beta_cpu.data(), eta, max_iters, stop_tol);
            auto te = std::chrono::steady_clock::now();
            if (t >= warmups) omp_times.push_back(std::chrono::duration<double, std::milli>(te - ts).count());
        }
        omp_mean = std::accumulate(omp_times.begin(), omp_times.end(), 0.0) / trials;
        double sq_sum = std::inner_product(omp_times.begin(), omp_times.end(), omp_times.begin(), 0.0);
        omp_std = std::sqrt(sq_sum / trials - omp_mean * omp_mean);
        fprintf(csv, "%d,%d,CPU_OpenMP,0,%.4f,%.4f,%d\n", N, D, omp_mean, omp_std, omp_iters);
        
        cudaFree(X_gpu);
        cudaFree(y_gpu);
        cudaFree(beta_gpu);
        cudaFree(y_pred_gpu);
        cudaFree(residual_gpu);
        cudaFree(grad_gpu);
        cudaFree(partial_sums_gpu);
        cudaFree(result_gpu);
        cudaEventDestroy(e2e_start);
        cudaEventDestroy(e2e_stop);
        cudaEventDestroy(kernel_start);
        cudaEventDestroy(kernel_stop);
    }

    fclose(csv);
    fclose(conv_csv);
    printf("\nResults written to data/part1_results.csv and data/part1_convergence.csv\n");
    return 0;
}