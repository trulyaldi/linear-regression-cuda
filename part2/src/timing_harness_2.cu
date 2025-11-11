#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <numeric>
#include <libgen.h>
#include <unistd.h>

void matvec_cpu(int n, int d, const float* X, const float* b, float* y);
void matvec_trans_cpu(int n, int d, const float* X, const float* b, float* y);
void saxpy_cpu(int n, float a, const float* x, float* y);

__global__ void matvec_gpu(int n, int d, const float* X, const float* b, float* y);
__global__ void matvec_trans_gpu(int n, int d, const float* X, const float* b, float* y);
__global__ void calculate_residual_gpu(int n, const float* y_pred, const float* y_true, float* r);
__global__ void saxpy_gpu(int n, float a, const float* x, float* y);
__global__ void reduce_l2_norm_gpu(int n, const float* x, float* partial_sums);
__global__ void finalize_reduction_gpu(int num_blocks, float* partial_sums, float* result);

constexpr int THREADS_PER_BLOCK = 256;

bool load_csv_2d(const char* filename, int& n, int& d, std::vector<float>& data) {
    FILE* file = fopen(filename, "r");
    if (!file) {
        printf("Error: cannot open %s\n", filename);
        return false;
    }

    char line[4096];
    n = 0;
    d = 0;

    if (fgets(line, sizeof(line), file)) {
        int count = 0;
        for (char* p = line; *p; ++p) {
            if (*p == ',') ++count;
        }
        d = count + 1;
    }

    while (fgets(line, sizeof(line), file)) {
        float row_values[64];
        int parsed = 0;
        char* token = strtok(line, ",");
        while (token && parsed < d) {
            row_values[parsed] = atof(token);
            token = strtok(nullptr, ",");
            ++parsed;
        }
        if (parsed == d) {
            for (int j = 0; j < d; ++j) data.push_back(row_values[j]);
            ++n;
        }
    }
    fclose(file);
    return true;
}

bool load_csv_1d(const char* filename, int& n, std::vector<float>& data) {
    FILE* file = fopen(filename, "r");
    if (!file) {
        printf("Error: cannot open %s\n", filename);
        return false;
    }

    char line[4096];
    n = 0;

    if (fgets(line, sizeof(line), file)) { }

    while (fgets(line, sizeof(line), file)) {
        float val = atof(line);
        data.push_back(val);
        ++n;
    }
    fclose(file);
    return true;
}

int fbgd_cpu_serial(int n, int d, const float* X, const float* y, float* beta, float eta, int max_iters, float tol) {
    std::vector<float> y_pred(n), residual(n), grad(d);
    float g0_norm = -1.0;
    int iter = 0;
    for (iter = 0; iter < max_iters; ++iter) {
        matvec_cpu(n, d, X, beta, y_pred.data());
        for (int i = 0; i < n; ++i) residual[i] = y_pred[i] - y[i];
        matvec_trans_cpu(n, d, X, residual.data(), grad.data());
        float g_norm = 0.0f;
        for (int i = 0; i < d; ++i) g_norm += grad[i] * grad[i];
        g_norm = sqrtf(g_norm);
        if (iter == 0) g0_norm = g_norm;
        if (g0_norm > 1e-9 && (g_norm / g0_norm < tol)) break;
        saxpy_cpu(d, -eta, grad.data(), beta);
    }
    return iter;
}

int fbgd_gpu(int n, int d, const float* X_gpu, const float* y_gpu, float* beta_gpu, float eta, int max_iters, float tol,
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
        if (g0_norm > 1e-9 && (g_norm / g0_norm < tol)) break;
        saxpy_gpu<<<(d + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK>>>(d, -eta, grad_gpu, beta_gpu);
    }
    return iter;
}

float compute_mse(int n, int d, const float* X, const float* beta, const float* y) {
    std::vector<float> y_pred(n);
    matvec_cpu(n, d, X, beta, y_pred.data());
    float mse = 0.0f;
    for (int i = 0; i < n; ++i) {
        float err = y_pred[i] - y[i];
        mse += err * err;
    }
    return mse / n;
}

float compute_residual_norm(int n, int d, const float* X, const float* beta, const float* y) {
    std::vector<float> y_pred(n);
    matvec_cpu(n, d, X, beta, y_pred.data());
    float norm = 0.0f;
    for (int i = 0; i < n; ++i) {
        float err = y_pred[i] - y[i];
        norm += err * err;
    }
    return sqrtf(norm);
}

float compute_r2(int n, const float* y_pred, const float* y) {
    float y_mean = 0.0f;
    for (int i = 0; i < n; ++i) y_mean += y[i];
    y_mean /= n;
    
    float ss_res = 0.0f;
    float ss_tot = 0.0f;
    for (int i = 0; i < n; ++i) {
        float err = y_pred[i] - y[i];
        ss_res += err * err;
        float diff = y[i] - y_mean;
        ss_tot += diff * diff;
    }
    
    if (ss_tot < 1e-9) return 0.0f;
    return 1.0f - (ss_res / ss_tot);
}

float compute_r2_from_beta(int n, int d, const float* X, const float* beta, const float* y) {
    std::vector<float> y_pred(n);
    matvec_cpu(n, d, X, beta, y_pred.data());
    return compute_r2(n, y_pred.data(), y);
}

int main() {
    char cwd[1024];
    if (getcwd(cwd, sizeof(cwd)) == nullptr) {
        printf("Error: cannot get current working directory\n");
        return 1;
    }
    printf("Working directory: %s\n", cwd);

    const float eta = 1e-7;
    const int max_iters = 1000;
    const float stop_tol = 1e-4;

    printf("Part 2: Real-Data Application (WHO Life Expectancy)\n");
    printf("Loading dataset...\n");

    std::vector<float> X_train_data, X_test_data, y_train_data, y_test_data;
    int N_train, D_train, N_test, D_test;
    
    if (!load_csv_2d("data/X_train.csv", N_train, D_train, X_train_data)) return 1;
    if (!load_csv_2d("data/X_test.csv", N_test, D_test, X_test_data)) return 1;
    if (!load_csv_1d("data/y_train.csv", N_train, y_train_data)) return 1;
    if (!load_csv_1d("data/y_test.csv", N_test, y_test_data)) return 1;

    int D = D_train;
    std::vector<float> X_train(X_train_data.begin(), X_train_data.begin() + N_train * D);
    std::vector<float> y_train(y_train_data.begin(), y_train_data.begin() + N_train);
    std::vector<float> X_test(X_test_data.begin(), X_test_data.begin() + N_test * D);
    std::vector<float> y_test(y_test_data.begin(), y_test_data.begin() + N_test);

    printf("Dataset: N_train=%d, N_test=%d, D=%d\n", N_train, N_test, D);
    printf("Settings: eta=%.2e, max_iters=%d, tol=%.2e\n\n", eta, max_iters, stop_tol);

    std::vector<float> beta_start(D, 0.0f);

    printf("CPU Serial...\n");
    std::vector<float> beta_cpu = beta_start;
    auto ts_cpu = std::chrono::steady_clock::now();
    int iters_cpu = fbgd_cpu_serial(N_train, D, X_train.data(), y_train.data(), beta_cpu.data(), eta, max_iters, stop_tol);
    auto te_cpu = std::chrono::steady_clock::now();
    double time_cpu_ms = std::chrono::duration<double, std::milli>(te_cpu - ts_cpu).count();
    float mse_train_cpu = compute_mse(N_train, D, X_train.data(), beta_cpu.data(), y_train.data());
    float mse_test_cpu = compute_mse(N_test, D, X_test.data(), beta_cpu.data(), y_test.data());
    float r2_train_cpu = compute_r2_from_beta(N_train, D, X_train.data(), beta_cpu.data(), y_train.data());
    float r2_test_cpu = compute_r2_from_beta(N_test, D, X_test.data(), beta_cpu.data(), y_test.data());
    float residual_norm_cpu = compute_residual_norm(N_train, D, X_train.data(), beta_cpu.data(), y_train.data());
    float residual_norm_test_cpu = compute_residual_norm(N_test, D, X_test.data(), beta_cpu.data(), y_test.data());

    printf("  Time: %.2f ms, Iterations: %d\n", time_cpu_ms, iters_cpu);
    printf("  Train MSE: %.6e, Test MSE: %.6e\n", mse_train_cpu, mse_test_cpu);
    printf("  Train R2: %.6f, Test R2: %.6f\n", r2_train_cpu, r2_test_cpu);
    printf("  Train Residual norm: %.6e, Test Residual norm: %.6e\n\n", residual_norm_cpu, residual_norm_test_cpu);

    float *X_gpu, *y_gpu, *beta_gpu, *y_pred_gpu, *residual_gpu, *grad_gpu, *partial_sums_gpu, *result_gpu;
    cudaMalloc(&X_gpu, N_train * D * sizeof(float));
    cudaMalloc(&y_gpu, N_train * sizeof(float));
    cudaMalloc(&beta_gpu, D * sizeof(float));
    cudaMalloc(&y_pred_gpu, N_train * sizeof(float));
    cudaMalloc(&residual_gpu, N_train * sizeof(float));
    cudaMalloc(&grad_gpu, D * sizeof(float));
    cudaMalloc(&partial_sums_gpu, ((D + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK) * sizeof(float));
    cudaMalloc(&result_gpu, sizeof(float));

    cudaEvent_t e2e_start, e2e_stop, kernel_start, kernel_stop;
    cudaEventCreate(&e2e_start);
    cudaEventCreate(&e2e_stop);
    cudaEventCreate(&kernel_start);
    cudaEventCreate(&kernel_stop);

    printf("GPU End-to-End & Kernel-Only...\n");
    cudaEventRecord(e2e_start);
    cudaMemcpy(X_gpu, X_train.data(), N_train * D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(y_gpu, y_train.data(), N_train * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(beta_gpu, beta_start.data(), D * sizeof(float), cudaMemcpyHostToDevice);

    cudaEventRecord(kernel_start);
    int iters_gpu = fbgd_gpu(N_train, D, X_gpu, y_gpu, beta_gpu, eta, max_iters, stop_tol, y_pred_gpu, residual_gpu, grad_gpu, partial_sums_gpu, result_gpu);
    cudaEventRecord(kernel_stop);

    std::vector<float> beta_final(D);
    cudaMemcpy(beta_final.data(), beta_gpu, D * sizeof(float), cudaMemcpyDeviceToHost);
    cudaEventRecord(e2e_stop);
    cudaEventSynchronize(e2e_stop);

    float e2e_ms, kernel_ms;
    cudaEventElapsedTime(&e2e_ms, e2e_start, e2e_stop);
    cudaEventElapsedTime(&kernel_ms, kernel_start, kernel_stop);

    float mse_train_gpu = compute_mse(N_train, D, X_train.data(), beta_final.data(), y_train.data());
    float mse_test_gpu = compute_mse(N_test, D, X_test.data(), beta_final.data(), y_test.data());
    float r2_train_gpu = compute_r2_from_beta(N_train, D, X_train.data(), beta_final.data(), y_train.data());
    float r2_test_gpu = compute_r2_from_beta(N_test, D, X_test.data(), beta_final.data(), y_test.data());
    float residual_norm_gpu = compute_residual_norm(N_train, D, X_train.data(), beta_final.data(), y_train.data());
    float residual_norm_test_gpu = compute_residual_norm(N_test, D, X_test.data(), beta_final.data(), y_test.data());

    printf("  End-to-End: %.2f ms\n", e2e_ms);
    printf("  Kernel-Only: %.2f ms, Iterations: %d\n", kernel_ms, iters_gpu);
    printf("  Train MSE: %.6e, Test MSE: %.6e\n", mse_train_gpu, mse_test_gpu);
    printf("  Train R2: %.6f, Test R2: %.6f\n", r2_train_gpu, r2_test_gpu);
    printf("  Train Residual norm: %.6e, Test Residual norm: %.6e\n\n", residual_norm_gpu, residual_norm_test_gpu);

    FILE* results = fopen("data/part2_results.txt", "w");
    fprintf(results, "WHO Life Expectancy Dataset\n");
    fprintf(results, "N_train=%d, N_test=%d, D=%d\n\n", N_train, N_test, D);
    fprintf(results, "Settings: eta=%.2e, max_iters=%d, tol=%.2e\n\n", eta, max_iters, stop_tol);
    fprintf(results, "Implementation,Time (ms),Iterations,Train MSE,Test MSE,Train R2,Test R2,Train Residual Norm,Test Residual Norm\n");
    fprintf(results, "CPU Serial,%.2f,%d,%.6e,%.6e,%.6f,%.6f,%.6e,%.6e\n", time_cpu_ms, iters_cpu, mse_train_cpu, mse_test_cpu, r2_train_cpu, r2_test_cpu, residual_norm_cpu, residual_norm_test_cpu);
    fprintf(results, "GPU End-to-End,%.2f,%d,%.6e,%.6e,%.6f,%.6f,%.6e,%.6e\n", e2e_ms, iters_gpu, mse_train_gpu, mse_test_gpu, r2_train_gpu, r2_test_gpu, residual_norm_gpu, residual_norm_test_gpu);
    fprintf(results, "GPU Kernel-Only,%.2f,%d,%.6e,%.6e,%.6f,%.6f,%.6e,%.6e\n", kernel_ms, iters_gpu, mse_train_gpu, mse_test_gpu, r2_train_gpu, r2_test_gpu, residual_norm_gpu, residual_norm_test_gpu);
    fclose(results);

    printf("Results written to data/part2_results.txt\n");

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

    return 0;
}