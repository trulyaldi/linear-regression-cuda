#include <cmath>
#include <omp.h>

// --- Serial Implementations ---

void saxpy_cpu(int n, float a, const float* x, float* y) {
  for (int i = 0; i < n; ++i) {
    y[i] = a * x[i] + y[i];
  }
}

float dot_cpu(int n, const float* x, const float* y) {
  float s = 0.0f;
  for (int i = 0; i < n; ++i) {
    s += x[i] * y[i];
  }
  return s;
}

void matvec_cpu(int n, int d, const float* X, const float* b, float* y) {
  for (int i = 0; i < n; ++i) {
    y[i] = dot_cpu(d, &X[i * d], b);
  }
}

void matvec_trans_cpu(int n, int d, const float* X, const float* b, float* y) {
  for (int j = 0; j < d; ++j) {
    y[j] = 0.0f;
    for (int i = 0; i < n; ++i) {
      y[j] += X[i * d + j] * b[i];
    }
  }
}



void matvec_cpu_omp(int n, int d, const float* X, const float* b, float* y) {
  #pragma omp parallel for
  for (int i = 0; i < n; ++i) {
    float sum = 0.0f;
    for (int j = 0; j < d; ++j) {
        sum += X[i * d + j] * b[j];
    }
    y[i] = sum;
  }
}

void matvec_trans_cpu_omp(int n, int d, const float* X, const float* b, float* y) {
  #pragma omp parallel for
  for (int j = 0; j < d; ++j) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
      sum += X[i * d + j] * b[i];
    }
    y[j] = sum;
  }
}

void saxpy_cpu_omp(int n, float a, const float* x, float* y) {
  #pragma omp parallel for
  for (int i = 0; i < n; ++i) {
    y[i] = a * x[i] + y[i];
  }
}