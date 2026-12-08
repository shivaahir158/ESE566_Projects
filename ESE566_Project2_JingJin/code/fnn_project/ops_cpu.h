// ops_cpu.h - CPU reference implementation of every network operation.
//
// Used (1) as the backend of the CPU build (baseline for GPU speedup), and
// (2) as the reference that the GPU kernels are checked against in selftest.
// "Device" memory is ordinary host memory here. Loops use OpenMP when enabled.
#pragma once
#include "common.h"

enum { EPI_NONE = 0, EPI_BIAS = 1, EPI_BIAS_ACT = 2 };

namespace cpu {

template <class T> T *dalloc(size_t n, const char *what) {
    T *p = (T *)malloc(std::max<size_t>(n, 1) * sizeof(T));
    if (!p) alloc_failed(n * sizeof(T), what);
    return p;
}
template <class T> void dfree(T *p) { free(p); }
template <class T> void h2d(T *d, const T *h, size_t n) { memcpy(d, h, n * sizeof(T)); }
template <class T> void d2h(T *h, const T *d, size_t n) { memcpy(h, d, n * sizeof(T)); }
template <class T> void dzero(T *d, size_t n) { memset(d, 0, n * sizeof(T)); }
static inline void dsync() {}

static inline real act_f(real v, int act) {
    if (act == ACT_RELU) return v > 0 ? v : 0;
    if (act == ACT_SIGMOID) return (real)(1 / (1 + exp(-(double)v)));
    return (real)tanh((double)v);
}
// Derivative written in terms of the activation output a = act(z).
static inline real act_d(real a, int act) {
    if (act == ACT_RELU) return a > 0 ? 1 : 0;
    if (act == ACT_SIGMOID) return a * (1 - a);
    return 1 - a * a;
}

// C(MxN) = op(A)(MxK) * op(B)(KxN).  ta: A is stored KxM.  tb: B is stored NxK.
// epi: EPI_NONE C = AB; EPI_BIAS C = AB + bias; EPI_BIAS_ACT Aout = act(AB + bias).
static void gemm(bool ta, bool tb, int M, int N, int K, const real *A, int lda, const real *B,
                 int ldb, real *C, int ldc, int epi, const real *bias, real *Aout, int act) {
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; m++) {
        std::vector<double> acc(N, 0.0);
        if (!tb) {
            for (int k = 0; k < K; k++) {
                double a = ta ? A[(size_t)k * lda + m] : A[(size_t)m * lda + k];
                const real *b = B + (size_t)k * ldb;
                for (int n = 0; n < N; n++) acc[n] += a * b[n];
            }
        } else {
            for (int n = 0; n < N; n++) {
                const real *b = B + (size_t)n * ldb;
                double s = 0;
                for (int k = 0; k < K; k++) s += (ta ? A[(size_t)k * lda + m] : A[(size_t)m * lda + k]) * b[k];
                acc[n] = s;
            }
        }
        for (int n = 0; n < N; n++) {
            real v = (real)acc[n];
            if (epi >= EPI_BIAS) v += bias[n];
            if (epi == EPI_BIAS_ACT) Aout[(size_t)m * ldc + n] = act_f(v, act);
            else C[(size_t)m * ldc + n] = v;
        }
    }
}

static void bias_act(const real *Z, const real *b, real *A, half_t *Ah, int M, int N, int act) {
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)M * N; i++) {
        real v = act_f(Z[i] + b[i % N], act);
        A[i] = v;
        if (Ah) Ah[i] = f2h((float)v);
    }
}

static void act_backward(const real *dA, const real *A, real *dZ, half_t *dZh, size_t n, int act) {
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)n; i++) {
        real v = dA[i] * act_d(A[i], act);
        dZ[i] = v;
        if (dZh) dZh[i] = f2h((float)v);
    }
}

// Row-wise softmax + cross-entropy. dZ = scale * (softmax(Z) - onehot(y)) when dZ != null.
// Adds the summed loss and the number of correct argmax predictions to the accumulators.
static void softmax_xent(const real *Z, const int *y, real *dZ, int M, int C, real scale,
                         real *loss_acc, int *correct_acc, int *pred) {
    double loss = 0;
    long correct = 0;
    #pragma omp parallel for reduction(+ : loss, correct) schedule(static)
    for (int m = 0; m < M; m++) {
        const real *z = Z + (size_t)m * C;
        double mx = z[0];
        int arg = 0;
        for (int c = 1; c < C; c++)
            if (z[c] > mx) { mx = z[c]; arg = c; }
        double s = 0;
        for (int c = 0; c < C; c++) s += exp(z[c] - mx);
        if (y) {
            loss += log(s) + mx - z[y[m]];
            correct += (arg == y[m]);
        }
        if (pred) pred[m] = arg;
        if (dZ)
            for (int c = 0; c < C; c++)
                dZ[(size_t)m * C + c] = (real)(scale * (exp(z[c] - mx) / s - (y && c == y[m] ? 1.0 : 0.0)));
    }
    if (loss_acc) *loss_acc += (real)loss;
    if (correct_acc) *correct_acc += (int)correct;
}

static void colsum(const real *dZ, real *db, int M, int N) {
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; n++) {
        double s = 0;
        for (int m = 0; m < M; m++) s += dZ[(size_t)m * N + n];
        db[n] = (real)s;
    }
}

// v = mu v + (gscale g + wd w);  w -= lr v
static void sgd(real *W, const real *dW, real *V, size_t n, real lr, real mu, real wd, real gscale) {
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)n; i++) {
        real v = mu * V[i] + gscale * dW[i] + wd * W[i];
        V[i] = v;
        W[i] -= lr * v;
    }
}

static void gather(const real *X, const int *idx, real *Xb, int M, int D) {
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; m++) memcpy(Xb + (size_t)m * D, X + (size_t)idx[m] * D, D * sizeof(real));
}
static void gather_labels(const int *y, const int *idx, int *yb, int M) {
    for (int m = 0; m < M; m++) yb[m] = y[idx[m]];
}
static void to_half(const real *x, half_t *h, size_t n, real scale) {
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)n; i++) h[i] = f2h((float)(x[i] * scale));
}

#ifndef USE_DOUBLE
// FP16 inputs, FP32 accumulation (what the Tensor Core path computes).
static void gemm_half(bool ta, bool tb, int M, int N, int K, const half_t *A, int lda,
                      const half_t *B, int ldb, float *C, int ldc) {
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            float s = 0;
            for (int k = 0; k < K; k++) {
                float a = h2f(ta ? A[(size_t)k * lda + m] : A[(size_t)m * lda + k]);
                float b = h2f(tb ? B[(size_t)n * ldb + k] : B[(size_t)k * ldb + n]);
                s += a * b;
            }
            C[(size_t)m * ldc + n] = s;
        }
}

static inline int8_t sat8(float v) {
    long q = lrintf(v);
    return (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
}

// x (M x K, row stride K) -> q (M x Kp, zero padded), q = round(x * inv_s)
static void quantize(const float *x, int8_t *q, int M, int K, int Kp, float inv_s) {
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; m++)
        for (int k = 0; k < Kp; k++) q[(size_t)m * Kp + k] = k < K ? sat8(x[(size_t)m * K + k] * inv_s) : 0;
}

// int8 GEMM with int32 accumulation: acc = A (M x Kp) . Bt (N x Kp)^T.
// v = acc * sa * sw[n] + bias[n].  mode 0: out_f = v.  mode 1: out_q = round(relu(v) * inv_s_next).
static void gemm_int8(int M, int N, int Kp, const int8_t *A, const int8_t *Bt, const float *sw,
                      float sa, const float *bias, int mode, float inv_s_next, float *out_f,
                      int8_t *out_q, int ldq) {
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            int acc = 0;
            for (int k = 0; k < Kp; k++) acc += (int)A[(size_t)m * Kp + k] * (int)Bt[(size_t)n * Kp + k];
            float v = fmaf((float)acc, sa * sw[n], bias[n]);   // same rounding as the GPU's fmaf
            if (mode == 0) out_f[(size_t)m * N + n] = v;
            else out_q[(size_t)m * ldq + n] = sat8((v > 0 ? v : 0) * inv_s_next);
        }
}
#endif

} // namespace cpu
