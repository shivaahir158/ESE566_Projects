// matmul_half.cu - execution time vs precision for matrix multiplication.
//
// Requirement: "Study the tradeoff between the execution time and the accuracy
// (precision) of the matrix operations."  (FP64 and FP32 are covered by
// matmul_double / matmul via precision_study.py; this file adds 16-bit formats.)
//
// All kernels compute C = A * B from the SAME float inputs (values in [-0.5, 0.5]).
// 16-bit variants receive inputs rounded to FP16 on the host.
//
//   fp32           16x16 tiled, unrolled (the report baseline), float in / float accumulate
//   fp16_acc32     16x16 tiled, half in shared memory, products and sums in float
//   fp16_acc16     16x32 tile, half2 arithmetic (__hfma2: two FMAs per instruction),
//                  half accumulate - fastest CUDA-core option, least accurate
//   wmma_fp16      Tensor Cores via nvcuda::wmma, 16x16x16 fragments, half in,
//                  float accumulate. Each warp owns a 32x32 block of C (2x2 fragments).
//                  N is padded with zeros to a multiple of 64 for this kernel.
//
// Errors are reported against a double-precision dot product of the ORIGINAL float
// inputs, over 1024 sampled entries, so they include input rounding to FP16.
// "input_err" is the error of an exact (double) product of the FP16-rounded inputs,
// i.e. what is lost only by storing the inputs in FP16.
// Memory per matrix: 4 bytes (fp32) vs 2 bytes (fp16) per entry.
//
// Usage: ./matmul_half [N ...]     default: 1024 2048 4096

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

#ifndef REPEATS
#define REPEATS 3
#endif

#define CUDA_CHECK(call)                                        \
    do {                                                        \
        cudaError_t err = (call);                                \
        if (err != cudaSuccess) {                               \
            fprintf(stderr, "CUDA error at line %d: %s\n",       \
                    __LINE__, cudaGetErrorString(err));          \
            exit(EXIT_FAILURE);                                 \
        }                                                       \
    } while (0)

#define T 16

__global__ void mm_fp32(const float *A, const float *B, float *C, int N) {
    int tx = threadIdx.x, ty = threadIdx.y;
    int col = blockIdx.x * T + tx, row = blockIdx.y * T + ty;
    __shared__ float sA[T][T], sB[T][T];
    float sum = 0.0f;
    for (int t = 0; t < (N + T - 1) / T; t++) {
        int ac = t * T + tx, br = t * T + ty;
        sA[ty][tx] = (row < N && ac < N) ? A[(size_t)row * N + ac] : 0.0f;
        sB[ty][tx] = (br < N && col < N) ? B[(size_t)br * N + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < T; k++) sum += sA[ty][k] * sB[k][tx];
        __syncthreads();
    }
    if (row < N && col < N) C[(size_t)row * N + col] = sum;
}

__global__ void mm_fp16_acc32(const __half *A, const __half *B, float *C, int N) {
    int tx = threadIdx.x, ty = threadIdx.y;
    int col = blockIdx.x * T + tx, row = blockIdx.y * T + ty;
    __shared__ __half sA[T][T], sB[T][T];
    float sum = 0.0f;
    const __half zero = __float2half(0.0f);
    for (int t = 0; t < (N + T - 1) / T; t++) {
        int ac = t * T + tx, br = t * T + ty;
        sA[ty][tx] = (row < N && ac < N) ? A[(size_t)row * N + ac] : zero;
        sB[ty][tx] = (br < N && col < N) ? B[(size_t)br * N + col] : zero;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < T; k++) sum += __half2float(sA[ty][k]) * __half2float(sB[k][tx]);
        __syncthreads();
    }
    if (row < N && col < N) C[(size_t)row * N + col] = sum;
}

// Block 16x16 threads computes a 16-row x 32-column tile; thread owns columns 2tx, 2tx+1.
__global__ void mm_fp16_acc16(const __half *A, const __half *B, __half *C, int N) {
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * T + ty;
    int col = blockIdx.x * (2 * T) + 2 * tx;
    __shared__ __half sA[T][T];
    __shared__ __half2 sB[T][T];
    __half2 sum = __float2half2_rn(0.0f);
    const __half zero = __float2half(0.0f);
    for (int t = 0; t < (N + T - 1) / T; t++) {
        int ac = t * T + tx, br = t * T + ty;
        sA[ty][tx] = (row < N && ac < N) ? A[(size_t)row * N + ac] : zero;
        __half b0 = (br < N && col < N) ? B[(size_t)br * N + col] : zero;
        __half b1 = (br < N && col + 1 < N) ? B[(size_t)br * N + col + 1] : zero;
        sB[ty][tx] = __halves2half2(b0, b1);
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < T; k++) sum = __hfma2(__half2half2(sA[ty][k]), sB[k][tx], sum);
        __syncthreads();
    }
    if (row < N && col < N) C[(size_t)row * N + col] = __low2half(sum);
    if (row < N && col + 1 < N) C[(size_t)row * N + col + 1] = __high2half(sum);
}

// Tensor cores. Block = 4 warps (2x2), block tile 64x64, warp tile 32x32 = 2x2 fragments.
// Requires Np % 64 == 0 (the host pads with zeros).
using namespace nvcuda;
__global__ void mm_wmma(const __half *A, const __half *B, float *C, int Np) {
    int warp = threadIdx.x / 32;
    int wr = warp / 2, wc = warp % 2;
    int row0 = blockIdx.y * 64 + wr * 32;
    int col0 = blockIdx.x * 64 + wc * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.0f);
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb[2];
    for (int k = 0; k < Np; k += 16) {
        #pragma unroll
        for (int i = 0; i < 2; i++)
            wmma::load_matrix_sync(fa[i], A + (size_t)(row0 + 16 * i) * Np + k, Np);
        #pragma unroll
        for (int j = 0; j < 2; j++)
            wmma::load_matrix_sync(fb[j], B + (size_t)k * Np + col0 + 16 * j, Np);
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 2; j++) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
    }
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++)
            wmma::store_matrix_sync(C + (size_t)(row0 + 16 * i) * Np + col0 + 16 * j,
                                    acc[i][j], Np, wmma::mem_row_major);
}

// ---------------------------------------------------------------- host
static int si_[1024], sj_[1024];
static double ref_[1024], ref16_[1024], refmax_;

static void make_reference(const float *A, const float *B, const __half *Ah, const __half *Bh,
                           int N) {
    srand(11);
    refmax_ = 0.0;
    for (int s = 0; s < 1024; s++) {
        int i = rand() % N, j = rand() % N;
        if (s == 0) { i = N - 1; j = N - 1; }
        si_[s] = i; sj_[s] = j;
        double r = 0.0, r16 = 0.0;
        for (int k = 0; k < N; k++) {
            r += (double)A[(size_t)i * N + k] * B[(size_t)k * N + j];
            r16 += (double)__half2float(Ah[(size_t)i * N + k]) * __half2float(Bh[(size_t)k * N + j]);
        }
        ref_[s] = r; ref16_[s] = r16;
        if (fabs(r) > refmax_) refmax_ = fabs(r);
    }
}

// value(s) = C at sample s; ld = row stride of C.
static void errors_f32(const float *C, int ld, double *max_abs, double *max_rel_to_max) {
    double w = 0.0;
    for (int s = 0; s < 1024; s++) {
        double e = fabs((double)C[(size_t)si_[s] * ld + sj_[s]] - ref_[s]);
        if (!(e <= w)) w = e;     // also catches NaN
    }
    *max_abs = w;
    *max_rel_to_max = w / refmax_;
}

static void errors_f16(const __half *C, int ld, double *max_abs, double *max_rel_to_max) {
    double w = 0.0;
    for (int s = 0; s < 1024; s++) {
        double e = fabs((double)__half2float(C[(size_t)si_[s] * ld + sj_[s]]) - ref_[s]);
        if (!(e <= w)) w = e;
    }
    *max_abs = w;
    *max_rel_to_max = w / refmax_;
}

int main(int argc, char **argv) {
    int sizes[16], nsizes = 0;
    if (argc == 1) { sizes[0] = 1024; sizes[1] = 2048; sizes[2] = 4096; nsizes = 3; }
    for (int a = 1; a < argc && nsizes < 16; a++) {
        sizes[nsizes] = atoi(argv[a]);
        if (sizes[nsizes] < 16 || sizes[nsizes] > 46340) {
            fprintf(stderr, "Usage: %s [N ...]\n", argv[0]);
            return EXIT_FAILURE;
        }
        nsizes++;
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("operation=matmul_half device=%s cc=%d.%d\n", prop.name, prop.major, prop.minor);
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    for (int si = 0; si < nsizes; si++) {
        int N = sizes[si];
        int Np = (N + 63) / 64 * 64;
        size_t cnt = (size_t)N * N, cntp = (size_t)Np * Np;
        float *A = (float *)malloc(cnt * 4), *B = (float *)malloc(cnt * 4), *C = (float *)malloc(cntp * 4);
        __half *Ah = (__half *)malloc(cnt * 2), *Bh = (__half *)malloc(cnt * 2);
        __half *Ahp = (__half *)calloc(cntp, 2), *Bhp = (__half *)calloc(cntp, 2);
        __half *Ch = (__half *)malloc(cnt * 2);
        if (!A || !B || !C || !Ah || !Bh || !Ahp || !Bhp || !Ch) {
            fprintf(stderr, "Host allocation failed.\n");
            return EXIT_FAILURE;
        }
        srand(1);
        for (size_t i = 0; i < cnt; i++) {
            A[i] = (float)rand() / RAND_MAX - 0.5f;
            B[i] = (float)rand() / RAND_MAX - 0.5f;
            Ah[i] = __float2half(A[i]);
            Bh[i] = __float2half(B[i]);
        }
        for (int r = 0; r < N; r++) {
            memcpy(Ahp + (size_t)r * Np, Ah + (size_t)r * N, (size_t)N * 2);
            memcpy(Bhp + (size_t)r * Np, Bh + (size_t)r * N, (size_t)N * 2);
        }
        make_reference(A, B, Ah, Bh, N);
        double input_err = 0.0;
        for (int s = 0; s < 1024; s++) {
            double e = fabs(ref16_[s] - ref_[s]);
            if (e > input_err) input_err = e;
        }

        float *dA, *dB, *dC;
        __half *dAh, *dBh, *dCh, *dAhp, *dBhp;
        CUDA_CHECK(cudaMalloc((void **)&dA, cnt * 4));
        CUDA_CHECK(cudaMalloc((void **)&dB, cnt * 4));
        CUDA_CHECK(cudaMalloc((void **)&dC, cntp * 4));
        CUDA_CHECK(cudaMalloc((void **)&dAh, cnt * 2));
        CUDA_CHECK(cudaMalloc((void **)&dBh, cnt * 2));
        CUDA_CHECK(cudaMalloc((void **)&dCh, cnt * 2));
        CUDA_CHECK(cudaMalloc((void **)&dAhp, cntp * 2));
        CUDA_CHECK(cudaMalloc((void **)&dBhp, cntp * 2));
        CUDA_CHECK(cudaMemcpy(dA, A, cnt * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, B, cnt * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dAh, Ah, cnt * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dBh, Bh, cnt * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dAhp, Ahp, cntp * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dBhp, Bhp, cntp * 2, cudaMemcpyHostToDevice));

        const char *names[4] = {"fp32", "fp16_acc32", "fp16_acc16", "wmma_fp16"};
        const int bytes_per[4] = {4, 2, 2, 2};
        for (int k = 0; k < 4; k++) {
            for (int run = -1; run < REPEATS; run++) {
                CUDA_CHECK(cudaEventRecord(e0));
                if (k == 0) {
                    dim3 g((N + T - 1) / T, (N + T - 1) / T);
                    mm_fp32<<<g, dim3(T, T)>>>(dA, dB, dC, N);
                } else if (k == 1) {
                    dim3 g((N + T - 1) / T, (N + T - 1) / T);
                    mm_fp16_acc32<<<g, dim3(T, T)>>>(dAh, dBh, dC, N);
                } else if (k == 2) {
                    dim3 g((N + 2 * T - 1) / (2 * T), (N + T - 1) / T);
                    mm_fp16_acc16<<<g, dim3(T, T)>>>(dAh, dBh, dCh, N);
                } else {
                    dim3 g(Np / 64, Np / 64);
                    mm_wmma<<<g, 128>>>(dAhp, dBhp, dC, Np);
                }
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaEventRecord(e1));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float ms;
                CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                if (run < 0) continue;
                double max_abs = -1.0, rel = -1.0;
                if (run == 0) {
                    if (k == 2) {
                        CUDA_CHECK(cudaMemcpy(Ch, dCh, cnt * 2, cudaMemcpyDeviceToHost));
                        errors_f16(Ch, N, &max_abs, &rel);
                    } else {
                        int ld = (k == 3) ? Np : N;
                        CUDA_CHECK(cudaMemcpy(C, dC, (size_t)ld * ld * 4, cudaMemcpyDeviceToHost));
                        errors_f32(C, ld, &max_abs, &rel);
                    }
                }
                printf("RESULT exp=matmul_half n=%d kernel=%s input_bytes=%d | run=%d ms=%.6f "
                       "gflops=%.3f max_abs_err=%.3e err_rel_to_max=%.3e fp16_input_err=%.3e\n",
                       N, names[k], bytes_per[k], run + 1, ms,
                       2.0 * N * (double)N * N / (ms * 1e6), max_abs, rel,
                       k == 0 ? 0.0 : input_err);
            }
        }
        CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
        CUDA_CHECK(cudaFree(dAh)); CUDA_CHECK(cudaFree(dBh)); CUDA_CHECK(cudaFree(dCh));
        CUDA_CHECK(cudaFree(dAhp)); CUDA_CHECK(cudaFree(dBhp));
        free(A); free(B); free(C); free(Ah); free(Bh); free(Ahp); free(Bhp); free(Ch);
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    return EXIT_SUCCESS;
}
