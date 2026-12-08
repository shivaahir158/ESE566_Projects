// This file checks that every GPU kernel gives the same answer as simple C code and prints
// PASS or FAIL for each one. It includes the six benchmark files so it tests the exact same kernels,
// and with --csv it also saves the small n = 4 matrices to verify_out/.
#include "common.h"
#include "kernels.cuh"
#include <cuda_fp16.h>
#include <sys/stat.h>

#define main tr_main
namespace tr {
#include "transpose.cu"
}
#undef main
#define main tc_main
namespace tc {
#include "trace.cu"
}
#undef main
#define main ad_main
namespace ad {
#include "addition.cu"
}
#undef main
#define main mm_main
namespace mm {
#include "matmul.cu"
}
#undef main
#define main inv_main
namespace inv {
#include "inverse.cu"
}
#undef main
#define main ei_main
namespace ei {
#include "eigen.cu"
}
#undef main

// plain C version
static void c_transpose(const float* A, float* B, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) B[j * n + i] = A[i * n + j];
}
static double c_trace(const float* A, int n) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += A[i * n + i];
    return s;
}
static void c_add(const float* A, const float* B, float* C, int n) {
    for (int i = 0; i < n * n; ++i) C[i] = A[i] + B[i];
}
static void c_matmul(const float* A, const float* B, double* C, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double s = 0;
            for (int k = 0; k < n; ++k) s += (double)A[i * n + k] * B[k * n + j];
            C[i * n + j] = s;
        }
}
// Gauss-Jordan with partial pivoting in double. Returns false if the matrix is singular.
static bool c_inverse(const float* A, double* X, int n) {
    std::vector<double> M((size_t)n * 2 * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < 2 * n; ++j) {
            if (j < n) M[i * 2 * n + j] = A[i * n + j];      // left half is A
            else if (j - n == i) M[i * 2 * n + j] = 1.0;     // identity diagonal
            else M[i * 2 * n + j] = 0.0;                     // rest of the identity
        }
    for (int k = 0; k < n; ++k) {
        int p = k;
        for (int i = k + 1; i < n; ++i)
            if (std::fabs(M[i * 2 * n + k]) > std::fabs(M[p * 2 * n + k])) p = i;
        if (std::fabs(M[p * 2 * n + k]) < 1e-300) return false;
        for (int j = 0; j < 2 * n; ++j) std::swap(M[k * 2 * n + j], M[p * 2 * n + j]);
        double inv = 1.0 / M[k * 2 * n + k];
        for (int j = 0; j < 2 * n; ++j) M[k * 2 * n + j] *= inv;
        for (int i = 0; i < n; ++i) {
            if (i == k) continue;
            double f = M[i * 2 * n + k];
            for (int j = 0; j < 2 * n; ++j) M[i * 2 * n + j] -= f * M[k * 2 * n + j];
        }
    }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) X[i * n + j] = M[i * 2 * n + n + j];
    return true;
}
// Cyclic Jacobi in double, returns the eigenvalues sorted
static std::vector<double> c_eigen(const float* As, int n) {
    std::vector<double> A(As, As + (size_t)n * n);
    for (int sw = 0; sw < 50; ++sw) {
        double off = 0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                if (i != j) off += A[i * n + j] * A[i * n + j];
        if (off < 1e-26) break;
        for (int p = 0; p < n - 1; ++p)
            for (int q = p + 1; q < n; ++q) {
                double apq = A[p * n + q];
                if (apq == 0.0) continue;
                double th = (A[q * n + q] - A[p * n + p]) / (2 * apq);
                double sign = -1.0;
                if (th >= 0) sign = 1.0;
                double t = sign / (std::fabs(th) + std::sqrt(th * th + 1));
                double c = 1 / std::sqrt(t * t + 1), s = t * c;
                for (int i = 0; i < n; ++i) {
                    double a = A[i * n + p], b = A[i * n + q];
                    A[i * n + p] = c * a - s * b;
                    A[i * n + q] = s * a + c * b;
                }
                for (int j = 0; j < n; ++j) {
                    double a = A[p * n + j], b = A[q * n + j];
                    A[p * n + j] = c * a - s * b;
                    A[q * n + j] = s * a + c * b;
                }
            }
    }
    std::vector<double> ev(n);
    for (int i = 0; i < n; ++i) ev[i] = A[i * n + i];
    std::sort(ev.begin(), ev.end());
    return ev;
}

// pass and fail counters
static int g_pass = 0, g_fail = 0;
static bool g_csv = false;

static void verdict(const char* op, const char* variant, int n, double err, double tol) {
    bool ok = (err <= tol) && (err == err);
    const char* result = "FAIL";
    if (ok) {
        g_pass++;
        result = "PASS";
    } else {
        g_fail++;
    }
    printf("  %-5s %-10s %-34s n=%-5d max|GPU-C| = %.3e   (tol %.0e)\n", result,
           op, variant, n, err, tol);
    fflush(stdout);
}

template <typename T>
static void print_mat(const char* name, const T* M, int rows, int cols) {
    printf("    %s =\n", name);
    for (int i = 0; i < rows; ++i) {
        printf("      [");
        for (int j = 0; j < cols; ++j) printf(" %9.5f", (double)M[i * cols + j]);
        printf(" ]\n");
    }
}

template <typename T>
static void write_csv(const char* op, const char* what, const T* M, int rows, int cols) {
    if (!g_csv) return;
    mkdir("verify_out", 0755);
    char path[256];
    snprintf(path, sizeof(path), "verify_out/%s_%s.csv", op, what);
    FILE* f = fopen(path, "w");
    if (!f) return;
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j) {
            char sep = '\n';
            if (j + 1 < cols) sep = ',';
            fprintf(f, "%.9g%c", (double)M[i * cols + j], sep);
        }
    fclose(f);
}

template <typename T>
static double maxdiff(const T* a, const double* b, size_t count) {
    double m = 0;
    for (size_t i = 0; i < count; ++i) {
        double d = std::fabs((double)a[i] - b[i]);
        if (d > m || d != d) m = d;
    }
    return m;
}

struct Dev {   // small device buffer that frees itself
    void* p = nullptr;
    explicit Dev(size_t bytes) { CUDA_CHECK(cudaMalloc(&p, bytes)); }
    ~Dev() { cudaFree(p); }
    template <typename T> T* as() { return (T*)p; }
};


static void check_transpose(int n, bool show) {
    size_t N = (size_t)n * n;
    std::vector<float> A(N), G(N), C(N);
    fill_uniform(A.data(), N, 1 + n);
    c_transpose(A.data(), C.data(), n);
    std::vector<double> Cd(C.begin(), C.end());
    Dev dA(N * 4), dB(N * 4);
    CUDA_CHECK(cudaMemcpy(dA.p, A.data(), N * 4, cudaMemcpyHostToDevice));

    dim3 b(32, 8), g(ceil_div(n, 32), ceil_div(n, 8));
    tr::transpose_naive<float><<<g, b>>>(dA.as<float>(), dB.as<float>(), n);
    KERNEL_CHECK();
    CUDA_CHECK(cudaMemcpy(G.data(), dB.p, N * 4, cudaMemcpyDeviceToHost));
    verdict("transpose", "naive", n, maxdiff(G.data(), Cd.data(), N), 0);

    CUDA_CHECK(cudaMemset(dB.p, 0, N * 4));
    launch_transpose_tiled<float, 32, 8, 1>(dA.as<float>(), dB.as<float>(), n);
    KERNEL_CHECK();
    CUDA_CHECK(cudaMemcpy(G.data(), dB.p, N * 4, cudaMemcpyDeviceToHost));
    verdict("transpose", "tiled_pad (32x32, 32x8 thr)", n, maxdiff(G.data(), Cd.data(), N), 0);

    if (show) {
        print_mat("A", A.data(), n, n);
        print_mat("GPU  A^T", G.data(), n, n);
        print_mat("C    A^T", C.data(), n, n);
        write_csv("transpose", "A", A.data(), n, n);
        write_csv("transpose", "gpu", G.data(), n, n);
        write_csv("transpose", "cpu", C.data(), n, n);
    }
}

static void check_trace(int n, bool show) {
    size_t N = (size_t)n * n;
    std::vector<float> A(N);
    fill_uniform(A.data(), N, 2 + n);
    double ref = c_trace(A.data(), n);
    Dev dA(N * 4), dOut(8);
    CUDA_CHECK(cudaMemcpy(dA.p, A.data(), N * 4, cudaMemcpyHostToDevice));
    const double tol = 1e-5 * std::max(1.0, (double)n);   // fp32 sum of n numbers

    auto get = [&]() { float h; CUDA_CHECK(cudaMemcpy(&h, dOut.p, 4, cudaMemcpyDeviceToHost)); return h; };
    CUDA_CHECK(cudaMemset(dOut.p, 0, 8));
    tc::trace_reduce_sequential<float><<<ceil_div(n, 256), 256, 256 * 4>>>(dA.as<float>(), n, dOut.as<float>());
    KERNEL_CHECK();
    float g1 = get();
    verdict("trace", "reduce_sequential", n, std::fabs(g1 - ref), tol);

    CUDA_CHECK(cudaMemset(dOut.p, 0, 8));
    tc::trace_reduce_divergent<float><<<ceil_div(n, 256), 256, 256 * 4>>>(dA.as<float>(), n, dOut.as<float>());
    KERNEL_CHECK();
    verdict("trace", "reduce_divergent", n, std::fabs(get() - ref), tol);

    CUDA_CHECK(cudaMemset(dOut.p, 0, 8));
    tc::trace_shuffle<float, 4><<<std::min(64, ceil_div(n, 256)), 256>>>(dA.as<float>(), n, dOut.as<float>());
    KERNEL_CHECK();
    float g3 = get();
    verdict("trace", "reduce_shuffle_u4", n, std::fabs(g3 - ref), tol);

    CUDA_CHECK(cudaMemset(dOut.p, 0, 8));
    tc::trace_shuffle<double, 4><<<std::min(64, ceil_div(n, 256)), 256>>>(dA.as<float>(), n, dOut.as<double>());
    KERNEL_CHECK();
    double hd;
    CUDA_CHECK(cudaMemcpy(&hd, dOut.p, 8, cudaMemcpyDeviceToHost));
    verdict("trace", "reduce_shuffle_u4 fp64 accumulate", n, std::fabs(hd - ref), 1e-10 * n);

    if (show) {
        print_mat("A", A.data(), n, n);
        printf("    GPU tr(A) = %.7f    C tr(A) = %.7f\n", g3, ref);
        write_csv("trace", "A", A.data(), n, n);
        float r = (float)ref;
        write_csv("trace", "gpu", &g3, 1, 1);
        write_csv("trace", "cpu", &r, 1, 1);
    }
}

static void check_addition(int n, bool show) {
    size_t N = (size_t)n * n;
    std::vector<float> A(N), B(N), G(N), C(N);
    fill_uniform(A.data(), N, 3 + n);
    fill_uniform(B.data(), N, 4 + n);
    c_add(A.data(), B.data(), C.data(), n);
    std::vector<double> Cd(C.begin(), C.end());
    Dev dA(N * 4), dB(N * 4), dC(N * 4);
    CUDA_CHECK(cudaMemcpy(dA.p, A.data(), N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB.p, B.data(), N * 4, cudaMemcpyHostToDevice));

    dim3 b(32, 8), g(ceil_div(n, 32), ceil_div(n, 8));
    ad::add_2d<float><<<g, b>>>(dA.as<float>(), dB.as<float>(), dC.as<float>(), n);
    KERNEL_CHECK();
    CUDA_CHECK(cudaMemcpy(G.data(), dC.p, N * 4, cudaMemcpyDeviceToHost));
    verdict("addition", "add_2d", n, maxdiff(G.data(), Cd.data(), N), 0);

    CUDA_CHECK(cudaMemset(dC.p, 0, N * 4));
    ad::add_1d<float><<<16, 256>>>(dA.as<float>(), dB.as<float>(), dC.as<float>(), N);
    KERNEL_CHECK();
    CUDA_CHECK(cudaMemcpy(G.data(), dC.p, N * 4, cudaMemcpyDeviceToHost));
    verdict("addition", "add_1d_gridstride", n, maxdiff(G.data(), Cd.data(), N), 0);

    if (N % 4 == 0) {
        CUDA_CHECK(cudaMemset(dC.p, 0, N * 4));
        ad::add_vec4<<<16, 256>>>((const float4*)dA.p, (const float4*)dB.p, (float4*)dC.p, N / 4);
        KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(G.data(), dC.p, N * 4, cudaMemcpyDeviceToHost));
        verdict("addition", "add_vec4 (float4)", n, maxdiff(G.data(), Cd.data(), N), 0);
    }
    if (show) {
        print_mat("A", A.data(), n, n);
        print_mat("B", B.data(), n, n);
        print_mat("GPU  A+B", G.data(), n, n);
        print_mat("C    A+B", C.data(), n, n);
        write_csv("addition", "A", A.data(), n, n);
        write_csv("addition", "B", B.data(), n, n);
        write_csv("addition", "gpu", G.data(), n, n);
        write_csv("addition", "cpu", C.data(), n, n);
    }
}

static void check_matmul(int n, bool show) {
    size_t N = (size_t)n * n;
    std::vector<float> A(N), B(N), G(N);
    std::vector<double> C(N);
    fill_uniform(A.data(), N, 5 + n);
    fill_uniform(B.data(), N, 6 + n);
    c_matmul(A.data(), B.data(), C.data(), n);
    Dev dA(N * 4), dB(N * 4), dC(N * 4);
    CUDA_CHECK(cudaMemcpy(dA.p, A.data(), N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB.p, B.data(), N * 4, cudaMemcpyHostToDevice));
    const double tol = 1e-5 * std::max(4.0, std::sqrt((double)n) * 4);   // fp32 dot products
    float* a = dA.as<float>(); float* bb = dB.as<float>(); float* c = dC.as<float>();
    auto run = [&](const char* name, auto launch) {
        CUDA_CHECK(cudaMemset(dC.p, 0, N * 4));
        launch();
        KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(G.data(), dC.p, N * 4, cudaMemcpyDeviceToHost));
        verdict("matmul", name, n, maxdiff(G.data(), C.data(), N), tol);
    };
    dim3 b(16, 16), g(ceil_div(n, 16), ceil_div(n, 16));
    run("naive", [&] { mm::mm_naive<float><<<g, b>>>(a, bb, c, n); });
    run("tiled16", [&] { launch_mm_tiled<float, 16>(a, bb, c, n); });
    run("tiled32", [&] { launch_mm_tiled<float, 32>(a, bb, c, n); });
    run("tiled16_nounroll", [&] { mm::mm_tiled16_nounroll<<<g, b>>>(a, bb, c, n); });
    run("regblock 64x64 (4x4/thread)", [&] { mm::launch_regblock<64, 64, 8, 4, 4, 1>(a, bb, c, n, n); });
    run("regblock 128x128 (8x8/thread)", [&] { mm::launch_regblock<128, 128, 8, 8, 8, 1>(a, bb, c, n, n); });
    if (show) {
        print_mat("A", A.data(), n, n);
        print_mat("B", B.data(), n, n);
        print_mat("GPU  A*B (regblock)", G.data(), n, n);
        print_mat("C    A*B", C.data(), n, n);
        write_csv("matmul", "A", A.data(), n, n);
        write_csv("matmul", "B", B.data(), n, n);
        write_csv("matmul", "gpu", G.data(), n, n);
        write_csv("matmul", "cpu", C.data(), n, n);
    }
}

template <typename T>
static void check_inverse_t(int n, bool show) {
    size_t N = (size_t)n * n;
    std::vector<float> A32(N);
    fill_uniform(A32.data(), N, 7 + n);
    for (int i = 0; i < n; ++i) A32[(size_t)i * n + i] += 0.5f;   // keeps the matrix well conditioned
    std::vector<double> Xc(N);
    if (!c_inverse(A32.data(), Xc.data(), n)) { printf("  (singular test matrix)\n"); return; }
    std::vector<T> A(A32.begin(), A32.end()), X(N);
    Dev dA(N * sizeof(T)), dM(2 * N * sizeof(T));
    CUDA_CHECK(cudaMemcpy(dA.p, A.data(), N * sizeof(T), cudaMemcpyHostToDevice));
    inv::GJWork wk;
    CUDA_CHECK(cudaMalloc(&wk.piv, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&wk.singular, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&wk.pval, sizeof(T)));
    CUDA_CHECK(cudaMalloc(&wk.col, n * sizeof(T)));
    CUDA_CHECK(cudaMemset(wk.singular, 0, sizeof(int)));
    // relative tolerance that scales with the size of the inverse
    double xmax = 0;
    for (double v : Xc) xmax = std::max(xmax, std::fabs(v));
    double tolBase = 1e-10;                                        // fp64
    if (sizeof(T) == 4) tolBase = 1e-4 * std::sqrt((double)n);     // fp32
    const double tol = tolBase * std::max(1.0, xmax);
    for (inv::ElimVariant v : {inv::ELIM_BASIC, inv::ELIM_OPT4, inv::ELIM_OPT8}) {
        inv::build_aug<T><<<dim3(ceil_div(2 * n, 256), n), 256>>>(dA.as<T>(), dM.as<T>(), n);
        inv::gj_inverse_gpu<T>(dM.as<T>(), n, v, wk, 256);
        KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy2D(X.data(), n * sizeof(T), dM.as<T>() + n, 2 * n * sizeof(T),
                                n * sizeof(T), n, cudaMemcpyDeviceToHost));
        const char* name = "gj_opt R8";
        if (v == inv::ELIM_BASIC) name = "gj_basic";
        else if (v == inv::ELIM_OPT4) name = "gj_opt R4";
        std::string nm = std::string(name) + " " + prec_name(T());
        verdict("inverse", nm.c_str(), n, maxdiff(X.data(), Xc.data(), N), tol);
    }
    // separate check: A * X_gpu should come out as the identity
    double r = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double s = 0;
            for (int k = 0; k < n; ++k) s += (double)A[(size_t)i * n + k] * X[(size_t)k * n + j];
            double target = 0.0;
            if (i == j) target = 1.0;
            r = std::max(r, std::fabs(s - target));
        }
    std::string nm = std::string("A*X_gpu - I  ") + prec_name(T());
    double resTol = 1e-9;                                          // fp64
    if (sizeof(T) == 4) resTol = 1e-3 * std::sqrt((double)n);      // fp32
    verdict("inverse", nm.c_str(), n, r, resTol);
    if (show && sizeof(T) == 4) {
        print_mat("A", A32.data(), n, n);
        print_mat("GPU  inv(A)", X.data(), n, n);
        print_mat("C    inv(A)", Xc.data(), n, n);
        write_csv("inverse", "A", A32.data(), n, n);
        write_csv("inverse", "gpu", X.data(), n, n);
        write_csv("inverse", "cpu", Xc.data(), n, n);
    }
    cudaFree(wk.piv); cudaFree(wk.singular); cudaFree(wk.pval); cudaFree(wk.col);
}

template <typename T>
static void check_eigen_t(int n, bool show) {
    if (n % 2) n += 1;   // Jacobi pairing needs an even n
    size_t N = (size_t)n * n;
    std::vector<float> A32(N);
    Lcg rg(8 + n);
    for (int i = 0; i < n; ++i)
        for (int j = i; j < n; ++j) {
            float v = (float)(rg.next01() - 0.5);
            A32[(size_t)i * n + j] = A32[(size_t)j * n + i] = v;
        }
    std::vector<double> ref = c_eigen(A32.data(), n);
    double frob2 = 0;
    for (float v : A32) frob2 += (double)v * v;
    std::vector<T> A(A32.begin(), A32.end());

    std::vector<int> top, bot;
    ei::make_schedule(n, top, bot);
    Dev dTop(top.size() * 4), dBot(bot.size() * 4), dAbuf(N * sizeof(T)), dTbuf(N * sizeof(T)),
        dC(n / 2 * sizeof(T)), dS(n / 2 * sizeof(T)), dOff(8);
    CUDA_CHECK(cudaMemcpy(dTop.p, top.data(), top.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dBot.p, bot.data(), bot.size() * 4, cudaMemcpyHostToDevice));
    const double tolScale = std::sqrt(frob2);
    double convTol = 1e-12;                   // fp64 convergence threshold
    if (sizeof(T) == 4) convTol = 1e-6;       // fp32
    double eigTol = 1e-10;                    // fp64 pass/fail tolerance
    if (sizeof(T) == 4) eigTol = 2e-5;        // fp32
    for (int coal = 0; coal <= 1; ++coal) {
        CUDA_CHECK(cudaMemcpy(dAbuf.p, A.data(), N * sizeof(T), cudaMemcpyHostToDevice));
        T* a = dAbuf.as<T>();
        T* t = dTbuf.as<T>();
        ei::jacobi_gpu<T, false>(a, t, n, dTop.as<int>(), dBot.as<int>(), dC.as<T>(), dS.as<T>(),
                                 dOff.as<double>(), coal, convTol, 30, frob2);
        std::vector<T> d(n);
        CUDA_CHECK(cudaMemcpy2D(d.data(), sizeof(T), a, (n + 1) * sizeof(T), sizeof(T), n,
                                cudaMemcpyDeviceToHost));
        std::vector<double> ev(d.begin(), d.end());
        std::sort(ev.begin(), ev.end());
        std::string nm = "jacobi_naive ";
        if (coal) nm = "jacobi_coalesced ";
        nm += prec_name(T());
        verdict("eigen", nm.c_str(), n, maxdiff(ev.data(), ref.data(), n), eigTol * tolScale);
        if (show && coal && sizeof(T) == 4) {
            print_mat("A (symmetric)", A32.data(), n, n);
            print_mat("GPU  eigenvalues", ev.data(), 1, n);
            print_mat("C    eigenvalues", ref.data(), 1, n);
            write_csv("eigen", "A", A32.data(), n, n);
            write_csv("eigen", "gpu", ev.data(), 1, n);
            write_csv("eigen", "cpu", ref.data(), 1, n);
        }
        // the ping-pong buffers might have been swapped, Dev frees both either way
    }
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--csv")) g_csv = true;
    print_header("CORRECTNESS CHECK: GPU kernels vs plain C reference");
    print_device_info();

    const int sizes[] = {4, 37, 256, 1000};
    for (int n : sizes) {
        bool show = (n == 4);
        const char* label = "";
        if (show) label = "(matrices printed) ";
        printf("\n---------------- n = %d %s----------------\n", n, label);
        check_transpose(n, show);
        check_trace(n, show);
        check_addition(n, show);
        check_matmul(n, show);
        check_inverse_t<float>(n, show);
        check_inverse_t<double>(n, false);
        if (n <= 256) {   // the C reference Jacobi is O(n^3) per sweep
            check_eigen_t<float>(n, show);
            check_eigen_t<double>(n, false);
        }
    }
    printf("  %d PASS, %d FAIL\n", g_pass, g_fail);
    if (g_csv) printf("CSV files for n=4 written to verify_out/\n");
    if (g_fail) return 1;
    return 0;
}