#include "fnn.h"

// every kernel in this file runs on this stream
static cudaStream_t S;

// number of SMs on the GPU (the Orin has 8, main() reads the real value)
static int numSM = 8;

// three matrices for the GEMM tests: C = A * B
struct Bufs {
    float *A, *B, *C;              // on the GPU
    std::vector<float> hA, hB;     // CPU copies of A and B, used to check the answer
    size_t cap;                    // how many floats each GPU buffer can hold
};

// fills a GPU buffer with random numbers in [-1, 1)
// if keep is not null, a CPU copy is saved there too
static void fill_dev(float* d, size_t n, uint64_t seed, std::vector<float>* keep) {
    std::vector<float> h(n);
    fill_uniform(h.data(), n, seed);
    CUDA_CHECK(cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    if (keep) *keep = h;
}

// checks 128 random entries of C against the same dot product done in double on the CPU
// TA / TB say whether A / B are stored transposed
static double gemm_err(const Bufs& b, int M, int N, int K, bool TA, bool TB) {
    std::vector<float> hC((size_t)M * N);
    CUDA_CHECK(cudaStreamSynchronize(S));
    CUDA_CHECK(cudaMemcpy(hC.data(), b.C, hC.size() * sizeof(float), cudaMemcpyDeviceToHost));

    Lcg r(M * 31 + N * 7 + K);     // same random spots every time for this shape
    double worst = 0;
    for (int s = 0; s < 128; ++s) {
        int i = (int)(r.next01() * M);
        int j = (int)(r.next01() * N);

        double acc = 0;
        for (int k = 0; k < K; ++k) {
            double a, bb;
            if (TA) a = b.hA[(size_t)k * M + i];
            else a = b.hA[(size_t)i * K + k];
            if (TB) bb = b.hB[(size_t)j * K + k];
            else bb = b.hB[(size_t)k * N + j];
            acc += a * bb;
        }
        worst = std::max(worst, std::fabs(acc - hC[(size_t)i * N + j]));
    }
    return worst;
}

// a GEMM does 2*M*N*K operations
static double gflops(int M, int N, int K, double ms) {
    return 2.0 * M * N * (double)K / (ms * 1e-3) / 1e9;
}

// register-blocked GEMM: each thread makes a TM x TN patch of C
template <int BM, int BN, int BK, int TM, int TN, int MINB>
static void rb(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(BN / TN, BM / TM);
    dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
    gemm_regblock<float, BM, BN, BK, TM, TN, MINB, false, false, ACT_NONE, false, false><<<grid, block, 0, S>>>(A, B, C, nullptr, nullptr, M, N, K);
}

// shared-memory tiled GEMM: one thread per output, one block per tile
template <int TILE>
static void tiled(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(TILE, TILE);
    dim3 grid(ceil_div(N, TILE), ceil_div(M, TILE));
    gemm_tiled<float, TILE, false, false, ACT_NONE, false, false><<<grid, block, 0, S>>>(A, B, C, nullptr, nullptr, M, N, K);
}

// naive GEMM with no shared memory, the block shape (bx, by) is a parameter so we can test it
static void naive(const float* A, const float* B, float* C, int M, int N, int K, int bx, int by) {
    dim3 block(bx, by);
    dim3 grid(ceil_div(N, bx), ceil_div(M, by));
    gemm_naive<float, false, false, ACT_NONE, false, false><<<grid, block, 0, S>>>(A, B, C, nullptr, nullptr, M, N, K);
}

// prints registers, shared memory and occupancy for the main kernels
static void print_kernels() {
    kernel_info("gemm_naive<float>", gemm_naive<float, false, false, ACT_NONE, false, false>, 256);
    kernel_info("gemm_tiled<float,8>", gemm_tiled<float, 8, false, false, ACT_NONE, false, false>, 64);
    kernel_info("gemm_tiled<float,16>", gemm_tiled<float, 16, false, false, ACT_NONE, false, false>, 256);
    kernel_info("gemm_tiled<float,32>", gemm_tiled<float, 32, false, false, ACT_NONE, false, false>, 1024);
    kernel_info("gemm_tiled<float,16,relu>", gemm_tiled<float, 16, false, false, ACT_RELU, false, false>, 256);
    kernel_info("regblock<32,32,8,2,2>", gemm_regblock<float, 32, 32, 8, 2, 2, 1, false, false, ACT_NONE, false, false>, 256);
    kernel_info("regblock<64,64,8,4,4>", gemm_regblock<float, 64, 64, 8, 4, 4, 1, false, false, ACT_NONE, false, false>, 256);
    kernel_info("regblock<64,64,16,4,4>", gemm_regblock<float, 64, 64, 16, 4, 4, 1, false, false, ACT_NONE, false, false>, 256);
    kernel_info("regblock<64,64,8,4,4>_minB4", gemm_regblock<float, 64, 64, 8, 4, 4, 4, false, false, ACT_NONE, false, false>, 256);
    kernel_info("regblock<128,64,8,8,4>", gemm_regblock<float, 128, 64, 8, 8, 4, 1, false, false, ACT_NONE, false, false>, 256);
    kernel_info("regblock<128,128,8,8,8>", gemm_regblock<float, 128, 128, 8, 8, 8, 1, false, false, ACT_NONE, false, false>, 256);
    kernel_info("regblock<128,128,8,8,8>_minB2", gemm_regblock<float, 128, 128, 8, 8, 8, 2, false, false, ACT_NONE, false, false>, 256);
    kernel_info("regblock<128,128,8,8,8>_relu", gemm_regblock<float, 128, 128, 8, 8, 8, 1, false, false, ACT_RELU, false, false>, 256);
    kernel_info("regblock<64,64,8,4,4,double>", gemm_regblock<double, 64, 64, 8, 4, 4, 1, false, false, ACT_NONE, false, false>, 256);
    kernel_info("softmax_xent_warp<float>", softmax_xent_warp<float, false>, 256);
    kernel_info("softmax_xent_thread<float>", softmax_xent_thread<float, false>, 128);
    kernel_info("colsum_tiled<float>", colsum_tiled<float>, 256);
    kernel_info("colsum_tree<float,div>", colsum_tree<float, true>, 256);
    kernel_info("sgd_momentum<float,4>", sgd_momentum<float, 4>, 256);
    kernel_info("sgd_momentum_vec4", sgd_momentum_vec4, 256);
    kernel_info("gather_batch<float>", gather_batch<float>, 256);
}

// 1) GEMM time vs matrix size for every kernel, plus fp64 and the CPU
static void gemm_sizes(const std::vector<int>& sizes, int reps, int cpuMax) {
    printf("\n--- GEMM vs matrix size (square, fp32) ---\n");

    // allocate once, big enough for the largest size
    int nmax = *std::max_element(sizes.begin(), sizes.end());
    Bufs b;
    b.cap = (size_t)nmax * nmax;
    CUDA_CHECK(cudaMalloc(&b.A, b.cap * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&b.B, b.cap * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&b.C, b.cap * sizeof(float)));

    for (int n : sizes) {
        fill_dev(b.A, (size_t)n * n, 1 + n, &b.hA);
        fill_dev(b.B, (size_t)n * n, 2 + n, &b.hB);

        int r = reps;
        if (n >= 4096) r = 2;      // big sizes are slow, 2 runs are enough

        // times one kernel, checks its answer and prints the result
        auto go = [&](const char* name, const char* conf, auto f) {
            float ms = time_gpu_s(r, S, f);
            double err = gemm_err(b, n, n, n, false, false);
            report("gemm_size", name, "fp32", n, conf, ms, gflops(n, n, n, ms), "GFLOPS", err);
        };

        // the naive kernel takes too long above 4096
        if (n <= 4096) go("naive", "thr16x16", [&] { naive(b.A, b.B, b.C, n, n, n, 16, 16); });
        go("tiled", "tile16", [&] { tiled<16>(b.A, b.B, b.C, n, n, n); });
        go("tiled", "tile32", [&] { tiled<32>(b.A, b.B, b.C, n, n, n); });
        go("regblock", "64x64x8_4x4", [&] { rb<64, 64, 8, 4, 4, 1>(b.A, b.B, b.C, n, n, n); });
        go("regblock", "128x128x8_8x8", [&] { rb<128, 128, 8, 8, 8, 1>(b.A, b.B, b.C, n, n, n); });

        // the same 64x64 kernel in fp64, with the same numbers as the fp32 test
        if (n <= 4096) {
            size_t nn = (size_t)n * n;
            double *dA, *dB, *dC;
            CUDA_CHECK(cudaMalloc(&dA, nn * 8));
            CUDA_CHECK(cudaMalloc(&dB, nn * 8));
            CUDA_CHECK(cudaMalloc(&dC, nn * 8));
            std::vector<double> hA64(b.hA.begin(), b.hA.end());
            std::vector<double> hB64(b.hB.begin(), b.hB.end());
            CUDA_CHECK(cudaMemcpy(dA, hA64.data(), nn * 8, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dB, hB64.data(), nn * 8, cudaMemcpyHostToDevice));

            dim3 block(16, 16);    // 256 threads, each makes a 4x4 patch
            dim3 grid(ceil_div(n, 64), ceil_div(n, 64));
            float ms = time_gpu_s(std::min(r, 3), S, [&] {
                gemm_regblock<double, 64, 64, 8, 4, 4, 1, false, false, ACT_NONE, false, false><<<grid, block, 0, S>>>(dA, dB, dC, nullptr, nullptr, n, n, n);
            });
            report("gemm_size", "regblock", "fp64", n, "64x64x8_4x4", ms, gflops(n, n, n, ms), "GFLOPS", 0);
            cudaFree(dA);
            cudaFree(dB);
            cudaFree(dC);
        }

        // the CPU version (OpenMP), only for sizes that finish in a reasonable time
        if (n <= cpuMax) {
            std::vector<float> c((size_t)n * n);
            CpuTimer t;
            t.start();
            cpu_gemm_nn(b.hA.data(), b.hB.data(), c.data(), n, n, n);
            double ms = t.stop();
            report("gemm_size", "cpu", "fp32", n, "openmp_ikj", ms, gflops(n, n, n, ms), "GFLOPS", 0);
        }
    }
    cudaFree(b.A);
    cudaFree(b.B);
    cudaFree(b.C);
}

// 2) launch settings at one size: block shape for the naive kernel,
//    tile size (shared memory) for the tiled kernel, patch size and register limit for register blocking
static void gemm_configs(int n, int reps) {
    printf("\n--- GEMM launch configurations, n = %d ---\n", n);
    size_t nn = (size_t)n * n;
    Bufs b;
    CUDA_CHECK(cudaMalloc(&b.A, nn * 4));
    CUDA_CHECK(cudaMalloc(&b.B, nn * 4));
    CUDA_CHECK(cudaMalloc(&b.C, nn * 4));
    fill_dev(b.A, nn, 11, &b.hA);
    fill_dev(b.B, nn, 12, &b.hB);

    // block shapes (x, y) to try with the naive kernel
    const int shapes[][2] = {{8, 8}, {16, 16}, {32, 8}, {32, 16}, {32, 32}, {64, 4}, {128, 2}, {256, 1}};
    for (auto& s : shapes) {
        float ms = time_gpu_s(reps, S, [&] { naive(b.A, b.B, b.C, n, n, n, s[0], s[1]); });
        int blocks = ceil_div(n, s[0]) * ceil_div(n, s[1]);
        double err = gemm_err(b, n, n, n, false, false);
        report("gemm_shape", "naive", "fp32", n, cfg("thr%dx%d_blocks%d", s[0], s[1], blocks), ms,
               gflops(n, n, n, ms), "GFLOPS", err);
    }

    auto go = [&](const char* op, const char* conf, auto f) {
        float ms = time_gpu_s(reps, S, f);
        double err = gemm_err(b, n, n, n, false, false);
        report(op, "fp32_nn", "fp32", n, conf, ms, gflops(n, n, n, ms), "GFLOPS", err);
    };

    // tiled kernel: bigger tile = more shared memory per block
    go("gemm_tile", "tile8_smem576B", [&] { tiled<8>(b.A, b.B, b.C, n, n, n); });
    go("gemm_tile", "tile16_smem2176B", [&] { tiled<16>(b.A, b.B, b.C, n, n, n); });
    go("gemm_tile", "tile32_smem8448B", [&] { tiled<32>(b.A, b.B, b.C, n, n, n); });

    // register blocking: bigger patch = more registers per thread
    // the last template number forces the compiler to fit that many blocks per SM
    go("gemm_regblock", "32x32x8_2x2", [&] { rb<32, 32, 8, 2, 2, 1>(b.A, b.B, b.C, n, n, n); });
    go("gemm_regblock", "64x64x8_4x4", [&] { rb<64, 64, 8, 4, 4, 1>(b.A, b.B, b.C, n, n, n); });
    go("gemm_regblock", "64x64x16_4x4", [&] { rb<64, 64, 16, 4, 4, 1>(b.A, b.B, b.C, n, n, n); });
    go("gemm_regblock", "64x64x8_4x4_minB4", [&] { rb<64, 64, 8, 4, 4, 4>(b.A, b.B, b.C, n, n, n); });
    go("gemm_regblock", "128x64x8_8x4", [&] { rb<128, 64, 8, 8, 4, 1>(b.A, b.B, b.C, n, n, n); });
    go("gemm_regblock", "128x128x8_8x8", [&] { rb<128, 128, 8, 8, 8, 1>(b.A, b.B, b.C, n, n, n); });
    go("gemm_regblock", "128x128x8_8x8_minB2", [&] { rb<128, 128, 8, 8, 8, 2>(b.A, b.B, b.C, n, n, n); });

    cudaFree(b.A);
    cudaFree(b.B);
    cudaFree(b.C);
}

// 3) backward-pass GEMMs: read the input transposed inside the kernel, or make a transposed copy first
// 4) fusing the bias + activation into the GEMM, or running them as a separate kernel
static void gemm_transpose_fusion(int B, int nIn, int nOut, int reps) {
    printf("\n--- transposed operands and fusion (B=%d, layer %d -> %d) ---\n", B, nIn, nOut);

    // big enough for every matrix below
    size_t cap = std::max((size_t)B * nIn, (size_t)nIn * nOut);
    cap = std::max(cap, (size_t)B * nOut);

    Bufs b;
    float *T, *bias, *Aprev;       // T = transposed copy, Aprev = layer output used for f'
    CUDA_CHECK(cudaMalloc(&b.A, cap * 4));
    CUDA_CHECK(cudaMalloc(&b.B, cap * 4));
    CUDA_CHECK(cudaMalloc(&b.C, cap * 4));
    CUDA_CHECK(cudaMalloc(&T, cap * 4));
    CUDA_CHECK(cudaMalloc(&bias, nOut * 4));
    CUDA_CHECK(cudaMalloc(&Aprev, (size_t)B * nIn * 4));
    fill_dev(bias, nOut, 5, nullptr);
    fill_dev(Aprev, (size_t)B * nIn, 6, nullptr);

    // do every test with both the tiled and the register-blocked kernel
    for (int algo : {GEMM_TILED16, GEMM_RB64}) {
        const char* an = gemm_name(algo);

        // weight gradient dW = X^T * dZ   (X is B x nIn, dZ is B x nOut)
        fill_dev(b.A, (size_t)B * nIn, 21, &b.hA);
        fill_dev(b.B, (size_t)B * nOut, 22, &b.hB);

        float ms = time_gpu_s(reps, S, [&] {
            gemm_launch<float, ACT_NONE, false, false, true, false>(algo, b.A, b.B, b.C, nullptr, nullptr, nIn, nOut, B, S);
        });
        report("gemm_transpose", "dW_transposed_load", "fp32", B, an, ms, gflops(nIn, nOut, B, ms), "GFLOPS",
               gemm_err(b, nIn, nOut, B, true, false));

        ms = time_gpu_s(reps, S, [&] {
            launch_transpose<float>(b.A, T, B, nIn, S);
            gemm_launch<float, ACT_NONE, false, false, false, false>(algo, T, b.B, b.C, nullptr, nullptr, nIn, nOut, B, S);
        });
        report("gemm_transpose", "dW_explicit_transpose", "fp32", B, an, ms, gflops(nIn, nOut, B, ms), "GFLOPS",
               gemm_err(b, nIn, nOut, B, true, false));

        // input gradient dX = dZ * W^T   (dZ is B x nOut, W is nIn x nOut)
        fill_dev(b.A, (size_t)B * nOut, 23, &b.hA);
        fill_dev(b.B, (size_t)nIn * nOut, 24, &b.hB);

        ms = time_gpu_s(reps, S, [&] {
            gemm_launch<float, ACT_NONE, false, false, false, true>(algo, b.A, b.B, b.C, nullptr, nullptr, B, nIn, nOut, S);
        });
        report("gemm_transpose", "dX_transposed_load", "fp32", B, an, ms, gflops(B, nIn, nOut, ms), "GFLOPS",
               gemm_err(b, B, nIn, nOut, false, true));

        ms = time_gpu_s(reps, S, [&] {
            launch_transpose<float>(b.B, T, nIn, nOut, S);
            gemm_launch<float, ACT_NONE, false, false, false, false>(algo, b.A, T, b.C, nullptr, nullptr, B, nIn, nOut, S);
        });
        report("gemm_transpose", "dX_explicit_transpose", "fp32", B, an, ms, gflops(B, nIn, nOut, ms), "GFLOPS",
               gemm_err(b, B, nIn, nOut, false, true));

        // forward layer: one fused kernel, or a GEMM followed by a bias + activation kernel
        fill_dev(b.A, (size_t)B * nIn, 25, &b.hA);
        fill_dev(b.B, (size_t)nIn * nOut, 26, &b.hB);
        for (int act : {ACT_RELU, ACT_SIGMOID}) {
            ms = time_gpu_s(reps, S, [&] {
                gemm_forward<float>(algo, act, false, b.A, b.B, b.C, bias, B, nOut, nIn, S);
            });
            report("fusion", cfg("forward_fused_%s", act_name(act)).c_str(), "fp32", B, an, ms,
                   gflops(B, nOut, nIn, ms), "GFLOPS", 0);

            ms = time_gpu_s(reps, S, [&] {
                gemm_forward<float>(algo, ACT_NONE, false, b.A, b.B, b.C, nullptr, B, nOut, nIn, S);
                launch_bias_act<float>(act, false, b.C, bias, B, nOut, S);
            });
            report("fusion", cfg("forward_separate_%s", act_name(act)).c_str(), "fp32", B, an, ms,
                   gflops(B, nOut, nIn, ms), "GFLOPS", 0);
        }

        // backward: f'(A) applied inside the dX GEMM, or in its own kernel afterwards
        fill_dev(b.A, (size_t)B * nOut, 27, &b.hA);
        fill_dev(b.B, (size_t)nIn * nOut, 28, &b.hB);

        ms = time_gpu_s(reps, S, [&] {
            gemm_backward_dx<float, true>(algo, ACT_RELU, b.A, b.B, b.C, Aprev, B, nIn, nOut, S);
        });
        report("fusion", "backward_fused_relu", "fp32", B, an, ms, gflops(B, nIn, nOut, ms), "GFLOPS", 0);

        ms = time_gpu_s(reps, S, [&] {
            gemm_backward_dx<float, true>(algo, ACT_NONE, b.A, b.B, b.C, nullptr, B, nIn, nOut, S);
            launch_act_backward<float>(ACT_RELU, b.C, Aprev, (size_t)B * nIn, S);
        });
        report("fusion", "backward_separate_relu", "fp32", B, an, ms, gflops(B, nIn, nOut, ms), "GFLOPS", 0);
    }

    cudaFree(b.A);
    cudaFree(b.B);
    cudaFree(b.C);
    cudaFree(T);
    cudaFree(bias);
    cudaFree(Aprev);
}

// 5) softmax + loss: one warp per row, one thread per row, or 3 separate kernels,
//    each with the accurate exp (IEEE) and the fast hardware exp (SFU)
static void softmax_study(const std::vector<int>& batches, int C, int reps) {
    printf("\n--- softmax + cross entropy (C = %d) ---\n", C);
    int Bmax = *std::max_element(batches.begin(), batches.end());

    float *Z, *dZ, *P, *ref;       // scores, gradient, probabilities, reference gradient
    int* lab;                      // true class of each row
    double* loss;                  // summed loss
    int* corr;                     // number of correct guesses
    CUDA_CHECK(cudaMalloc(&Z, (size_t)Bmax * C * 4));
    CUDA_CHECK(cudaMalloc(&dZ, (size_t)Bmax * C * 4));
    CUDA_CHECK(cudaMalloc(&ref, (size_t)Bmax * C * 4));
    CUDA_CHECK(cudaMalloc(&P, (size_t)Bmax * C * 4));
    CUDA_CHECK(cudaMalloc(&lab, Bmax * 4));
    CUDA_CHECK(cudaMalloc(&loss, 8));
    CUDA_CHECK(cudaMalloc(&corr, 4));

    // random scores between -8 and 8 and random labels
    std::vector<float> hz((size_t)Bmax * C);
    fill_uniform(hz.data(), hz.size(), 77, -8.0, 8.0);
    CUDA_CHECK(cudaMemcpy(Z, hz.data(), hz.size() * 4, cudaMemcpyHostToDevice));
    std::vector<int> hl(Bmax);
    for (int i = 0; i < Bmax; ++i) hl[i] = (int)(mix64(i) % C);
    CUDA_CHECK(cudaMemcpy(lab, hl.data(), Bmax * 4, cudaMemcpyHostToDevice));

    std::vector<float> got((size_t)Bmax * C), want((size_t)Bmax * C);
    for (int B : batches) {
        float scale = 1.0f / B;    // the gradient is averaged over the batch

        // the warp-per-row IEEE version is the reference answer
        softmax_xent_warp<float, false><<<ceil_div(B, 8), 256, 0, S>>>(Z, lab, ref, loss, corr, B, C, scale);
        CUDA_CHECK(cudaStreamSynchronize(S));
        CUDA_CHECK(cudaMemcpy(want.data(), ref, (size_t)B * C * 4, cudaMemcpyDeviceToHost));

        auto go = [&](const char* name, bool fast, auto f) {
            float ms = time_gpu_s(reps, S, f);
            CUDA_CHECK(cudaMemcpy(got.data(), dZ, (size_t)B * C * 4, cudaMemcpyDeviceToHost));
            double err = max_abs_diff(got.data(), want.data(), (size_t)B * C);
            const char* mathName = "ieee_expf";
            if (fast) mathName = "sfu___expf";
            report("softmax", name, "fp32", B, mathName, ms, B / (ms * 1e-3) / 1e6, "Mrows/s", err);
        };

        // one warp per row, 8 rows per block
        go("fused_warp_per_row", false, [&] {
            softmax_xent_warp<float, false><<<ceil_div(B, 8), 256, 0, S>>>(Z, lab, dZ, loss, corr, B, C, scale);
        });
        go("fused_warp_per_row", true, [&] {
            softmax_xent_warp<float, true><<<ceil_div(B, 8), 256, 0, S>>>(Z, lab, dZ, loss, corr, B, C, scale);
        });

        // one thread does a whole row
        go("fused_thread_per_row", false, [&] {
            softmax_xent_thread<float, false><<<ceil_div(B, 128), 128, 0, S>>>(Z, lab, dZ, loss, corr, B, C, scale);
        });
        go("fused_thread_per_row", true, [&] {
            softmax_xent_thread<float, true><<<ceil_div(B, 128), 128, 0, S>>>(Z, lab, dZ, loss, corr, B, C, scale);
        });

        // softmax, gradient and loss as three separate kernels
        go("unfused_3_kernels", false, [&] {
            softmax_rows<float, false><<<ceil_div(B, 128), 128, 0, S>>>(Z, P, B, C);
            xent_grad<float><<<ceil_div(B * C, 256), 256, 0, S>>>(P, lab, dZ, B, C, scale);
            xent_loss<float><<<ceil_div(B, 128), 128, 0, S>>>(P, lab, loss, corr, B, C);
        });
    }

    cudaFree(Z);
    cudaFree(dZ);
    cudaFree(P);
    cudaFree(ref);
    cudaFree(lab);
    cudaFree(loss);
    cudaFree(corr);
}

// 6) sigmoid and tanh with IEEE math vs SFU math, error measured against fp64
static void sfu_activation(int rows, int cols, int reps) {
    printf("\n--- activation functions: IEEE vs SFU ---\n");
    size_t n = (size_t)rows * cols;

    float *Z, *Y, *bias;           // fp32 input, output and bias
    double *Z64, *Y64, *bias64;    // the same in fp64 for the exact answer
    CUDA_CHECK(cudaMalloc(&Z, n * 4));
    CUDA_CHECK(cudaMalloc(&Y, n * 4));
    CUDA_CHECK(cudaMalloc(&bias, cols * 4));
    CUDA_CHECK(cudaMalloc(&Z64, n * 8));
    CUDA_CHECK(cudaMalloc(&Y64, n * 8));
    CUDA_CHECK(cudaMalloc(&bias64, cols * 8));

    // inputs between -6 and 6, where sigmoid and tanh change the most
    std::vector<float> hz(n), hb(cols);
    fill_uniform(hz.data(), n, 3, -6.0, 6.0);
    fill_uniform(hb.data(), cols, 4, -0.5, 0.5);
    std::vector<double> hz64(hz.begin(), hz.end());
    std::vector<double> hb64(hb.begin(), hb.end());
    CUDA_CHECK(cudaMemcpy(Z, hz.data(), n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(bias, hb.data(), cols * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(Z64, hz64.data(), n * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(bias64, hb64.data(), cols * 8, cudaMemcpyHostToDevice));

    std::vector<float> out(n);
    std::vector<double> exact(n);
    for (int act : {ACT_SIGMOID, ACT_TANH}) {
        // exact answer in fp64
        CUDA_CHECK(cudaMemcpy(Y64, Z64, n * 8, cudaMemcpyDeviceToDevice));
        launch_bias_act<double>(act, false, Y64, bias64, rows, cols, S);
        CUDA_CHECK(cudaStreamSynchronize(S));
        CUDA_CHECK(cudaMemcpy(exact.data(), Y64, n * 8, cudaMemcpyDeviceToHost));

        for (bool fast : {false, true}) {
            // the kernel works in place, so copy Z into Y before each run
            float ms = time_gpu_s(reps, S, [&] {
                CUDA_CHECK(cudaMemcpyAsync(Y, Z, n * 4, cudaMemcpyDeviceToDevice, S));
                launch_bias_act<float>(act, fast, Y, bias, rows, cols, S);
            });
            CUDA_CHECK(cudaStreamSynchronize(S));
            CUDA_CHECK(cudaMemcpy(out.data(), Y, n * 4, cudaMemcpyDeviceToHost));

            // time the copy alone so we can take it out
            float copyMs = time_gpu_s(reps, S, [&] {
                CUDA_CHECK(cudaMemcpyAsync(Y, Z, n * 4, cudaMemcpyDeviceToDevice, S));
            });
            float kernelMs = ms - copyMs;

            double err = 0;
            for (size_t i = 0; i < n; ++i) err = std::max(err, std::fabs(out[i] - exact[i]));

            const char* mathName = "ieee";
            if (fast) mathName = "sfu";
            report("activation_sfu", act_name(act), "fp32", rows, cfg("%s_%dx%d", mathName, rows, cols), kernelMs,
                   n / (kernelMs * 1e-3) / 1e9, "Gelem/s", err);
        }
    }

    cudaFree(Z);
    cudaFree(Y);
    cudaFree(bias);
    cudaFree(Z64);
    cudaFree(Y64);
    cudaFree(bias64);
}

// 7) bias gradient (column sums) done five ways
// 8) ReLU backward with and without an if
static void reductions(const std::vector<std::pair<int, int>>& shapes, int reps) {
    printf("\n--- column sums for the bias gradient + ReLU backward ---\n");
    for (auto shape : shapes) {
        int B = shape.first;       // rows (batch size)
        int N = shape.second;      // columns (layer width)
        size_t n = (size_t)B * N;

        float *dZ, *db, *A;
        CUDA_CHECK(cudaMalloc(&dZ, n * 4));
        CUDA_CHECK(cudaMalloc(&A, n * 4));
        CUDA_CHECK(cudaMalloc(&db, N * 4));
        std::vector<float> h(n);
        fill_dev(dZ, n, 9, &h);
        fill_dev(A, n, 10, nullptr);

        // exact column sums on the CPU
        std::vector<double> exact(N, 0.0);
        for (int r = 0; r < B; ++r) {
            for (int c = 0; c < N; ++c) exact[c] += h[(size_t)r * N + c];
        }

        std::vector<float> got(N);
        auto go = [&](const char* name, auto f) {
            float ms = time_gpu_s(reps, S, f);
            CUDA_CHECK(cudaMemcpy(got.data(), db, N * 4, cudaMemcpyDeviceToHost));
            double err = 0;
            for (int c = 0; c < N; ++c) err = std::max(err, std::fabs(got[c] - exact[c]));
            report("colsum", name, "fp32", B, cfg("%dx%d", B, N), ms, n * 4.0 / (ms * 1e-3) / 1e9, "GB/s", err);
        };

        // every element does an atomicAdd, so db has to start at zero
        go("atomic_per_element", [&] {
            CUDA_CHECK(cudaMemsetAsync(db, 0, N * 4, S));
            int blocks = std::min(ceil_div((int)n, 256), numSM * 32);
            colsum_atomic<float><<<blocks, 256, 0, S>>>(dZ, db, B, N);
        });
        // tree from Project 1, threads in a warp take different paths
        go("tree_divergent", [&] { colsum_tree<float, true><<<N, 256, 0, S>>>(dZ, db, B, N); });
        // packed tree, no divergence
        go("tree_sequential", [&] { colsum_tree<float, false><<<N, 256, 0, S>>>(dZ, db, B, N); });
        // one thread adds up a whole column
        go("thread_per_column", [&] { colsum_thread<float><<<ceil_div(N, 128), 128, 0, S>>>(dZ, db, B, N); });
        // 32 x 8 tiles + warp shuffles, the one used in training
        go("tiled_shuffle_1sync", [&] { colsum_tiled<float><<<ceil_div(N, 32), dim3(32, 8), 0, S>>>(dZ, db, B, N); });

        // ReLU backward: multiply by 0 or 1, or use an if
        int blocks = (int)std::min<size_t>((n + 255) / 256, 2048);
        float ms = time_gpu_s(reps, S, [&] { act_backward<float, ACT_RELU><<<blocks, 256, 0, S>>>(dZ, A, n); });
        report("relu_backward", "branchless_multiply", "fp32", B, cfg("%dx%d", B, N), ms,
               n * 12.0 / (ms * 1e-3) / 1e9, "GB/s", 0);
        ms = time_gpu_s(reps, S, [&] { relu_backward_branch<float><<<blocks, 256, 0, S>>>(dZ, A, n); });
        report("relu_backward", "if_branch", "fp32", B, cfg("%dx%d", B, N), ms,
               n * 12.0 / (ms * 1e-3) / 1e9, "GB/s", 0);

        cudaFree(dZ);
        cudaFree(A);
        cudaFree(db);
    }
}

// 9) SGD update: loop unrolling, float4 loads, and threads per block / blocks per grid
static void sgd_study(size_t n, int reps) {
    printf("\n--- SGD update over %zu parameters ---\n", n);

    float *W, *G, *V, *hyper;      // weights, gradients, momentum, settings
    CUDA_CHECK(cudaMalloc(&W, n * 4));
    CUDA_CHECK(cudaMalloc(&G, n * 4));
    CUDA_CHECK(cudaMalloc(&V, n * 4));
    CUDA_CHECK(cudaMalloc(&hyper, 16));
    fill_dev(W, n, 1, nullptr);
    fill_dev(G, n, 2, nullptr);
    CUDA_CHECK(cudaMemset(V, 0, n * 4));

    // learning rate, momentum, weight decay, unused
    float h[4] = {0.01f, 0.9f, 5e-4f, 0};
    CUDA_CHECK(cudaMemcpy(hyper, h, 16, cudaMemcpyHostToDevice));

    double bytes = n * 4.0 * 5;    // reads W, G, V and writes W, V
    int blocks = numSM * 8;        // 8 blocks per SM

    auto go = [&](const char* op, const char* name, const std::string& conf, auto f) {
        float ms = time_gpu_s(reps, S, f);
        report(op, name, "fp32", (int)(n / 1000), conf, ms, bytes / (ms * 1e-3) / 1e9, "GB/s", 0);
    };

    // U = how many updates each thread does per loop pass
    std::string conf = cfg("blk%d_thr256", blocks);
    go("sgd_unroll", "U1", conf, [&] { sgd_momentum<float, 1><<<blocks, 256, 0, S>>>(W, G, V, n, hyper); });
    go("sgd_unroll", "U2", conf, [&] { sgd_momentum<float, 2><<<blocks, 256, 0, S>>>(W, G, V, n, hyper); });
    go("sgd_unroll", "U4", conf, [&] { sgd_momentum<float, 4><<<blocks, 256, 0, S>>>(W, G, V, n, hyper); });
    go("sgd_unroll", "U8", conf, [&] { sgd_momentum<float, 8><<<blocks, 256, 0, S>>>(W, G, V, n, hyper); });
    // float4 = 4 floats per load
    go("sgd_unroll", "float4", conf, [&] {
        sgd_momentum_vec4<<<blocks, 256, 0, S>>>((float4*)W, (const float4*)G, (float4*)V, n / 4, hyper);
    });

    // every mix of threads per block and blocks per SM
    for (int threads : {64, 128, 256, 512, 1024}) {
        for (int perSM : {1, 2, 4, 8, 16, 32, 0}) {
            int numBlocks = perSM * numSM;
            if (perSM == 0) {
                // 0 means: enough blocks for one thread per float4
                numBlocks = (int)std::min<size_t>((n / 4 + threads - 1) / threads, 1 << 30);
            }
            go("sgd_grid", "float4", cfg("thr%d_blk%d", threads, numBlocks), [&] {
                sgd_momentum_vec4<<<numBlocks, threads, 0, S>>>((float4*)W, (const float4*)G, (float4*)V, n / 4, hyper);
            });
        }
    }

    cudaFree(W);
    cudaFree(G);
    cudaFree(V);
    cudaFree(hyper);
}

// times one training step of a network on random CIFAR-sized images
// graph = replay a CUDA graph, syncEveryStep = make the CPU wait after every step
template <typename T>
static float time_step(FnnConfig cfg, int B, int reps, bool graph, bool syncEveryStep, const GpuSet& g, const Norm& nm) {
    Fnn<T> net(cfg, B, 1);

    auto oneStep = [&] {
        CUDA_CHECK(cudaMemsetAsync(net.dStep, 0, sizeof(int), net.st));   // always batch 0, fine for timing
        if (graph) net.step_graph();
        else net.train_step(g, nm, 1, 7, B);
        if (syncEveryStep) {
            double loss;
            int correct;
            net.read_counters(loss, correct);   // this makes the CPU wait for the GPU
        }
    };

    if (graph) net.capture(g, nm, 1, 7, B);    // record the graph once
    return time_gpu_s(reps, net.st, oneStep);
}

// counts the kernels in one training step
static int launches_per_step(const FnnConfig& c) {
    int L = (int)c.sizes.size() - 1;           // number of layers
    int n = 1 + L + 1 + 1 + 1;                 // gather, L forward GEMMs, softmax, SGD, step counter
    n += L * 2 + (L - 1);                      // dW GEMM + bias sum per layer, dX GEMM for all but the first
    if (!c.fused) n += L + (L - 1);            // separate bias + activation and f' kernels
    if (c.softmax == SM_UNFUSED) n += 2;       // softmax split into 3 kernels
    if (c.explicitT) n += L + (L - 1);         // transposed copies
    if (c.colsum == CS_ATOMIC) n += L;         // memsets before the atomics
    return n;
}

// 10) whole training steps: hidden-layer width, batch size, and one switch at a time
static void step_study(bool quick, int reps, int cpuMax) {
    printf("\n--- training step: size, batch and variants ---\n");

    // random CIFAR-sized images, kept on the GPU
    Dataset syn = make_synthetic(8192, 3, 32, 32, 5);
    Norm nm = channel_stats(syn);
    upload_norm(nm);
    GpuSet g;
    upload_set(syn, g);

    // network 3072 - H - 10 with batch 128, for growing H
    std::vector<int> widths = {256, 512, 1024, 2048, 4096, 8192, 16384};
    if (quick) widths = {256, 512, 1024};
    for (int H : widths) {
        FnnConfig c;
        c.sizes = {3072, H, 10};
        double flop = 6.0 * 128 * (3072.0 * H + H * 10.0);   // forward + two backward GEMMs

        float ms = time_step<float>(c, 128, reps, true, false, g, nm);
        report("step_size", "gpu_graph", "fp32", H, sizes_str(c.sizes), ms, flop / (ms * 1e-3) / 1e9, "GFLOPS", 0);

        if (H <= 4096) {
            ms = time_step<double>(c, 128, std::max(2, reps / 2), true, false, g, nm);
            report("step_size", "gpu_graph", "fp64", H, sizes_str(c.sizes), ms, flop / (ms * 1e-3) / 1e9, "GFLOPS", 0);
        }

        // the same step on the CPU, with the same starting weights
        if (H <= cpuMax) {
            CpuFnn<float> cpu(c.sizes, ACT_RELU, 128);
            cpu.set_params(init_params(make_layout(c.sizes), ACT_RELU, 1));
            std::vector<float> X(128 * 3072);
            std::vector<int> y(128), perm(syn.n);
            for (int i = 0; i < syn.n; ++i) perm[i] = i;

            auto cpuStep = [&] {
                cpu_gather(syn, perm.data(), 0, 128, nm, 1, 7, X.data(), y.data());
                cpu.forward(X.data(), 128);
                int correct;
                cpu.loss(y.data(), 128, true, correct);
                cpu.backward(128);
                cpu.update(0.01f, 0.9f, 5e-4f);
            };
            cpuStep();                         // warm-up
            CpuTimer t;
            t.start();
            for (int r = 0; r < 3; ++r) cpuStep();
            double cms = t.stop() / 3;
            report("step_size", "cpu_openmp", "fp32", H, sizes_str(c.sizes), cms, flop / (cms * 1e-3) / 1e9, "GFLOPS", 0);
        }
    }

    // the CIFAR-10 network with different batch sizes
    FnnConfig base;
    base.sizes = {3072, 1024, 512, 10};
    double flopPerImage = 6.0 * (3072.0 * 1024 + 1024.0 * 512 + 512.0 * 10);
    std::vector<int> batches = {16, 32, 64, 128, 256, 512, 1024, 2048};
    if (quick) batches = {32, 128};
    for (int B : batches) {
        float ms = time_step<float>(base, B, reps, true, false, g, nm);
        double gf = flopPerImage * B / (ms * 1e-3) / 1e9;
        report("step_batch", "gpu_graph", "fp32", B, cfg("%s_%.0fGFLOPS", sizes_str(base.sizes).c_str(), gf), ms,
               B / (ms * 1e-3), "img/s", 0);
    }

    // change one thing at a time, everything else stays at the default (batch 128)
    auto variant = [&](const char* name, FnnConfig c, bool graph, bool sync) {
        float ms = time_step<float>(c, 128, reps, graph, sync, g, nm);
        report("step_variant", name, "fp32", 128, cfg("%d_launches", launches_per_step(c)), ms,
               128 / (ms * 1e-3), "img/s", 0);
    };

    variant("default_graph", base, true, false);
    variant("no_graph", base, false, false);
    variant("no_graph_sync_every_step", base, false, true);

    for (int algo : {GEMM_NAIVE, GEMM_TILED16, GEMM_TILED32, GEMM_RB64, GEMM_RB128}) {
        FnnConfig c = base;
        c.gemm = algo;
        variant(cfg("gemm_%s", gemm_name(algo)).c_str(), c, true, false);
    }

    FnnConfig c = base;
    c.fused = false;                           // bias + activation in their own kernels
    variant("unfused_bias_act", c, true, false);

    c = base;
    c.explicitT = true;                        // transposed copies instead of transposed loads
    variant("explicit_transpose", c, true, false);

    c = base;
    c.softmax = SM_THREAD;                     // one thread per row instead of one warp
    variant("softmax_thread_per_row", c, true, false);
    c.softmax = SM_UNFUSED;                    // softmax, gradient and loss as 3 kernels
    variant("softmax_unfused", c, true, false);

    c = base;
    c.colsum = CS_ATOMIC;                      // bias gradient with atomics
    variant("colsum_atomic", c, true, false);
    c.colsum = CS_TREE_DIV;                    // bias gradient with the divergent tree
    variant("colsum_tree_divergent", c, true, false);

    c = base;
    c.sgdVec4 = false;                         // plain SGD, no float4 and no unrolling
    c.sgdU = 1;
    variant("sgd_scalar_U1", c, true, false);

    c = base;
    c.act = ACT_SIGMOID;                       // sigmoid with accurate math
    variant("sigmoid_ieee", c, true, false);
    c.fast = true;                             // sigmoid with the SFUs
    variant("sigmoid_sfu", c, true, false);

    free_set(g);
}

// 11) CPU/GPU parallelism: who builds the batches, and do the CPU and GPU work at the same time
static void pipeline_study(int n, int reps) {
    printf("\n--- data pipeline (one epoch of %d images, batch 128) ---\n", n);

    Dataset syn = make_synthetic(n, 3, 32, 32, 9);
    Norm nm = channel_stats(syn);
    upload_norm(nm);
    GpuSet g;
    upload_set(syn, g);

    FnnConfig c;
    c.sizes = {3072, 1024, 512, 10};
    const int B = 128;
    const int steps = n / B;                   // steps in one epoch
    Fnn<float> net(c, B, 1);
    HostPipe<float> hp(B, syn.D);              // pinned CPU buffers for batches built on the CPU
    std::vector<int> perm(n);
    for (int i = 0; i < n; ++i) perm[i] = i;
    net.capture(g, nm, 1, 3, B);

    // mode 0: GPU builds every batch itself
    // mode 1: CPU builds the next batch while the GPU trains on this one
    // mode 2: CPU builds each batch while the GPU waits
    auto epoch = [&](int mode) {
        net.reset_counters();
        CpuTimer t;
        t.start();
        if (mode == 0) {
            for (int s = 0; s < steps; ++s) net.step_graph();
        } else {
            bool overlap = (mode == 1);
            run_epoch_host(net, syn, perm.data(), nm, 1, 3, B, hp, overlap);
        }
        CUDA_CHECK(cudaStreamSynchronize(net.st));
        return t.stop();
    };

    const char* names[] = {"gpu_resident_gather_graph", "cpu_builds_batches_overlapped", "cpu_builds_batches_no_overlap"};
    for (int mode = 0; mode < 3; ++mode) {
        epoch(mode);                           // warm-up
        double best = 1e30;
        for (int r = 0; r < reps; ++r) best = std::min(best, epoch(mode));   // keep the fastest run
        report("pipeline", names[mode], "fp32", n, cfg("%d_steps", steps), best, n / (best * 1e-3), "img/s", 0);
    }

    // how long the CPU part alone takes
    std::vector<float> X((size_t)B * syn.D);
    std::vector<int> y(B);
    CpuTimer t;
    t.start();
    for (int s = 0; s < steps; ++s) cpu_gather(syn, perm.data(), s, B, nm, 1, 3, X.data(), y.data());
    double ms = t.stop();
    report("pipeline", "cpu_batch_building_only", "fp32", n, cfg("%d_steps", steps), ms, n / (ms * 1e-3), "img/s", 0);

    free_set(g);
}

// 12) the biggest networks that fit in memory: the widest hidden layer, and the largest batch
static void max_size() {
    printf("\n--- largest network / batch that fits in memory ---\n");
    size_t freeB, totalB;
    CUDA_CHECK(cudaMemGetInfo(&freeB, &totalB));
    double budget = 0.80 * freeB;              // leave 20% for the system

    Dataset syn = make_synthetic(64, 3, 32, 32, 2);
    Norm nm = channel_stats(syn);
    upload_norm(nm);

    // widest hidden layer: network 3072 - H - 10 with batch 32
    {
        int B = 32;
        // each hidden neuron needs its weights, gradients and momentum, plus its activations
        double bytesPerNeuron = 3.0 * 4 * (3072.0 + 10 + 1) + 2.0 * 4 * B;
        int H = (int)((budget - 4.0 * B * 3072 * 2) / bytesPerNeuron);
        H = H / 256 * 256;                     // round down to a multiple of 256

        FnnConfig c;
        c.sizes = {3072, H, 10};
        GpuSet g;
        upload_set(syn, g);
        double mb = make_layout(c.sizes).total * 12.0 / 1048576.0;   // weights + grads + momentum
        printf("# widest hidden layer: H = %d (%.0f MB of weights + grads + momentum, %.0f MB free)\n",
               H, mb, freeB / 1048576.0);

        float ms = time_step<float>(c, B, 1, false, false, g, nm);
        double flop = 6.0 * B * (3072.0 * H + H * 10.0);
        report("maxsize", "widest_layer", "fp32", H, cfg("%s_B%d_%.0fMB", sizes_str(c.sizes).c_str(), B, mb), ms,
               flop / (ms * 1e-3) / 1e9, "GFLOPS", 0);
        free_set(g);
    }

    // largest batch for the CIFAR-10 network
    {
        FnnConfig c;
        c.sizes = {3072, 1024, 512, 10};
        double bytesPerImage = 4.0 * (3072 * 2.0 + 1024 * 2 + 512 * 2 + 10 * 3) + 3072 + 8;
        CUDA_CHECK(cudaMemGetInfo(&freeB, &totalB));
        int B = (int)(0.6 * freeB / bytesPerImage);   // only 60%, the CPU copy of the images uses the same memory
        B = B / 1024 * 1024;                   // round down to a multiple of 1024

        Dataset big = make_synthetic(B, 3, 32, 32, 4);
        GpuSet g;
        upload_set(big, g);
        printf("# largest batch: B = %d\n", B);

        float ms = time_step<float>(c, B, 1, false, false, g, nm);
        double flopPerImage = 6.0 * (3072.0 * 1024 + 1024.0 * 512 + 512.0 * 10);
        double gf = flopPerImage * B / (ms * 1e-3) / 1e9;
        report("maxsize", "largest_batch", "fp32", B, cfg("%s_%.0fGFLOPS", sizes_str(c.sizes).c_str(), gf), ms,
               B / (ms * 1e-3), "img/s", 0);
        free_set(g);
    }
}

int main(int argc, char** argv) {
    // default sizes, CPU version up to 1024
    Options o = parse_options(argc, argv, {256, 512, 1024, 2048, 4096, 8192}, 1024);
    print_header("FNN BENCHMARKS (kernels, launch settings, training steps, pipeline, max size)");
    print_device_info();

    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    numSM = p.multiProcessorCount;
    CUDA_CHECK(cudaStreamCreateWithFlags(&S, cudaStreamNonBlocking));
    print_kernels();

    // quick mode uses smaller sizes everywhere
    int configN = 2048;
    std::vector<int> softmaxBatches = {128, 1024, 8192, 65536};
    int activationRows = 4096;
    std::vector<std::pair<int, int>> colsumShapes = {{128, 10}, {128, 512}, {128, 1024}, {1024, 1024}, {8192, 512}};
    int pipelineImages = 20480;
    if (o.quick) {
        configN = 512;
        softmaxBatches = {128, 1024};
        activationRows = 256;
        colsumShapes = {{128, 10}, {128, 1024}};
        pipelineImages = 2560;
    }

    gemm_sizes(o.sizes, o.reps, o.cpuMax);              // 1) time vs matrix size
    gemm_configs(configN, o.reps);                      // 2) launch settings
    gemm_transpose_fusion(128, 3072, 1024, o.reps);     // 3, 4) first CIFAR-10 layer
    gemm_transpose_fusion(512, 1024, 512, o.reps);      //       second layer, bigger batch
    softmax_study(softmaxBatches, 10, o.reps);          // 5) softmax versions
    sfu_activation(activationRows, 1024, o.reps);       // 6) SFU vs IEEE
    reductions(colsumShapes, o.reps);                   // 7, 8) column sums and ReLU backward

    size_t numParams = make_layout({3072, 1024, 512, 10}).total;
    sgd_study(numParams, o.reps);                       // 9) SGD update

    step_study(o.quick, o.reps, std::min(o.cpuMax, 1024));          // 10) whole training steps
    pipeline_study(pipelineImages, std::max(1, std::min(o.reps, 3))); // 11) CPU/GPU pipeline
    if (o.probeMax) max_size();                         // 12) only with --max
    return 0;
}
