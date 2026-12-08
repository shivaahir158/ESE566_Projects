#include "infer_kernels.cuh"

// how many checks passed and failed
static int g_pass = 0;
static int g_fail = 0;

// prints PASS or FAIL for one check: it passes if err <= tol (NaN always fails)
static void verdict(const char* what, const std::string& detail, double err, double tol) {
    bool ok = (err <= tol) && !std::isnan(err);
    const char* result = "FAIL";
    if (ok) {
        g_pass++;
        result = "PASS";
    } else {
        g_fail++;
    }
    printf("  %-5s %-16s %-46s err = %.3e  (tol %.1e)\n", result, what, detail.c_str(), err, tol);
    fflush(stdout);
}

// copies a CPU vector to a new GPU buffer
template <typename T>
static T* to_dev(const std::vector<T>& h) {
    T* d;
    CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(T) + 16));
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

// waits for the GPU, then copies n values back to the CPU
template <typename T>
static std::vector<T> to_host(const T* d, size_t n) {
    std::vector<T> h(n);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

static double cpu_activate(int act, double z) {
    return cpu_act<double>(act, z);
}

// every GEMM kernel, for normal, A^T B and A B^T inputs, plus the forward and backward epilogues
template <typename T>
static void check_gemm(int M, int N, int K) {
    const char* P = prec_name(T());
    cudaStream_t s = 0;

    for (int ta = 0; ta <= 1; ++ta) {
        for (int tb = 0; tb <= 1; ++tb) {
            if (ta && tb) continue;            // the network never needs both transposed

            // random inputs
            std::vector<T> a((size_t)M * K), b((size_t)K * N), bias(N), aux((size_t)M * N);
            fill_uniform(a.data(), a.size(), 1 + M, -1.0, 1.0);
            fill_uniform(b.data(), b.size(), 2 + N, -1.0, 1.0);
            fill_uniform(bias.data(), N, 3, -1.0, 1.0);
            fill_uniform(aux.data(), aux.size(), 4, 0.0, 1.0);   // looks like layer outputs
            for (size_t i = 0; i < aux.size(); i += 3) aux[i] = 0;   // some zeros, like after ReLU

            // the exact answer, in double on the CPU
            std::vector<double> ref((size_t)M * N);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0;
                    for (int k = 0; k < K; ++k) {
                        double x, y;
                        if (ta) x = a[(size_t)k * M + m];
                        else x = a[(size_t)m * K + k];
                        if (tb) y = b[(size_t)n * K + k];
                        else y = b[(size_t)k * N + n];
                        acc += x * y;
                    }
                    ref[(size_t)m * N + n] = acc;
                }
            }

            T* dA = to_dev(a);
            T* dB = to_dev(b);
            T* dBias = to_dev(bias);
            T* dAux = to_dev(aux);
            T* dC;
            CUDA_CHECK(cudaMalloc(&dC, (size_t)M * N * sizeof(T)));

            // rounding error grows with K
            double tol = 1e-12 * K;
            if (sizeof(T) == 4) tol = 2e-6 * K;

            const char* kind = "NN";
            if (ta) kind = "TN (A^T B)";
            if (tb) kind = "NT (A B^T)";

            // plain multiply with every kernel
            for (int algo = GEMM_NAIVE; algo <= GEMM_RB128; ++algo) {
                if (sizeof(T) == 8 && algo == GEMM_RB128) continue;   // not used for doubles
                CUDA_CHECK(cudaMemset(dC, 0, (size_t)M * N * sizeof(T)));
                if (!ta && !tb) gemm_launch<T, ACT_NONE, false, false, false, false>(algo, dA, dB, dC, nullptr, nullptr, M, N, K, s);
                if (ta) gemm_launch<T, ACT_NONE, false, false, true, false>(algo, dA, dB, dC, nullptr, nullptr, M, N, K, s);
                if (tb) gemm_launch<T, ACT_NONE, false, false, false, true>(algo, dA, dB, dC, nullptr, nullptr, M, N, K, s);
                KERNEL_CHECK();

                std::vector<T> c = to_host(dC, (size_t)M * N);
                double err = 0;
                for (size_t i = 0; i < c.size(); ++i) err = std::max(err, std::fabs(c[i] - ref[i]));
                verdict("gemm", cfg("%s %s %s %dx%dx%d", gemm_name(algo), kind, P, M, N, K), err, tol);
            }

            // forward: bias + activation done inside the GEMM
            if (!ta && !tb) {
                for (int act : {ACT_RELU, ACT_SIGMOID, ACT_TANH}) {
                    for (int fast = 0; fast <= 1; ++fast) {
                        if (fast && (act == ACT_RELU || sizeof(T) == 8)) continue;   // no SFU version for these
                        gemm_forward<T>(GEMM_AUTO, act, fast, dA, dB, dC, dBias, M, N, K, s);
                        std::vector<T> c = to_host(dC, (size_t)M * N);

                        double err = 0;
                        for (int m = 0; m < M; ++m) {
                            for (int n = 0; n < N; ++n) {
                                double want = cpu_activate(act, ref[(size_t)m * N + n] + bias[n]);
                                err = std::max(err, std::fabs(c[(size_t)m * N + n] - want));
                            }
                        }

                        double t = tol;
                        const char* sfu = "";
                        if (fast) {
                            t = tol + 1e-5;            // the SFU is a little less exact
                            sfu = " SFU";
                        }
                        verdict("gemm+bias+act", cfg("%s%s %s", act_name(act), sfu, P), err, t);
                    }
                }
            }

            // backward: multiplied by f'(A) inside the GEMM
            if (tb) {
                for (int act : {ACT_RELU, ACT_SIGMOID, ACT_TANH}) {
                    gemm_backward_dx<T, true>(GEMM_AUTO, act, dA, dB, dC, dAux, M, N, K, s);
                    std::vector<T> c = to_host(dC, (size_t)M * N);
                    double err = 0;
                    for (size_t i = 0; i < c.size(); ++i) {
                        double want = ref[i] * cpu_deriv<double>(act, aux[i]);
                        err = std::max(err, std::fabs(c[i] - want));
                    }
                    verdict("gemm*f'(A)", cfg("%s %s", act_name(act), P), err, tol);
                }
            }

            cudaFree(dA);
            cudaFree(dB);
            cudaFree(dBias);
            cudaFree(dAux);
            cudaFree(dC);
        }
    }
}

// the rectangular transpose must give back exactly the same numbers
static void check_transpose(int rows, int cols) {
    std::vector<float> a((size_t)rows * cols);
    fill_uniform(a.data(), a.size(), 9);
    float* dA = to_dev(a);
    float* dT;
    CUDA_CHECK(cudaMalloc(&dT, a.size() * 4));
    launch_transpose<float>(dA, dT, rows, cols, 0);
    std::vector<float> t = to_host(dT, a.size());

    double err = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            err = std::max(err, (double)std::fabs(t[(size_t)c * rows + r] - a[(size_t)r * cols + c]));
        }
    }
    verdict("transpose_rect", cfg("%d x %d", rows, cols), err, 0);
    cudaFree(dA);
    cudaFree(dT);
}

// the four softmax / loss versions: gradient, loss and number of correct guesses
static void check_softmax(int B, int C) {
    std::vector<float> z((size_t)B * C);
    fill_uniform(z.data(), z.size(), 5, -6.0, 6.0);
    std::vector<int> y(B);
    for (int i = 0; i < B; ++i) y[i] = (int)(mix64(i + 3) % C);

    // the CPU answer
    std::vector<double> grad((size_t)B * C);
    double loss = 0;
    int correct = 0;
    for (int r = 0; r < B; ++r) {
        const float* zr = &z[(size_t)r * C];
        int best = 0;
        for (int c = 1; c < C; ++c) {
            if (zr[c] > zr[best]) best = c;
        }
        double maxZ = zr[best];
        double sum = 0;
        for (int c = 0; c < C; ++c) sum += std::exp(zr[c] - maxZ);
        loss += std::log(sum) + maxZ - zr[y[r]];
        if (best == y[r]) correct++;
        for (int c = 0; c < C; ++c) {
            grad[(size_t)r * C + c] = (std::exp(zr[c] - maxZ) / sum - (c == y[r])) / B;
        }
    }

    float* dZ = to_dev(z);
    int* dY = to_dev(y);
    float *dG, *dP;
    double* dL;
    int* dC;
    CUDA_CHECK(cudaMalloc(&dG, z.size() * 4));
    CUDA_CHECK(cudaMalloc(&dP, z.size() * 4));
    CUDA_CHECK(cudaMalloc(&dL, 8));
    CUDA_CHECK(cudaMalloc(&dC, 4));

    const char* names[] = {"warp per row", "thread per row", "3 separate kernels", "warp per row SFU"};
    for (int v = 0; v < 4; ++v) {
        CUDA_CHECK(cudaMemset(dL, 0, 8));
        CUDA_CHECK(cudaMemset(dC, 0, 4));
        float scale = 1.0f / B;
        if (v == 0) softmax_xent_warp<float, false><<<ceil_div(B, 8), 256>>>(dZ, dY, dG, dL, dC, B, C, scale);
        if (v == 1) softmax_xent_thread<float, false><<<ceil_div(B, 128), 128>>>(dZ, dY, dG, dL, dC, B, C, scale);
        if (v == 2) {
            softmax_rows<float, false><<<ceil_div(B, 128), 128>>>(dZ, dP, B, C);
            xent_grad<float><<<ceil_div(B * C, 256), 256>>>(dP, dY, dG, B, C, scale);
            xent_loss<float><<<ceil_div(B, 128), 128>>>(dP, dY, dL, dC, B, C);
        }
        if (v == 3) softmax_xent_warp<float, true><<<ceil_div(B, 8), 256>>>(dZ, dY, dG, dL, dC, B, C, scale);
        KERNEL_CHECK();

        std::vector<float> got = to_host(dG, z.size());
        double gpuLoss = to_host(dL, 1)[0];
        int gpuCorrect = to_host(dC, 1)[0];

        double err = 0;
        for (size_t i = 0; i < got.size(); ++i) err = std::max(err, std::fabs(got[i] - grad[i]));
        double tol = 1e-7;
        if (v == 3) tol = 1e-6;                // SFU version
        verdict("softmax grad", cfg("%s B=%d C=%d", names[v], B, C), err, tol);
        verdict("softmax loss", cfg("%s (relative)", names[v]), std::fabs(gpuLoss - loss) / loss, 1e-5);
        verdict("softmax correct", cfg("%s (count)", names[v]), std::abs(gpuCorrect - correct), 0);
    }

    cudaFree(dZ);
    cudaFree(dG);
    cudaFree(dP);
    cudaFree(dY);
    cudaFree(dL);
    cudaFree(dC);
}

// the five bias-gradient (column sum) versions
static void check_colsum(int B, int N) {
    std::vector<float> z((size_t)B * N);
    fill_uniform(z.data(), z.size(), 6);
    std::vector<double> ref(N, 0);
    for (int r = 0; r < B; ++r) {
        for (int c = 0; c < N; ++c) ref[c] += z[(size_t)r * N + c];
    }

    float* dZ = to_dev(z);
    float* db;
    CUDA_CHECK(cudaMalloc(&db, N * 4));

    const char* names[] = {"tiled + shuffles", "thread per column", "atomics", "tree", "tree (divergent)"};
    for (int v = 0; v < 5; ++v) {
        CUDA_CHECK(cudaMemset(db, 0, N * 4));
        if (v == 0) colsum_tiled<float><<<ceil_div(N, 32), dim3(32, 8)>>>(dZ, db, B, N);
        if (v == 1) colsum_thread<float><<<ceil_div(N, 128), 128>>>(dZ, db, B, N);
        if (v == 2) colsum_atomic<float><<<64, 256>>>(dZ, db, B, N);
        if (v == 3) colsum_tree<float, false><<<N, 256>>>(dZ, db, B, N);
        if (v == 4) colsum_tree<float, true><<<N, 256>>>(dZ, db, B, N);
        KERNEL_CHECK();

        std::vector<float> got = to_host(db, N);
        double err = 0;
        for (int c = 0; c < N; ++c) err = std::max(err, std::fabs(got[c] - ref[c]));
        verdict("bias gradient", cfg("%s %dx%d", names[v], B, N), err, 1e-6 * B);
    }
    cudaFree(dZ);
    cudaFree(db);
}

// the five SGD versions (different unrolling and float4) against the formula on the CPU
static void check_sgd(size_t n) {
    std::vector<float> w(n), g(n), v(n);
    fill_uniform(w.data(), n, 1);
    fill_uniform(g.data(), n, 2);
    fill_uniform(v.data(), n, 3, -0.1, 0.1);

    // learning rate 0.05, momentum 0.9, weight decay 0.001
    std::vector<double> wantW(n), wantV(n);
    for (size_t i = 0; i < n; ++i) {
        wantV[i] = 0.9f * v[i] - 0.05f * (g[i] + 1e-3f * w[i]);
        wantW[i] = w[i] + wantV[i];
    }
    std::vector<float> hyper = {0.05f, 0.9f, 1e-3f, 0};
    float* dH = to_dev(hyper);

    const char* names[] = {"U=1", "U=2", "U=4", "U=8", "float4"};
    for (int var = 0; var < 5; ++var) {
        float* dW = to_dev(w);
        float* dG = to_dev(g);
        float* dV = to_dev(v);
        if (var == 0) sgd_momentum<float, 1><<<16, 256>>>(dW, dG, dV, n, dH);
        if (var == 1) sgd_momentum<float, 2><<<16, 256>>>(dW, dG, dV, n, dH);
        if (var == 2) sgd_momentum<float, 4><<<16, 256>>>(dW, dG, dV, n, dH);
        if (var == 3) sgd_momentum<float, 8><<<16, 256>>>(dW, dG, dV, n, dH);
        if (var == 4) sgd_momentum_vec4<<<16, 256>>>((float4*)dW, (const float4*)dG, (float4*)dV, n / 4, dH);
        KERNEL_CHECK();

        std::vector<float> gotW = to_host(dW, n);
        std::vector<float> gotV = to_host(dV, n);
        double err = 0;
        for (size_t i = 0; i < n; ++i) {
            err = std::max(err, std::fabs(gotW[i] - wantW[i]));
            err = std::max(err, std::fabs(gotV[i] - wantV[i]));
        }
        verdict("sgd momentum", cfg("%s n=%zu", names[var], n), err, 1e-6);
        cudaFree(dW);
        cudaFree(dG);
        cudaFree(dV);
    }
    cudaFree(dH);
}

// GPU batch building vs the CPU version, including the random flips
static void check_gather() {
    Dataset d = make_synthetic(300, 3, 8, 8, 4);
    Norm nm = channel_stats(d);
    upload_norm(nm);
    GpuSet g;
    upload_set(d, g);

    // some mixed-up order of the images
    std::vector<int> perm(d.n);
    for (int i = 0; i < d.n; ++i) perm[i] = (i * 7) % d.n;
    CUDA_CHECK(cudaMemcpy(g.perm, perm.data(), d.n * 4, cudaMemcpyHostToDevice));

    int B = 32;
    int step = 3;
    std::vector<int> stepVec(1, step);
    int* dStep = to_dev(stepVec);
    float* dX;
    int* dY;
    CUDA_CHECK(cudaMalloc(&dX, (size_t)B * d.D * 4));
    CUDA_CHECK(cudaMalloc(&dY, B * 4));
    gather_batch<float><<<32, 256>>>(g.X, g.Y, g.perm, dStep, B, d.D, d.hw(), d.width, nm.dMean, nm.dInv, 1, 99, dX, dY);
    KERNEL_CHECK();

    std::vector<float> gpuX = to_host(dX, (size_t)B * d.D);
    std::vector<int> gpuY = to_host(dY, B);
    std::vector<float> cpuX((size_t)B * d.D);
    std::vector<int> cpuY(B);
    cpu_gather(d, perm.data(), step, B, nm, 1, 99, cpuX.data(), cpuY.data());

    double err = 0;
    for (size_t i = 0; i < gpuX.size(); ++i) err = std::max(err, (double)std::fabs(gpuX[i] - cpuX[i]));
    int wrongLabels = 0;
    for (int i = 0; i < B; ++i) {
        if (gpuY[i] != cpuY[i]) wrongLabels++;
    }
    verdict("gather_batch", "pixels with random flips vs CPU", err, 1e-5);
    verdict("gather_batch", "labels vs CPU", wrongLabels, 0);

    cudaFree(dStep);
    cudaFree(dX);
    cudaFree(dY);
    free_set(g);
}

// 3 whole training steps on the GPU vs the CPU network, starting from the same weights.
// Checks the gradients and the weights afterwards, for one combination of kernel options.
template <typename T>
static void check_step(int act, int gemm, bool fused, bool explicitT, int softmax, int colsum, bool graph) {
    Dataset d = make_synthetic(256, 3, 8, 8, 8);
    Norm nm = channel_stats(d);
    upload_norm(nm);
    GpuSet g;
    upload_set(d, g);

    // a small network with odd sizes, so the edges of the tiles get tested too
    FnnConfig c;
    c.sizes = {192, 70, 33, 10};
    c.act = act;
    c.gemm = gemm;
    c.fused = fused;
    c.explicitT = explicitT;
    c.softmax = softmax;
    c.colsum = colsum;
    c.lr = 0.05f;
    const int B = 40;

    // same starting weights on the GPU and the CPU
    Fnn<T> net(c, B, 3);
    std::vector<float> p0 = net.get_params();
    for (size_t i = 0; i < p0.size(); i += 7) p0[i] += 0.01f;   // so the biases are not all zero
    net.set_params(p0);
    CpuFnn<double> cpu(c.sizes, act, B);
    cpu.set_params(p0);

    std::vector<int> perm(d.n);
    for (int i = 0; i < d.n; ++i) perm[i] = i;
    if (graph) net.capture(g, nm, 1, 5, B);

    std::vector<double> X((size_t)B * d.D);
    std::vector<int> y(B);
    const int steps = 3;
    for (int s = 0; s < steps; ++s) {
        if (graph) net.step_graph();
        else net.train_step(g, nm, 1, 5, B);

        cpu_gather(d, perm.data(), s, B, nm, 1, 5, X.data(), y.data());
        cpu.forward(X.data(), B);
        int correct;
        cpu.loss(y.data(), B, true, correct);
        cpu.backward(B);
        cpu.update(c.lr, c.momentum, c.wd);
    }

    // compare the gradients of the last step and the weights after all 3 steps
    std::vector<T> gpuGrads((size_t)net.lay.total);
    CUDA_CHECK(cudaStreamSynchronize(net.st));
    CUDA_CHECK(cudaMemcpy(gpuGrads.data(), net.grads, gpuGrads.size() * sizeof(T), cudaMemcpyDeviceToHost));
    std::vector<float> gpuParams = net.get_params();

    double gradErr = 0;
    double gradMax = 0;
    double paramErr = 0;
    for (size_t i = 0; i < gpuGrads.size(); ++i) {
        gradErr = std::max(gradErr, std::fabs((double)gpuGrads[i] - cpu.g[i]));
        gradMax = std::max(gradMax, std::fabs(cpu.g[i]));
        paramErr = std::max(paramErr, std::fabs((double)gpuParams[i] - cpu.p[i]));
    }

    double tol = 1e-6;                         // fp64 inputs are built in fp32, so 1 float rounding step can show up
    if (sizeof(T) == 4) tol = 2e-5;
    std::string detail = cfg("%s %s %s fused=%d T=%d sm=%d cs=%d graph=%d", prec_name(T()), act_name(act),
                             gemm_name(gemm), (int)fused, (int)explicitT, softmax, colsum, (int)graph);
    verdict("train step grads", detail, gradErr / std::max(gradMax, 1e-30), tol);

    double paramTol = 1e-6;
    if (sizeof(T) == 4) paramTol = 2e-6;       // the weights are stored as float either way
    verdict("train step params", "after 3 SGD steps", paramErr, paramTol);
    free_set(g);
}

// backpropagation vs a numerical gradient: (loss(w + h) - loss(w - h)) / 2h, all in fp64
static void check_numeric_gradient(int act) {
    Dataset d = make_synthetic(64, 1, 6, 6, 3);
    Norm nm = channel_stats(d);
    upload_norm(nm);
    GpuSet g;
    upload_set(d, g);

    FnnConfig c;
    c.sizes = {36, 17, 9, 10};
    c.act = act;
    c.wd = 0;
    const int B = 16;
    Fnn<double> net(c, B, 11);

    // move some weights a little so the biases are not all zero
    std::vector<double> p((size_t)net.lay.total);
    CUDA_CHECK(cudaMemcpy(p.data(), net.params, p.size() * 8, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < p.size(); i += 5) p[i] += 0.05;
    CUDA_CHECK(cudaMemcpy(net.params, p.data(), p.size() * 8, cudaMemcpyHostToDevice));

    // average loss on the first batch with the current weights
    auto loss_now = [&]() {
        CUDA_CHECK(cudaMemsetAsync(net.dLoss, 0, 8, net.st));
        net.gather(g, g.perm, nullptr, nm, 0, 0, B);
        net.forward(net.A[0], B);
        net.loss(net.labels, B, false);
        double l;
        int correct;
        net.read_counters(l, correct);
        return l / B;
    };

    // the gradient from backpropagation
    net.gather(g, g.perm, nullptr, nm, 0, 0, B);
    net.forward(net.A[0], B);
    net.loss(net.labels, B, true);
    net.backward(B);
    std::vector<double> grad((size_t)net.lay.total);
    CUDA_CHECK(cudaStreamSynchronize(net.st));
    CUDA_CHECK(cudaMemcpy(grad.data(), net.grads, grad.size() * 8, cudaMemcpyDeviceToHost));

    // compare it with the numerical gradient for 40 random weights and biases
    double worst = 0;
    Lcg r(17);
    for (int t = 0; t < 40; ++t) {
        int l = t % 3;                         // go through all 3 layers
        size_t off, count;
        if (t % 2 == 0) {                      // even: a weight, odd: a bias
            off = net.lay.wOff[l];
            count = (size_t)c.sizes[l] * c.sizes[l + 1];
        } else {
            off = net.lay.bOff[l];
            count = c.sizes[l + 1];
        }
        size_t i = off + (size_t)(r.next01() * count);

        double keep = p[i];
        double h = 1e-5;
        p[i] = keep + h;
        CUDA_CHECK(cudaMemcpy(net.params + i, &p[i], 8, cudaMemcpyHostToDevice));
        double lossPlus = loss_now();
        p[i] = keep - h;
        CUDA_CHECK(cudaMemcpy(net.params + i, &p[i], 8, cudaMemcpyHostToDevice));
        double lossMinus = loss_now();
        p[i] = keep;
        CUDA_CHECK(cudaMemcpy(net.params + i, &p[i], 8, cudaMemcpyHostToDevice));

        double numeric = (lossPlus - lossMinus) / (2 * h);
        double rel = std::fabs(numeric - grad[i]) / std::max(1e-6, std::fabs(numeric) + std::fabs(grad[i]));
        worst = std::max(worst, rel);
    }
    verdict("numeric gradient", cfg("fp64 %s, 40 weights/biases, central diff", act_name(act)), worst, 1e-5);
    free_set(g);
}

// the classification network (GEMM path, GEMV path, fp64, fp16) vs the CPU forward pass,
// and saving + loading a model file
static void check_inference() {
    Dataset d = make_synthetic(50, 3, 8, 8, 21);
    Norm nm = channel_stats(d);
    Model m;
    m.sizes = {192, 64, 32, 10};
    m.act = ACT_RELU;
    m.channels = 3;
    m.height = 8;
    m.width = 8;
    m.mean = nm.mean;
    m.invStd = nm.invStd;
    m.params = init_params(make_layout(m.sizes), ACT_RELU, 4);
    m.dataset = "synthetic";

    // save the model, load it back, and the weights must match exactly
    const char* path = "verify_model.bin";
    Model loaded;
    bool ok = save_model(path, m) && load_model(path, loaded);
    remove(path);
    double diff = 1;
    if (ok && loaded.params.size() == m.params.size()) {
        diff = max_abs_diff(m.params.data(), loaded.params.data(), m.params.size());
    }
    verdict("model file", "save + load gives the same weights", diff, 0);

    // the CPU answer, in double
    CpuFnn<double> cpu(m.sizes, m.act, d.n);
    cpu.set_params(m.params);
    std::vector<int> perm(d.n), y(d.n);
    for (int i = 0; i < d.n; ++i) perm[i] = i;
    std::vector<double> X((size_t)d.n * d.D);
    cpu_gather(d, perm.data(), 0, d.n, nm, 0, 0, X.data(), y.data());
    cpu.forward(X.data(), d.n);
    const double* cpuScores = cpu.A[cpu.L].data();

    uint8_t* dIn = to_dev(d.x);
    int* dPred;
    CUDA_CHECK(cudaMalloc(&dPred, d.n * 4));

    // runs one version over all images in batches of B and compares scores and predicted classes
    auto compare = [&](const char* name, auto& net, int B, int mode, double tol) {
        double err = 0;
        for (int off = 0; off < d.n; off += B) {
            net.classify(dIn + (size_t)off * d.D, dPred + off, B, mode, 0);
            using Stored = typename std::remove_pointer<decltype(net.params)>::type;
            std::vector<Stored> out = to_host(net.A[net.L], (size_t)B * 10);
            for (int r = 0; r < B; ++r) {
                for (int c = 0; c < 10; ++c) {
                    double gpu = (double)out[(size_t)r * 10 + c];
                    err = std::max(err, std::fabs(gpu - cpuScores[(size_t)(off + r) * 10 + c]));
                }
            }
        }

        std::vector<int> pred = to_host(dPred, d.n);
        int disagree = 0;
        for (int i = 0; i < d.n; ++i) {
            int best = 0;
            for (int c = 1; c < 10; ++c) {
                if (cpuScores[(size_t)i * 10 + c] > cpuScores[(size_t)i * 10 + best]) best = c;
            }
            if (best != pred[i]) disagree++;
        }

        verdict("inference", cfg("%s scores", name), err, tol);
        // fp16 is too rough to expect every class to match, so only check classes for the exact versions
        if (tol < 1e-3) verdict("inference", cfg("%s predicted classes", name), disagree, 0);
    };

    InferNet<float, float> f32(m, 50);
    compare("fp32 GEMM batch 50", f32, 50, INF_GEMM, 1e-4);
    InferNet<float, float> f32one(m, 1);
    compare("fp32 GEMV batch 1", f32one, 1, INF_GEMV, 1e-4);
    InferNet<double, double> f64(m, 50);
    compare("fp64 GEMM batch 50", f64, 50, INF_GEMM, 1e-10);
    InferNet<__half, float> h16acc32(m, 50);
    compare("fp16 weights, fp32 sums", h16acc32, 50, INF_GEMM, 0.05);
    InferNet<__half, __half> h16acc16(m, 50);
    compare("fp16 weights, fp16 sums", h16acc16, 50, INF_GEMM, 0.1);
    InferNet<__half, float> h16one(m, 1);
    compare("fp16 GEMV batch 1", h16one, 1, INF_GEMV, 0.05);

    cudaFree(dIn);
    cudaFree(dPred);
}

// a small learning test: the label decides which block of pixels is bright,
// so a working network has to learn it almost perfectly
static void check_learning() {
    Dataset d = make_synthetic(2048, 1, 8, 8, 31);
    for (int i = 0; i < d.n; ++i) {
        int label = d.y[i];
        for (int k = 0; k < 6; ++k) d.x[(size_t)i * d.D + label * 6 + k] = 255;
    }
    Norm nm = channel_stats(d);
    upload_norm(nm);
    GpuSet g;
    upload_set(d, g);

    FnnConfig c;
    c.sizes = {64, 64, 10};
    c.lr = 0.05f;
    const int B = 64;
    Fnn<float> net(c, 512, 2);

    double lossBefore, accBefore, lossAfter, accAfter;
    net.evaluate(g, nm, lossBefore, accBefore);
    net.capture(g, nm, 0, 1, B);
    for (int e = 0; e < 5; ++e) {
        net.reset_counters();
        for (int s = 0; s < d.n / B; ++s) net.step_graph();
    }
    net.evaluate(g, nm, lossAfter, accAfter);

    printf("    learning test: loss %.3f -> %.3f, accuracy %.3f -> %.3f\n", lossBefore, lossAfter, accBefore, accAfter);
    verdict("learning", "accuracy after 5 epochs (want >= 0.95)", std::max(0.0, 0.95 - accAfter), 0);
    free_set(g);
}

int main() {
    print_header("CORRECTNESS CHECK: GPU kernels and training vs the CPU");
    print_device_info();

    printf("\n--- GEMM kernels ---\n");
    check_gemm<float>(37, 53, 29);             // odd sizes, so the tile edges get tested
    check_gemm<float>(130, 70, 257);
    check_gemm<double>(37, 53, 29);
    check_transpose(37, 1000);
    check_transpose(128, 3072);

    printf("\n--- softmax / loss, bias gradient, SGD, batch building ---\n");
    check_softmax(100, 10);
    check_softmax(37, 45);
    check_colsum(128, 10);
    check_colsum(77, 1000);
    check_sgd(4096 * 3);
    check_gather();

    printf("\n--- whole training steps vs the CPU network ---\n");
    // settings: activation, GEMM kernel, fused, transposed copies, softmax version, bias-gradient version, graph
    check_step<double>(ACT_RELU, GEMM_AUTO, true, false, SM_WARP, CS_TILED, false);
    check_step<double>(ACT_SIGMOID, GEMM_AUTO, true, false, SM_WARP, CS_TILED, false);
    check_step<double>(ACT_TANH, GEMM_AUTO, true, false, SM_WARP, CS_TILED, false);
    check_step<float>(ACT_RELU, GEMM_AUTO, true, false, SM_WARP, CS_TILED, true);
    check_step<float>(ACT_RELU, GEMM_RB128, false, true, SM_UNFUSED, CS_ATOMIC, false);
    check_step<float>(ACT_RELU, GEMM_NAIVE, true, false, SM_THREAD, CS_TREE_DIV, true);
    check_step<float>(ACT_TANH, GEMM_TILED32, false, false, SM_WARP, CS_THREAD, false);
    check_step<float>(ACT_SIGMOID, GEMM_TILED16, true, true, SM_WARP, CS_TREE, true);

    printf("\n--- backpropagation vs numerical gradient ---\n");
    check_numeric_gradient(ACT_RELU);
    check_numeric_gradient(ACT_TANH);
    check_numeric_gradient(ACT_SIGMOID);

    printf("\n--- inference ---\n");
    check_inference();

    printf("\n--- learning ---\n");
    check_learning();

    printf("\n  %d PASS, %d FAIL\n", g_pass, g_fail);
    if (g_fail) return 1;
    return 0;
}
