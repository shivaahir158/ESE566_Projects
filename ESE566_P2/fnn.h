#pragma once
#include "common.h"
#include "fnn_kernels.cuh"
#include "data.h"
#include <thread>

// which matrix multiply kernel to use
enum { GEMM_NAIVE = 0, GEMM_TILED16, GEMM_TILED32, GEMM_RB64, GEMM_RB128, GEMM_AUTO };

// which softmax / loss kernel to use
enum { SM_WARP = 0, SM_THREAD, SM_UNFUSED };

// which bias-gradient (column sum) kernel to use
enum { CS_TILED = 0, CS_THREAD, CS_ATOMIC, CS_TREE, CS_TREE_DIV };

static const char* gemm_name(int g) {
    const char* names[] = {"naive", "tiled16", "tiled32", "regblock64", "regblock128", "auto"};
    return names[g];
}

static const char* act_name(int a) {
    const char* names[] = {"none", "relu", "sigmoid", "tanh"};
    return names[a];
}

// "sigmoid" -> ACT_SIGMOID and so on, anything else means ReLU
static int act_from_name(const char* s) {
    if (strcmp(s, "sigmoid") == 0) return ACT_SIGMOID;
    if (strcmp(s, "tanh") == 0) return ACT_TANH;
    return ACT_RELU;
}

// Launches one matrix multiply C = A * B with the chosen kernel.
// GEMM_AUTO picks by shape: the big 128x128 tiles only pay off on big matrices,
// and thin ones (like the 10-wide output layer) need small tiles to get enough blocks.
template <typename T, int ACT, bool FAST, bool DERIV, bool TA, bool TB>
void gemm_launch(int algo, const T* A, const T* B, T* C, const T* bias, const T* aux, int M, int N, int K,
                 cudaStream_t s) {
    if (algo == GEMM_AUTO) {
        algo = GEMM_TILED16;
        if (M >= 64 && N >= 64) algo = GEMM_RB64;
        if (M >= 512 && N >= 512 && sizeof(T) == 4) algo = GEMM_RB128;   // doubles would run out of registers
    }

    if (algo == GEMM_NAIVE) {
        dim3 block(16, 16);
        dim3 grid(ceil_div(N, 16), ceil_div(M, 16));
        gemm_naive<T, TA, TB, ACT, FAST, DERIV><<<grid, block, 0, s>>>(A, B, C, bias, aux, M, N, K);
    } else if (algo == GEMM_TILED16) {
        dim3 block(16, 16);
        dim3 grid(ceil_div(N, 16), ceil_div(M, 16));
        gemm_tiled<T, 16, TA, TB, ACT, FAST, DERIV><<<grid, block, 0, s>>>(A, B, C, bias, aux, M, N, K);
    } else if (algo == GEMM_TILED32) {
        dim3 block(32, 32);
        dim3 grid(ceil_div(N, 32), ceil_div(M, 32));
        gemm_tiled<T, 32, TA, TB, ACT, FAST, DERIV><<<grid, block, 0, s>>>(A, B, C, bias, aux, M, N, K);
    } else if (algo == GEMM_RB64) {
        dim3 block(16, 16);                    // 256 threads, 4x4 results each
        dim3 grid(ceil_div(N, 64), ceil_div(M, 64));
        gemm_regblock<T, 64, 64, 8, 4, 4, 1, TA, TB, ACT, FAST, DERIV><<<grid, block, 0, s>>>(A, B, C, bias, aux, M, N, K);
    } else {
        dim3 block(16, 16);                    // 256 threads, 8x8 results each
        dim3 grid(ceil_div(N, 128), ceil_div(M, 128));
        gemm_regblock<T, 128, 128, 8, 8, 8, 1, TA, TB, ACT, FAST, DERIV><<<grid, block, 0, s>>>(A, B, C, bias, aux, M, N, K);
    }
}

// forward layer: C = f(A * W + bias). The activation is picked at run time,
// but the kernel needs it as a template value, so this just picks the right version.
template <typename T>
void gemm_forward(int algo, int act, bool fast, const T* A, const T* W, T* C, const T* bias, int M, int N,
                  int K, cudaStream_t s) {
    if (act == ACT_RELU) {
        gemm_launch<T, ACT_RELU, false, false, false, false>(algo, A, W, C, bias, nullptr, M, N, K, s);
    } else if (act == ACT_SIGMOID && fast) {
        gemm_launch<T, ACT_SIGMOID, true, false, false, false>(algo, A, W, C, bias, nullptr, M, N, K, s);
    } else if (act == ACT_SIGMOID) {
        gemm_launch<T, ACT_SIGMOID, false, false, false, false>(algo, A, W, C, bias, nullptr, M, N, K, s);
    } else if (act == ACT_TANH && fast) {
        gemm_launch<T, ACT_TANH, true, false, false, false>(algo, A, W, C, bias, nullptr, M, N, K, s);
    } else if (act == ACT_TANH) {
        gemm_launch<T, ACT_TANH, false, false, false, false>(algo, A, W, C, bias, nullptr, M, N, K, s);
    } else {
        gemm_launch<T, ACT_NONE, false, false, false, false>(algo, A, W, C, bias, nullptr, M, N, K, s);
    }
}

// backward step for the layer below: C = (dZ * W^T) times f'(Aprev)
// with act = ACT_NONE it is a plain multiply (the f' is then done by a separate kernel)
template <typename T, bool TB>
void gemm_backward_dx(int algo, int act, const T* dZ, const T* W, T* C, const T* Aprev, int M, int N, int K,
                      cudaStream_t s) {
    if (act == ACT_RELU) {
        gemm_launch<T, ACT_RELU, false, true, false, TB>(algo, dZ, W, C, nullptr, Aprev, M, N, K, s);
    } else if (act == ACT_SIGMOID) {
        gemm_launch<T, ACT_SIGMOID, false, true, false, TB>(algo, dZ, W, C, nullptr, Aprev, M, N, K, s);
    } else if (act == ACT_TANH) {
        gemm_launch<T, ACT_TANH, false, true, false, TB>(algo, dZ, W, C, nullptr, Aprev, M, N, K, s);
    } else {
        gemm_launch<T, ACT_NONE, false, false, false, TB>(algo, dZ, W, C, nullptr, nullptr, M, N, K, s);
    }
}

// unfused version: Z = f(Z + bias) as its own kernel
template <typename T>
void launch_bias_act(int act, bool fast, T* Z, const T* bias, int rows, int cols, cudaStream_t s) {
    int blocks = std::min(ceil_div(rows * cols, 256), 2048);
    if (act == ACT_RELU) bias_act<T, ACT_RELU, false><<<blocks, 256, 0, s>>>(Z, bias, rows, cols);
    else if (act == ACT_SIGMOID && fast) bias_act<T, ACT_SIGMOID, true><<<blocks, 256, 0, s>>>(Z, bias, rows, cols);
    else if (act == ACT_SIGMOID) bias_act<T, ACT_SIGMOID, false><<<blocks, 256, 0, s>>>(Z, bias, rows, cols);
    else if (act == ACT_TANH && fast) bias_act<T, ACT_TANH, true><<<blocks, 256, 0, s>>>(Z, bias, rows, cols);
    else if (act == ACT_TANH) bias_act<T, ACT_TANH, false><<<blocks, 256, 0, s>>>(Z, bias, rows, cols);
    else bias_act<T, ACT_NONE, false><<<blocks, 256, 0, s>>>(Z, bias, rows, cols);
}

// unfused version: dZ = dZ * f'(A) as its own kernel
template <typename T>
void launch_act_backward(int act, T* dZ, const T* A, size_t n, cudaStream_t s) {
    int blocks = (int)std::min<size_t>((n + 255) / 256, 2048);
    if (act == ACT_RELU) act_backward<T, ACT_RELU><<<blocks, 256, 0, s>>>(dZ, A, n);
    else if (act == ACT_SIGMOID) act_backward<T, ACT_SIGMOID><<<blocks, 256, 0, s>>>(dZ, A, n);
    else if (act == ACT_TANH) act_backward<T, ACT_TANH><<<blocks, 256, 0, s>>>(dZ, A, n);
}

// where each layer's weights and biases sit inside the one big parameter buffer
struct Layout {
    std::vector<int> sizes;        // layer widths: {inputs, hidden 1, ..., classes}
    std::vector<size_t> wOff;      // start of each layer's weights
    std::vector<size_t> bOff;      // start of each layer's biases
    size_t total = 0;              // size of the whole buffer
};

// rounds up to a multiple of 32 floats, so every piece starts 128-byte aligned
static size_t pad32(size_t n) {
    return (n + 31) / 32 * 32;
}

static Layout make_layout(const std::vector<int>& sizes) {
    Layout l;
    l.sizes = sizes;
    for (size_t i = 0; i + 1 < sizes.size(); ++i) {
        l.wOff.push_back(l.total);
        l.total += pad32((size_t)sizes[i] * sizes[i + 1]);   // W is (inputs x outputs)
        l.bOff.push_back(l.total);
        l.total += pad32(sizes[i + 1]);
    }
    return l;
}

// random starting weights (biases start at 0)
// ReLU uses He init (std = sqrt(2 / inputs)), the others use sqrt(1 / inputs)
static std::vector<float> init_params(const Layout& l, int act, uint64_t seed) {
    std::vector<float> p(l.total, 0.f);
    Lcg r(seed);
    for (size_t i = 0; i + 1 < l.sizes.size(); ++i) {
        int fanIn = l.sizes[i];
        double sd = std::sqrt(1.0 / fanIn);
        if (act == ACT_RELU) sd = std::sqrt(2.0 / fanIn);

        size_t n = (size_t)l.sizes[i] * l.sizes[i + 1];
        for (size_t k = 0; k < n; ++k) {
            // Box-Muller: turns two uniform random numbers into one normal random number
            double u1 = r.next01() + 1e-12;
            double u2 = r.next01();
            double normal = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
            p[l.wOff[i] + k] = (float)(sd * normal);
        }
    }
    return p;
}

// {3072, 1024, 512, 10} -> "3072-1024-512-10"
static std::string sizes_str(const std::vector<int>& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (i > 0) out += "-";
        out += std::to_string(s[i]);
    }
    return out;
}

// all the settings of one network
struct FnnConfig {
    std::vector<int> sizes;        // layer widths, input first, classes last
    int act = ACT_RELU;
    bool fast = false;             // use the SFU versions of exp and divide
    int gemm = GEMM_AUTO;
    bool fused = true;             // bias + activation (and f') done inside the GEMM
    bool explicitT = false;        // make transposed copies first instead of transposed loads
    int softmax = SM_WARP;
    int colsum = CS_TILED;
    int sgdU = 4;                  // unroll factor of the SGD kernel
    bool sgdVec4 = true;           // float4 SGD (fp32 only)
    int sgdBlocks = 0;             // 0 = 8 blocks per SM
    float lr = 0.01f;
    float momentum = 0.9f;
    float wd = 5e-4f;              // weight decay
};

// the network on the GPU
template <typename T>
struct Fnn {
    FnnConfig cfg;
    Layout lay;
    int L = 0;                     // number of layers
    int maxB = 0;                  // biggest batch the buffers can hold
    int C = 0;                     // number of classes
    int numSM = 1;

    T* params = nullptr;           // all weights and biases in one buffer
    T* grads = nullptr;            // their gradients (same layout)
    T* vel = nullptr;              // momentum (same layout)
    std::vector<T*> A;             // A[l] = output of layer l (B x sizes[l]), A[0] = input batch
    std::vector<T*> dZ;            // dZ[l] = gradient of layer l's output
    T* tmp = nullptr;              // scratch space for the transposed copies (explicitT only)
    T* P = nullptr;                // softmax output (unfused softmax only)
    const T* curX = nullptr;       // input of the last forward pass
    int* labels = nullptr;

    // these live on the GPU so the CPU only has to wait once per epoch
    double* dLoss = nullptr;       // summed loss
    int* dCorrect = nullptr;       // number of correct guesses
    int* dStep = nullptr;          // batch number inside the epoch
    float* dHyper = nullptr;       // learning rate, momentum, weight decay

    cudaStream_t st;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graphExec = nullptr;

    Fnn(const FnnConfig& c, int maxBatch, uint64_t seed) : cfg(c) {
        lay = make_layout(cfg.sizes);
        L = (int)cfg.sizes.size() - 1;
        C = cfg.sizes.back();
        maxB = maxBatch;

        cudaDeviceProp p;
        CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
        numSM = p.multiProcessorCount;
        CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

        // parameters, gradients and momentum
        CUDA_CHECK(cudaMalloc(&params, lay.total * sizeof(T)));
        CUDA_CHECK(cudaMalloc(&grads, lay.total * sizeof(T)));
        CUDA_CHECK(cudaMalloc(&vel, lay.total * sizeof(T)));
        CUDA_CHECK(cudaMemset(grads, 0, lay.total * sizeof(T)));
        CUDA_CHECK(cudaMemset(vel, 0, lay.total * sizeof(T)));

        // layer outputs and their gradients
        A.assign(L + 1, nullptr);
        dZ.assign(L + 1, nullptr);
        size_t tmpSize = 0;
        for (int l = 0; l <= L; ++l) {
            CUDA_CHECK(cudaMalloc(&A[l], (size_t)maxB * cfg.sizes[l] * sizeof(T)));
            if (l > 0) {
                CUDA_CHECK(cudaMalloc(&dZ[l], (size_t)maxB * cfg.sizes[l] * sizeof(T)));
                // big enough for a transposed layer input or a transposed weight matrix
                tmpSize = std::max(tmpSize, (size_t)maxB * cfg.sizes[l - 1]);
                tmpSize = std::max(tmpSize, (size_t)cfg.sizes[l - 1] * cfg.sizes[l]);
            }
        }
        if (cfg.explicitT) CUDA_CHECK(cudaMalloc(&tmp, tmpSize * sizeof(T)));

        CUDA_CHECK(cudaMalloc(&P, (size_t)maxB * C * sizeof(T)));
        CUDA_CHECK(cudaMalloc(&labels, maxB * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&dLoss, sizeof(double)));
        CUDA_CHECK(cudaMalloc(&dCorrect, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&dStep, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&dHyper, 4 * sizeof(float)));

        set_params(init_params(lay, cfg.act, seed));
        set_lr(cfg.lr);
        reset_counters();
    }

    ~Fnn() {
        if (graphExec) cudaGraphExecDestroy(graphExec);
        if (graph) cudaGraphDestroy(graph);
        cudaFree(params);
        cudaFree(grads);
        cudaFree(vel);
        for (T* p : A) cudaFree(p);
        for (T* p : dZ) {
            if (p) cudaFree(p);
        }
        if (tmp) cudaFree(tmp);
        cudaFree(P);
        cudaFree(labels);
        cudaFree(dLoss);
        cudaFree(dCorrect);
        cudaFree(dStep);
        cudaFree(dHyper);
        cudaStreamDestroy(st);
    }

    // weights and biases of layer l (layers count from 1), and their gradients
    T* W(int l) { return params + lay.wOff[l - 1]; }
    T* b(int l) { return params + lay.bOff[l - 1]; }
    T* dW(int l) { return grads + lay.wOff[l - 1]; }
    T* db(int l) { return grads + lay.bOff[l - 1]; }

    // copies parameters from the CPU (as floats) to the GPU, and resets the momentum
    void set_params(const std::vector<float>& h) {
        std::vector<T> t(h.begin(), h.end());
        CUDA_CHECK(cudaMemcpy(params, t.data(), lay.total * sizeof(T), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(vel, 0, lay.total * sizeof(T)));
    }

    // copies the parameters back to the CPU as floats
    std::vector<float> get_params() {
        std::vector<T> t(lay.total);
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemcpy(t.data(), params, lay.total * sizeof(T), cudaMemcpyDeviceToHost));
        return std::vector<float>(t.begin(), t.end());
    }

    // writes the learning rate (plus momentum and weight decay) to GPU memory for the SGD kernel
    void set_lr(float lr) {
        float h[4] = {lr, cfg.momentum, cfg.wd, 0.f};
        CUDA_CHECK(cudaMemcpy(dHyper, h, sizeof(h), cudaMemcpyHostToDevice));
    }

    // zeroes the loss, the correct count and the batch number
    void reset_counters() {
        CUDA_CHECK(cudaMemsetAsync(dLoss, 0, sizeof(double), st));
        CUDA_CHECK(cudaMemsetAsync(dCorrect, 0, sizeof(int), st));
        CUDA_CHECK(cudaMemsetAsync(dStep, 0, sizeof(int), st));
    }

    // reads the loss and correct count back (this is the one wait per epoch)
    void read_counters(double& loss, int& correct) {
        CUDA_CHECK(cudaMemcpyAsync(&loss, dLoss, sizeof(double), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(&correct, dCorrect, sizeof(int), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
    }

    // forward pass: A[l] = f(A[l-1] * W_l + b_l) for every layer
    void forward(const T* X, int B) {
        curX = X;
        for (int l = 1; l <= L; ++l) {
            const T* in = A[l - 1];
            if (l == 1) in = X;

            int act = cfg.act;
            if (l == L) act = ACT_NONE;        // last layer gives raw scores, softmax comes after

            int M = B;
            int N = cfg.sizes[l];
            int K = cfg.sizes[l - 1];
            if (cfg.fused) {
                gemm_forward<T>(cfg.gemm, act, cfg.fast, in, W(l), A[l], b(l), M, N, K, st);
            } else {
                gemm_forward<T>(cfg.gemm, ACT_NONE, false, in, W(l), A[l], nullptr, M, N, K, st);
                launch_bias_act<T>(act, cfg.fast, A[l], b(l), M, N, st);
            }
        }
    }

    // softmax + cross-entropy loss, and the gradient into dZ[L] if wantGrad is true
    void loss(const int* lab, int B, bool wantGrad) {
        T* grad = nullptr;
        if (wantGrad) grad = dZ[L];
        T scale = (T)(1.0 / B);

        if (cfg.softmax == SM_WARP) {
            softmax_xent_warp<T, false><<<ceil_div(B, 8), 256, 0, st>>>(A[L], lab, grad, dLoss, dCorrect, B, C, scale);
        } else if (cfg.softmax == SM_THREAD) {
            softmax_xent_thread<T, false><<<ceil_div(B, 128), 128, 0, st>>>(A[L], lab, grad, dLoss, dCorrect, B, C, scale);
        } else {
            softmax_rows<T, false><<<ceil_div(B, 128), 128, 0, st>>>(A[L], P, B, C);
            if (grad) xent_grad<T><<<ceil_div(B * C, 256), 256, 0, st>>>(P, lab, grad, B, C, scale);
            xent_loss<T><<<ceil_div(B, 128), 128, 0, st>>>(P, lab, dLoss, dCorrect, B, C);
        }
    }

    // bias gradient of layer l: column sums of dZ[l]
    void bias_grad(int l, int B) {
        int N = cfg.sizes[l];
        if (cfg.colsum == CS_TILED) {
            colsum_tiled<T><<<ceil_div(N, 32), dim3(32, 8), 0, st>>>(dZ[l], db(l), B, N);
        } else if (cfg.colsum == CS_THREAD) {
            colsum_thread<T><<<ceil_div(N, 128), 128, 0, st>>>(dZ[l], db(l), B, N);
        } else if (cfg.colsum == CS_ATOMIC) {
            CUDA_CHECK(cudaMemsetAsync(db(l), 0, N * sizeof(T), st));
            int blocks = std::min(ceil_div(B * N, 256), numSM * 32);
            colsum_atomic<T><<<blocks, 256, 0, st>>>(dZ[l], db(l), B, N);
        } else if (cfg.colsum == CS_TREE) {
            colsum_tree<T, false><<<N, 256, 0, st>>>(dZ[l], db(l), B, N);
        } else {
            colsum_tree<T, true><<<N, 256, 0, st>>>(dZ[l], db(l), B, N);
        }
    }

    // backpropagation, from the last layer to the first
    void backward(int B) {
        for (int l = L; l >= 1; --l) {
            const T* in = A[l - 1];
            if (l == 1) in = curX;
            int nIn = cfg.sizes[l - 1];
            int nOut = cfg.sizes[l];

            // weight gradient: dW_l = A[l-1]^T * dZ[l]
            if (cfg.explicitT) {
                launch_transpose<T>(in, tmp, B, nIn, st);
                gemm_launch<T, ACT_NONE, false, false, false, false>(cfg.gemm, tmp, dZ[l], dW(l), nullptr, nullptr, nIn, nOut, B, st);
            } else {
                gemm_launch<T, ACT_NONE, false, false, true, false>(cfg.gemm, in, dZ[l], dW(l), nullptr, nullptr, nIn, nOut, B, st);
            }

            // bias gradient
            bias_grad(l, B);

            // the input images don't need a gradient
            if (l == 1) break;

            // gradient for the layer below: dZ[l-1] = (dZ[l] * W_l^T) times f'(A[l-1])
            int act = cfg.act;
            if (!cfg.fused) act = ACT_NONE;    // unfused: plain multiply here, f' in its own kernel below
            if (cfg.explicitT) {
                launch_transpose<T>(W(l), tmp, nIn, nOut, st);
                gemm_backward_dx<T, false>(cfg.gemm, act, dZ[l], tmp, dZ[l - 1], A[l - 1], B, nIn, nOut, st);
            } else {
                gemm_backward_dx<T, true>(cfg.gemm, act, dZ[l], W(l), dZ[l - 1], A[l - 1], B, nIn, nOut, st);
            }
            if (!cfg.fused) launch_act_backward<T>(cfg.act, dZ[l - 1], A[l - 1], (size_t)B * nIn, st);
        }
    }

    // SGD step: one launch updates every weight and bias
    void update() {
        size_t n = lay.total;
        int blocks = cfg.sgdBlocks;
        if (blocks <= 0) blocks = numSM * 8;

        if (sizeof(T) == 4 && cfg.sgdVec4) {
            sgd_momentum_vec4<<<blocks, 256, 0, st>>>((float4*)params, (const float4*)grads, (float4*)vel, n / 4, dHyper);
        } else if (cfg.sgdU == 1) {
            sgd_momentum<T, 1><<<blocks, 256, 0, st>>>(params, grads, vel, n, dHyper);
        } else if (cfg.sgdU == 2) {
            sgd_momentum<T, 2><<<blocks, 256, 0, st>>>(params, grads, vel, n, dHyper);
        } else if (cfg.sgdU == 8) {
            sgd_momentum<T, 8><<<blocks, 256, 0, st>>>(params, grads, vel, n, dHyper);
        } else {
            sgd_momentum<T, 4><<<blocks, 256, 0, st>>>(params, grads, vel, n, dHyper);
        }
    }

    // builds a batch on the GPU into A[0] and labels
    void gather(const GpuSet& g, const int* perm, const int* stepPtr, const Norm& nm, int flip, uint64_t seed, int B) {
        int blocks = std::min(ceil_div(B * g.D, 256), numSM * 16);
        gather_batch<T><<<blocks, 256, 0, st>>>(g.X, g.Y, perm, stepPtr, B, g.D, g.hw, g.width, nm.dMean, nm.dInv, flip, seed, A[0], labels);
    }

    // one full training step with the data already on the GPU (no CPU work at all)
    void train_step(const GpuSet& g, const Norm& nm, int flip, uint64_t seed, int B) {
        gather(g, g.perm, dStep, nm, flip, seed, B);
        forward(A[0], B);
        loss(labels, B, true);
        backward(B);
        update();
        advance_step<<<1, 1, 0, st>>>(dStep);
    }

    // records train_step once as a CUDA graph, after that each step is a single launch
    void capture(const GpuSet& g, const Norm& nm, int flip, uint64_t seed, int B) {
        if (graphExec) cudaGraphExecDestroy(graphExec);
        if (graph) cudaGraphDestroy(graph);
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        train_step(g, nm, flip, seed, B);
        CUDA_CHECK(cudaStreamEndCapture(st, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graphExec, graph, 0));
    }

    // runs one recorded training step
    void step_graph() {
        CUDA_CHECK(cudaGraphLaunch(graphExec, st));
    }

    // average loss and accuracy over a whole dataset (in order, no flips)
    void evaluate(const GpuSet& g, const Norm& nm, double& lossOut, double& acc) {
        CUDA_CHECK(cudaMemsetAsync(dLoss, 0, sizeof(double), st));
        CUDA_CHECK(cudaMemsetAsync(dCorrect, 0, sizeof(int), st));
        for (int off = 0; off < g.n; off += maxB) {
            int B = std::min(maxB, g.n - off);
            gather(g, g.perm + off, nullptr, nm, 0, 0, B);
            forward(A[0], B);
            loss(labels, B, false);
        }
        int correct = 0;
        read_counters(lossOut, correct);
        lossOut /= g.n;
        acc = (double)correct / g.n;
    }

    // predicted class of every image (for the per-class accuracy and the retraining study)
    std::vector<int> predict(const GpuSet& g, const Norm& nm) {
        std::vector<int> pred(g.n);
        std::vector<T> out((size_t)maxB * C);
        for (int off = 0; off < g.n; off += maxB) {
            int B = std::min(maxB, g.n - off);
            gather(g, g.perm + off, nullptr, nm, 0, 0, B);
            forward(A[0], B);
            CUDA_CHECK(cudaMemcpyAsync(out.data(), A[L], (size_t)B * C * sizeof(T), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));

            // the class with the highest score
            for (int r = 0; r < B; ++r) {
                const T* scores = &out[(size_t)r * C];
                int best = 0;
                for (int c = 1; c < C; ++c) {
                    if (scores[c] > scores[best]) best = c;
                }
                pred[off + r] = best;
            }
        }
        return pred;
    }
};

// The CPU version of the network, used as the baseline and as the reference in fnn_verify.

// C = A * B
template <typename T>
static void cpu_gemm_nn(const T* A, const T* B, T* C, int M, int N, int K) {
#pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        T* c = C + (size_t)m * N;
        for (int n = 0; n < N; ++n) c[n] = 0;
        for (int k = 0; k < K; ++k) {
            const T a = A[(size_t)m * K + k];
            const T* b = B + (size_t)k * N;
            for (int n = 0; n < N; ++n) c[n] += a * b[n];
        }
    }
}

// C = A^T * B, where A is stored K x M
template <typename T>
static void cpu_gemm_tn(const T* A, const T* B, T* C, int M, int N, int K) {
#pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        T* c = C + (size_t)m * N;
        for (int n = 0; n < N; ++n) c[n] = 0;
        for (int k = 0; k < K; ++k) {
            const T a = A[(size_t)k * M + m];
            if (a == (T)0) continue;           // ReLU makes lots of zeros, skip them
            const T* b = B + (size_t)k * N;
            for (int n = 0; n < N; ++n) c[n] += a * b[n];
        }
    }
}

// C = A * B^T, where B is stored N x K
template <typename T>
static void cpu_gemm_nt(const T* A, const T* B, T* C, int M, int N, int K) {
#pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            const T* a = A + (size_t)m * K;
            const T* b = B + (size_t)n * K;
            T sum = 0;
            for (int k = 0; k < K; ++k) sum += a[k] * b[k];
            C[(size_t)m * N + n] = sum;
        }
    }
}

// activation function on the CPU (sigmoid and tanh done in double to be exact)
template <typename T>
static T cpu_act(int act, T z) {
    if (act == ACT_RELU) {
        if (z > 0) return z;
        return 0;
    }
    if (act == ACT_SIGMOID) return (T)(1.0 / (1.0 + std::exp(-(double)z)));
    if (act == ACT_TANH) return (T)std::tanh((double)z);
    return z;
}

// f'(z) from the output a = f(z)
template <typename T>
static T cpu_deriv(int act, T a) {
    if (act == ACT_RELU) return (T)(a > 0);
    if (act == ACT_SIGMOID) return a * (1 - a);
    if (act == ACT_TANH) return 1 - a * a;
    return 1;
}

template <typename T>
struct CpuFnn {
    Layout lay;
    int act;
    int L;                         // number of layers
    int C;                         // number of classes
    std::vector<T> p, g, v;        // parameters, gradients, momentum (same layout as the GPU)
    std::vector<std::vector<T>> A, dZ;
    const T* curX = nullptr;

    CpuFnn(const std::vector<int>& sizes, int activation, int maxB) {
        lay = make_layout(sizes);
        act = activation;
        L = (int)sizes.size() - 1;
        C = sizes.back();
        p.assign(lay.total, 0);
        g.assign(lay.total, 0);
        v.assign(lay.total, 0);
        A.resize(L + 1);
        dZ.resize(L + 1);
        for (int l = 0; l <= L; ++l) {
            A[l].assign((size_t)maxB * sizes[l], 0);
            dZ[l].assign((size_t)maxB * sizes[l], 0);
        }
    }

    void set_params(const std::vector<float>& h) {
        for (size_t i = 0; i < h.size(); ++i) p[i] = (T)h[i];
        std::fill(v.begin(), v.end(), (T)0);
    }

    void forward(const T* X, int B) {
        curX = X;
        for (int l = 1; l <= L; ++l) {
            const T* in = A[l - 1].data();
            if (l == 1) in = X;
            int N = lay.sizes[l];
            int K = lay.sizes[l - 1];
            cpu_gemm_nn(in, &p[lay.wOff[l - 1]], A[l].data(), B, N, K);

            const T* bias = &p[lay.bOff[l - 1]];
            int a = act;
            if (l == L) a = ACT_NONE;
            for (int r = 0; r < B; ++r) {
                for (int c = 0; c < N; ++c) {
                    T& out = A[l][(size_t)r * N + c];
                    out = cpu_act(a, out + bias[c]);
                }
            }
        }
    }

    // softmax + cross-entropy, returns the summed loss (and the gradient into dZ[L] if grad is true)
    double loss(const int* y, int B, bool grad, int& correct) {
        double total = 0;
        correct = 0;
        for (int r = 0; r < B; ++r) {
            const T* z = &A[L][(size_t)r * C];
            int best = 0;
            for (int c = 1; c < C; ++c) {
                if (z[c] > z[best]) best = c;
            }

            double maxZ = z[best];
            double sum = 0;
            for (int c = 0; c < C; ++c) sum += std::exp((double)z[c] - maxZ);
            total += std::log(sum) + maxZ - z[y[r]];
            if (best == y[r]) correct++;

            if (grad) {
                for (int c = 0; c < C; ++c) {
                    double prob = std::exp((double)z[c] - maxZ) / sum;
                    dZ[L][(size_t)r * C + c] = (T)((prob - (c == y[r])) / B);
                }
            }
        }
        return total;
    }

    void backward(int B) {
        for (int l = L; l >= 1; --l) {
            const T* in = A[l - 1].data();
            if (l == 1) in = curX;
            int nIn = lay.sizes[l - 1];
            int nOut = lay.sizes[l];

            // weight gradient
            cpu_gemm_tn(in, dZ[l].data(), &g[lay.wOff[l - 1]], nIn, nOut, B);

            // bias gradient (column sums)
            T* db = &g[lay.bOff[l - 1]];
            for (int c = 0; c < nOut; ++c) db[c] = 0;
            for (int r = 0; r < B; ++r) {
                for (int c = 0; c < nOut; ++c) db[c] += dZ[l][(size_t)r * nOut + c];
            }

            if (l == 1) break;

            // gradient for the layer below
            cpu_gemm_nt(dZ[l].data(), &p[lay.wOff[l - 1]], dZ[l - 1].data(), B, nIn, nOut);
            for (size_t i = 0; i < (size_t)B * nIn; ++i) dZ[l - 1][i] *= cpu_deriv(act, A[l - 1][i]);
        }
    }

    // SGD with momentum and weight decay
    void update(T lr, T mom, T wd) {
#pragma omp parallel for schedule(static)
        for (long long i = 0; i < (long long)p.size(); ++i) {
            T step = mom * v[i] - lr * (g[i] + wd * p[i]);
            v[i] = step;
            p[i] += step;
        }
    }

    // accuracy on a whole dataset
    double evaluate(const Dataset& d, const Norm& nm, int maxB) {
        std::vector<int> perm(d.n), y(maxB);
        for (int i = 0; i < d.n; ++i) perm[i] = i;
        std::vector<T> X((size_t)maxB * d.D);
        int correct = 0;
        for (int off = 0; off < d.n; off += maxB) {
            int B = std::min(maxB, d.n - off);
            cpu_gather(d, perm.data() + off, 0, B, nm, 0, 0, X.data(), y.data());
            forward(X.data(), B);
            int batchCorrect = 0;
            loss(y.data(), B, false, batchCorrect);
            correct += batchCorrect;
        }
        return (double)correct / d.n;
    }
};

// two sets of buffers so the CPU can build batch i+1 while the GPU trains on batch i
template <typename T>
struct HostPipe {
    T* hX[2];                      // CPU side, pinned so the copies can run in the background
    int* hY[2];
    T* dX[2];                      // GPU side
    int* dY[2];
    cudaEvent_t copied[2];         // marks when each buffer's copy to the GPU is done

    HostPipe(int B, int D) {
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaMallocHost(&hX[i], (size_t)B * D * sizeof(T)));
            CUDA_CHECK(cudaMallocHost(&hY[i], B * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&dX[i], (size_t)B * D * sizeof(T)));
            CUDA_CHECK(cudaMalloc(&dY[i], B * sizeof(int)));
            CUDA_CHECK(cudaEventCreateWithFlags(&copied[i], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventRecord(copied[i], 0));
        }
    }

    ~HostPipe() {
        for (int i = 0; i < 2; ++i) {
            cudaFreeHost(hX[i]);
            cudaFreeHost(hY[i]);
            cudaFree(dX[i]);
            cudaFree(dY[i]);
            cudaEventDestroy(copied[i]);
        }
    }
};

// one epoch where the CPU builds the batches
// overlap = true: the CPU builds the next batch while the GPU trains (two buffers, used in turn)
// overlap = false: the CPU and GPU take turns, the CPU waits after every batch
template <typename T>
static void run_epoch_host(Fnn<T>& net, const Dataset& d, const int* perm, const Norm& nm, int flip,
                           uint64_t seed, int B, HostPipe<T>& hp, bool overlap) {
    const int steps = d.n / B;
    for (int s = 0; s < steps; ++s) {
        int k = 0;
        if (overlap) k = s % 2;                // switch between the two buffers

        // wait until the last copy out of this buffer is done before writing into it
        CUDA_CHECK(cudaEventSynchronize(hp.copied[k]));
        cpu_gather(d, perm, s, B, nm, flip, seed, hp.hX[k], hp.hY[k]);

        CUDA_CHECK(cudaMemcpyAsync(hp.dX[k], hp.hX[k], (size_t)B * d.D * sizeof(T), cudaMemcpyHostToDevice, net.st));
        CUDA_CHECK(cudaMemcpyAsync(hp.dY[k], hp.hY[k], B * sizeof(int), cudaMemcpyHostToDevice, net.st));
        CUDA_CHECK(cudaEventRecord(hp.copied[k], net.st));

        net.forward(hp.dX[k], B);
        net.loss(hp.dY[k], B, true);
        net.backward(B);
        net.update();
        if (!overlap) CUDA_CHECK(cudaStreamSynchronize(net.st));
    }
}

// what fnn_infer needs to rebuild a trained network and normalize new images
struct Model {
    std::string dataset;
    std::vector<int> sizes;
    int act = ACT_RELU;
    int channels = 1;
    int height = 0;
    int width = 0;
    std::vector<float> mean, invStd, params;
};

// file layout: 6-int header, layer sizes, mean, 1/std, parameter count, parameters, 16-byte dataset name
static bool save_model(const std::string& path, const Model& m) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;

    int header[6] = {0x314E4E46, (int)m.sizes.size(), m.act, m.channels, m.height, m.width};   // starts with "FNN1"
    fwrite(header, sizeof(int), 6, f);
    fwrite(m.sizes.data(), sizeof(int), m.sizes.size(), f);
    fwrite(m.mean.data(), sizeof(float), m.channels, f);
    fwrite(m.invStd.data(), sizeof(float), m.channels, f);

    size_t n = m.params.size();
    fwrite(&n, sizeof(size_t), 1, f);
    fwrite(m.params.data(), sizeof(float), n, f);

    char name[16] = {0};
    strncpy(name, m.dataset.c_str(), 15);
    fwrite(name, 1, 16, f);
    fclose(f);
    return true;
}

static bool load_model(const std::string& path, Model& m) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;

    int header[6];
    bool ok = fread(header, sizeof(int), 6, f) == 6 && header[0] == 0x314E4E46;
    if (ok) {
        m.sizes.resize(header[1]);
        m.act = header[2];
        m.channels = header[3];
        m.height = header[4];
        m.width = header[5];
        m.mean.resize(m.channels);
        m.invStd.resize(m.channels);

        size_t n = 0;
        ok = fread(m.sizes.data(), sizeof(int), header[1], f) == (size_t)header[1] &&
             fread(m.mean.data(), sizeof(float), m.channels, f) == (size_t)m.channels &&
             fread(m.invStd.data(), sizeof(float), m.channels, f) == (size_t)m.channels &&
             fread(&n, sizeof(size_t), 1, f) == 1;
        if (ok) {
            m.params.resize(n);
            ok = fread(m.params.data(), sizeof(float), n, f) == n;
            char name[16] = {0};
            if (fread(name, 1, 16, f) == 16) m.dataset = name;
        }
    }
    fclose(f);
    return ok;
}