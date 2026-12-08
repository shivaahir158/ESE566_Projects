#include "infer_kernels.cuh"

// name of each number type, for the printed results
static const char* prec_of(double) { return "fp64"; }
static const char* prec_of(float) { return "fp32"; }
static const char* prec_of(__half) { return "fp16"; }

// label like "fp32", or "fp16_acc32" for fp16 weights with fp32 sums
template <typename T, typename ACC>
static std::string prec_label() {
    std::string label = prec_of(T());
    if (!std::is_same<T, ACC>::value) {
        std::string accName = prec_of(ACC());          // "fp32" -> keep just "32"
        label += "_acc" + accName.substr(2);
    }
    return label;
}

// the test images (as bytes) and room for the predictions, on the GPU
struct TestGpu {
    uint8_t* dX = nullptr;
    int* dPred = nullptr;
    int n = 0;
    int D = 0;
};

// accuracy and speed over the whole test set, 1000 images per launch
template <typename T, typename ACC>
static double run_precision(const Model& m, const Dataset& te, const TestGpu& tg) {
    InferNet<T, ACC> net(m, 1000);
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreate(&s));

    // classifies the whole test set once
    auto classifyAll = [&]() {
        for (int off = 0; off < te.n; off += 1000) {
            int B = std::min(1000, te.n - off);
            net.classify(tg.dX + (size_t)off * te.D, tg.dPred + off, B, INF_GEMM, s);
        }
    };

    classifyAll();                             // warm-up
    CUDA_CHECK(cudaStreamSynchronize(s));

    int reps = 5;
    GpuTimer t;
    t.start(s);
    for (int r = 0; r < reps; ++r) classifyAll();
    float ms = t.stop(s) / reps;

    // count the correct answers
    std::vector<int> pred(te.n);
    CUDA_CHECK(cudaMemcpy(pred.data(), tg.dPred, te.n * sizeof(int), cudaMemcpyDeviceToHost));
    int correct = 0;
    for (int i = 0; i < te.n; ++i) {
        if (pred[i] == te.y[i]) correct++;
    }
    double acc = (double)correct / te.n;

    std::string label = prec_label<T, ACC>();
    report("infer", "precision", label.c_str(), te.n, cfg("weights_%.1fMB_acc%.4f", net.bytes() / 1048576.0, acc), ms,
           te.n / (ms * 1e-3), "img/s", 1.0 - acc);
    CUDA_CHECK(cudaStreamDestroy(s));
    return acc;
}

// prints median, 99th percentile and maximum of a list of times in microseconds
static void latency_report(const char* variant, const char* prec, const std::vector<double>& us, int agree) {
    double p50 = percentile(us, 0.5);
    double p99 = percentile(us, 0.99);
    double worst = percentile(us, 1.0);
    double mean = 0;
    for (double v : us) mean += v;
    mean /= us.size();
    report("infer", variant, prec, 1, cfg("p50_%.1fus_p99_%.1fus_max_%.1fus_agree%d", p50, p99, worst, agree),
           mean / 1000.0, 1e6 / p99, "fps@p99", 0);
}

// the four ways to classify one image, each one adds a change to the one before
enum { LAT_GEMM = 0, LAT_GEMV = 1, LAT_GEMV_GRAPH = 2, LAT_GEMV_GRAPH_ZEROCOPY = 3 };

// time to classify ONE image, on the CPU clock, from "image is in memory" to "answer is in memory"
template <typename T, typename ACC>
static void run_latency(const Model& m, const Dataset& te, int runs) {
    const int D = te.D;
    InferNet<T, ACC> net(m, 1);
    std::string label = prec_label<T, ACC>();
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

    // normal buffers: pinned CPU memory that gets copied to and from the GPU
    uint8_t *hIn, *dIn;
    int *hOut, *dOut;
    CUDA_CHECK(cudaMallocHost(&hIn, D));
    CUDA_CHECK(cudaMallocHost(&hOut, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dIn, D));
    CUDA_CHECK(cudaMalloc(&dOut, sizeof(int)));

    // zero-copy buffers: CPU memory the GPU reads and writes directly (the Jetson shares one DRAM)
    uint8_t *hMapIn, *mIn;
    int *hMapOut, *mOut;
    CUDA_CHECK(cudaHostAlloc(&hMapIn, D, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc(&hMapOut, sizeof(int), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&mIn, hMapIn, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&mOut, hMapOut, 0));

    // answers from the first version, so the others can be checked against them
    std::vector<int> ref(runs);

    auto measure = [&](const char* name, int version) {
        std::vector<double> us;
        int agree = 0;

        // the graph versions record everything once and then replay it with one launch
        cudaGraph_t graph;
        cudaGraphExec_t exec = nullptr;
        if (version == LAT_GEMV_GRAPH || version == LAT_GEMV_GRAPH_ZEROCOPY) {
            CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
            if (version == LAT_GEMV_GRAPH) {
                CUDA_CHECK(cudaMemcpyAsync(dIn, hIn, D, cudaMemcpyHostToDevice, s));
                net.classify(dIn, dOut, 1, INF_GEMV, s);
                CUDA_CHECK(cudaMemcpyAsync(hOut, dOut, sizeof(int), cudaMemcpyDeviceToHost, s));
            } else {
                net.classify(mIn, mOut, 1, INF_GEMV, s);   // no copies at all
            }
            CUDA_CHECK(cudaStreamEndCapture(s, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        }

        // the first 20 runs (r < 0) are warm-up and not counted
        for (int r = -20; r < runs; ++r) {
            int img = (r + 20) % te.n;
            const uint8_t* src = &te.x[(size_t)img * D];

            CpuTimer t;
            t.start();
            int answer = -1;
            if (version == LAT_GEMV_GRAPH_ZEROCOPY) {
                memcpy(hMapIn, src, D);        // the "camera" writes the image straight into shared memory
                CUDA_CHECK(cudaGraphLaunch(exec, s));
                CUDA_CHECK(cudaStreamSynchronize(s));
                answer = *(volatile int*)hMapOut;
            } else {
                memcpy(hIn, src, D);
                if (version == LAT_GEMV_GRAPH) {
                    CUDA_CHECK(cudaGraphLaunch(exec, s));
                } else {
                    int mode = INF_GEMM;
                    if (version == LAT_GEMV) mode = INF_GEMV;
                    CUDA_CHECK(cudaMemcpyAsync(dIn, hIn, D, cudaMemcpyHostToDevice, s));
                    net.classify(dIn, dOut, 1, mode, s);
                    CUDA_CHECK(cudaMemcpyAsync(hOut, dOut, sizeof(int), cudaMemcpyDeviceToHost, s));
                }
                CUDA_CHECK(cudaStreamSynchronize(s));
                answer = *hOut;
            }
            double ms = t.stop();

            if (r < 0) continue;
            us.push_back(ms * 1000.0);
            if (version == LAT_GEMM) ref[r] = answer;
            if (answer == ref[r]) agree++;
        }
        latency_report(name, label.c_str(), us, agree);

        if (exec) {
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
        }
    };

    measure("latency_gemm_launches", LAT_GEMM);
    measure("latency_gemv_launches", LAT_GEMV);
    measure("latency_gemv_graph", LAT_GEMV_GRAPH);
    measure("latency_gemv_graph_zerocopy", LAT_GEMV_GRAPH_ZEROCOPY);

    // for fp32 only: how many separate sums the GEMV keeps (kernel time only)
    if (std::is_same<T, float>::value) {
        for (int U : {1, 2, 4, 8}) {
            net.gemvU = U;
            float ms = time_gpu_s(200, s, [&] { net.classify(dIn, dOut, 1, INF_GEMV, s); });
            report("infer", "gemv_unroll", label.c_str(), 1, cfg("U%d", U), ms, 1.0 / (ms * 1e-3), "img/s", 0);
        }
        net.gemvU = 4;
    }

    cudaFreeHost(hIn);
    cudaFreeHost(hOut);
    cudaFree(dIn);
    cudaFree(dOut);
    cudaFreeHost(hMapIn);
    cudaFreeHost(hMapOut);
    CUDA_CHECK(cudaStreamDestroy(s));
}

// the same single-image latency on the CPU (plain C++ forward pass)
static void run_latency_cpu(const Model& m, const Dataset& te, int runs) {
    CpuFnn<float> cpu(m.sizes, m.act, 1);
    cpu.set_params(m.params);
    Norm nm;
    nm.mean = m.mean;
    nm.invStd = m.invStd;

    std::vector<float> x(te.D);
    std::vector<double> us;
    int label = 0;
    int img = 0;
    for (int r = -5; r < runs; ++r) {          // the first 5 are warm-up
        img = (r + 5) % te.n;
        CpuTimer t;
        t.start();
        cpu_gather(te, &img, 0, 1, nm, 0, 0, x.data(), &label);
        cpu.forward(x.data(), 1);
        double ms = t.stop();
        if (r >= 0) us.push_back(ms * 1000.0);
    }
    latency_report("latency_cpu", "fp32", us, runs);
}

// speed for batch sizes 1, 2, 4, ... maxB (copy the bytes in, classify, copy the answers out)
template <typename T, typename ACC>
static void run_batches(const Model& m, const Dataset& te, int maxB) {
    InferNet<T, ACC> net(m, maxB);
    std::string label = prec_label<T, ACC>();

    uint8_t *hIn, *dIn;
    int *hOut, *dOut;
    CUDA_CHECK(cudaMallocHost(&hIn, (size_t)maxB * te.D));
    CUDA_CHECK(cudaMallocHost(&hOut, maxB * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dIn, (size_t)maxB * te.D));
    CUDA_CHECK(cudaMalloc(&dOut, maxB * sizeof(int)));
    memcpy(hIn, te.x.data(), (size_t)std::min(maxB, te.n) * te.D);

    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreate(&s));
    for (int B = 1; B <= maxB; B *= 2) {
        int mode = INF_GEMM;
        if (B == 1) mode = INF_GEMV;
        float ms = time_gpu(20, [&] {
            CUDA_CHECK(cudaMemcpyAsync(dIn, hIn, (size_t)B * te.D, cudaMemcpyHostToDevice, s));
            net.classify(dIn, dOut, B, mode, s);
            CUDA_CHECK(cudaMemcpyAsync(hOut, dOut, B * sizeof(int), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
        });
        report("infer", "batch_size", label.c_str(), B, cfg("B%d", B), ms, B / (ms * 1e-3), "img/s", 0);
    }

    cudaFreeHost(hIn);
    cudaFreeHost(hOut);
    cudaFree(dIn);
    cudaFree(dOut);
    CUDA_CHECK(cudaStreamDestroy(s));
}

// the whole test set from CPU memory in chunks of 250, spread over 1, 2 or 4 streams,
// so the copy of one chunk can overlap with the work on another
static void run_streams(const Model& m, const Dataset& te) {
    const int chunk = 250;
    uint8_t* hIn;
    int* hOut;
    CUDA_CHECK(cudaMallocHost(&hIn, (size_t)te.n * te.D));
    CUDA_CHECK(cudaMallocHost(&hOut, te.n * sizeof(int)));
    memcpy(hIn, te.x.data(), (size_t)te.n * te.D);

    for (int numStreams : {1, 2, 4}) {
        // each stream needs its own network buffers and its own input/output space
        std::vector<InferNet<float, float>*> nets;
        std::vector<cudaStream_t> st(numStreams);
        std::vector<uint8_t*> dIn(numStreams);
        std::vector<int*> dOut(numStreams);
        for (int i = 0; i < numStreams; ++i) {
            nets.push_back(new InferNet<float, float>(m, chunk));
            CUDA_CHECK(cudaStreamCreateWithFlags(&st[i], cudaStreamNonBlocking));
            CUDA_CHECK(cudaMalloc(&dIn[i], (size_t)chunk * te.D));
            CUDA_CHECK(cudaMalloc(&dOut[i], chunk * sizeof(int)));
        }

        double best = 1e30;
        for (int rep = 0; rep < 4; ++rep) {
            CpuTimer t;
            t.start();
            int k = 0;
            for (int c = 0; c < te.n; c += chunk) {
                int i = k % numStreams;        // chunks take turns on the streams
                int B = std::min(chunk, te.n - c);
                CUDA_CHECK(cudaMemcpyAsync(dIn[i], hIn + (size_t)c * te.D, (size_t)B * te.D, cudaMemcpyHostToDevice, st[i]));
                nets[i]->classify(dIn[i], dOut[i], B, INF_GEMM, st[i]);
                CUDA_CHECK(cudaMemcpyAsync(hOut + c, dOut[i], B * sizeof(int), cudaMemcpyDeviceToHost, st[i]));
                k++;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            double ms = t.stop();
            if (rep > 0) best = std::min(best, ms);   // rep 0 is warm-up
        }

        int correct = 0;
        for (int i = 0; i < te.n; ++i) {
            if (hOut[i] == te.y[i]) correct++;
        }
        report("infer", "streams_pipeline", "fp32", te.n, cfg("%d_streams_chunk%d", numStreams, chunk), best,
               te.n / (best * 1e-3), "img/s", 1.0 - (double)correct / te.n);

        for (int i = 0; i < numStreams; ++i) {
            delete nets[i];
            cudaStreamDestroy(st[i]);
            cudaFree(dIn[i]);
            cudaFree(dOut[i]);
        }
    }
    cudaFreeHost(hIn);
    cudaFreeHost(hOut);
}

// CPU speed on the whole test set, 500 images at a time
static void run_cpu_batch(const Model& m, const Dataset& te) {
    CpuFnn<float> cpu(m.sizes, m.act, 500);
    cpu.set_params(m.params);
    Norm nm;
    nm.mean = m.mean;
    nm.invStd = m.invStd;

    CpuTimer t;
    t.start();
    double acc = cpu.evaluate(te, nm, 500);
    double ms = t.stop();
    report("infer", "cpu_batch", "fp32", te.n, cfg("openmp_batch500_acc%.4f", acc), ms, te.n / (ms * 1e-3), "img/s", 1.0 - acc);
}

int main(int argc, char** argv) {
    // zero-copy needs this flag, and it has to be set before anything else uses the GPU
    cudaSetDeviceFlags(cudaDeviceMapHost);
    cudaGetLastError();
    print_header("FNN INFERENCE (real-time classification)");
    print_device_info();

    // load the trained model and the test images
    const char* path = get_str(argc, argv, "--model", "models/cifar10.bin");
    Model m;
    if (!load_model(path, m)) {
        printf("could not read model %s (train one first with fnn_train --save)\n", path);
        return 1;
    }
    std::string data = get_str(argc, argv, "--data", m.dataset.c_str());
    Dataset trAll, te;
    if (!load_dataset(data, get_str(argc, argv, "--data-dir", "data"), trAll, te)) return 1;

    int runs = get_int(argc, argv, "--runs", 2000);
    bool quick = has_flag(argc, argv, "--quick");
    if (quick) runs = 200;
    printf("# model %s (%s, %s), %d test images\n", path, sizes_str(m.sizes).c_str(), act_name(m.act), te.n);

    // copy the test images to the GPU once
    TestGpu tg;
    tg.n = te.n;
    tg.D = te.D;
    CUDA_CHECK(cudaMalloc(&tg.dX, te.x.size()));
    CUDA_CHECK(cudaMalloc(&tg.dPred, te.n * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(tg.dX, te.x.data(), te.x.size(), cudaMemcpyHostToDevice));

    printf("\n--- accuracy and throughput vs precision (whole test set) ---\n");
    run_precision<double, double>(m, te, tg);
    run_precision<float, float>(m, te, tg);
    run_precision<__half, float>(m, te, tg);
    run_precision<__half, __half>(m, te, tg);

    printf("\n--- single-image latency (%d images) ---\n", runs);
    run_latency<float, float>(m, te, runs);
    run_latency<__half, float>(m, te, runs);
    run_latency_cpu(m, te, std::min(runs, 500));

    printf("\n--- batch size ---\n");
    int maxB = 1024;
    if (quick) maxB = 64;
    run_batches<float, float>(m, te, maxB);
    run_batches<__half, float>(m, te, maxB);

    printf("\n--- streams and CPU ---\n");
    run_streams(m, te);
    run_cpu_batch(m, te);

    cudaFree(tg.dX);
    cudaFree(tg.dPred);
    return 0;
}
