// fnn.cu - feedforward neural network (multilayer perceptron) trained with
// backpropagation, for image classification on the Jetson Orin Nano Super.
//
//   input (D) -> [Linear -> activation] x hidden layers -> Linear -> softmax (C classes)
//
// Training: mini-batch SGD with momentum and weight decay, cross-entropy loss.
// All matrix work is done by the GEMM kernels from Project 1 (ops_gpu.cuh).
//
// Modes (--mode):
//   train      train, validate each epoch, test at the end (default)
//   eval       evaluate a saved checkpoint, in fp32, fp16 (Tensor Cores) or int8
//   latency    real-time inference latency for several batch sizes (optional CUDA Graphs)
//   memory     allocate a network of the given size and time training steps (size limits)
//   selftest   GPU kernels against the CPU reference (GPU build only)
//   gradcheck  backpropagation against finite differences
//
// Every measurement is printed as "RESULT key=value ... | key=value ..." (configuration
// before the bar, measurements after), as in Project 1.
#include "common.h"
#include "data.h"
#ifdef CPU_ONLY
#include "ops_cpu.h"
namespace be = cpu;
#else
#include <type_traits>
#include "ops_gpu.cuh"
namespace be = gpu;
#endif
#include <map>
#include <array>
#include <cmath>

// ====================================================================== options
struct Options {
    std::map<std::string, std::string> kv;
    std::string get(const std::string &k, const std::string &def) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second;
    }
    int geti(const std::string &k, int def) const { return atoi(get(k, std::to_string(def)).c_str()); }
    double getd(const std::string &k, double def) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : atof(it->second.c_str());
    }
};

static std::vector<int> parse_ints(const std::string &s, char sep = ',') {
    std::vector<int> v;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(sep, i);
        if (j == std::string::npos) j = s.size();
        if (j > i) v.push_back(atoi(s.substr(i, j - i).c_str()));
        i = j + 1;
    }
    return v;
}
static std::pair<int, int> parse_range(const std::string &s, int lo, int hi) {
    if (s.empty()) return {lo, hi};
    size_t c = s.find(':');
    if (c == std::string::npos) die("ranges are written a:b");
    int a = c ? atoi(s.substr(0, c).c_str()) : lo;
    int b = c + 1 < s.size() ? atoi(s.substr(c + 1).c_str()) : hi;
    return {std::max(lo, a), std::min(hi, b)};
}
static const char *act_name(int a) { return a == ACT_RELU ? "relu" : a == ACT_SIGMOID ? "sigmoid" : "tanh"; }
static const char *gemm_name(int k) { return k == GEMM_NAIVE ? "naive" : k == GEMM_TILED ? "tiled" : "reg"; }
static const char *data_name(int k) {
    return k == DATA_GPU ? "gpu" : k == DATA_HOST ? "host" : k == DATA_ASYNC ? "async" : "zerocopy";
}
static int round16(int x) { return (x + 15) / 16 * 16; }
static int pad4(int x) { return (x + 3) / 4 * 4; }

// ====================================================================== network
struct Layer {
    int in = 0, out = 0;
    real *W = nullptr, *b = nullptr, *dW = nullptr, *db = nullptr, *V = nullptr, *Vb = nullptr;
    real *Z = nullptr;    // pre-activation (unfused path, logits of the last layer)
    real *A = nullptr;    // activation output (hidden layers)
    real *dZ = nullptr;   // gradient w.r.t. Z; also holds dA before act_backward (in place)
    half_t *Wh = nullptr, *Ah = nullptr, *dZh = nullptr;   // FP16 copies (mixed precision)
};

struct Net {
    std::vector<Layer> L;
    int D = 0, C = 0, rows = 0;   // rows allocated for activations (max batch, multiple of 16)
    bool half_bufs = false;       // FP16 copies allocated
    real *Xb = nullptr;           // input batch
    half_t *Xh = nullptr;
    int *yb = nullptr, *pred = nullptr, *correct = nullptr;
    real *loss = nullptr;
    size_t param_count = 0, bytes = 0;

    template <class T> T *alloc(size_t n, const char *what) {
        bytes += n * sizeof(T);
        T *p = be::dalloc<T>(n, what);
        be::dzero(p, n);
        return p;
    }

    void build(int D_, const std::vector<int> &hidden, int C_, int max_batch, bool want_half, Rng &rng, int act) {
        D = D_; C = C_; rows = round16(max_batch); half_bufs = want_half;
        std::vector<int> dims = {D};
        for (int h : hidden) dims.push_back(h);
        dims.push_back(C);
        Xb = alloc<real>((size_t)rows * D, "input batch");
        yb = alloc<int>(rows, "labels");
        pred = alloc<int>(rows, "predictions");
        correct = alloc<int>(1, "correct");
        loss = alloc<real>(1, "loss");
        if (want_half) Xh = alloc<half_t>((size_t)rows * D, "input fp16");
        std::vector<real> host;
        for (size_t l = 0; l + 1 < dims.size(); l++) {
            Layer y;
            y.in = dims[l]; y.out = dims[l + 1];
            size_t nw = (size_t)y.in * y.out, na = (size_t)rows * y.out;
            y.W = alloc<real>(nw, "W"); y.dW = alloc<real>(nw, "dW"); y.V = alloc<real>(nw, "momentum");
            y.b = alloc<real>(y.out, "b"); y.db = alloc<real>(y.out, "db"); y.Vb = alloc<real>(y.out, "momentum b");
            y.Z = alloc<real>(na, "Z"); y.A = alloc<real>(na, "A"); y.dZ = alloc<real>(na, "dZ");
            if (want_half) {
                y.Wh = alloc<half_t>(nw, "W fp16"); y.Ah = alloc<half_t>(na, "A fp16"); y.dZh = alloc<half_t>(na, "dZ fp16");
            }
            // He initialisation for ReLU, Xavier (1/fan_in) for sigmoid/tanh; biases start at 0.
            double sd = sqrt((act == ACT_RELU ? 2.0 : 1.0) / y.in);
            host.resize(nw);
            for (size_t i = 0; i < nw; i++) host[i] = (real)(sd * rng.normal());
            be::h2d(y.W, host.data(), nw);
            param_count += nw + y.out;
            L.push_back(y);
        }
        refresh_half();
    }

    void refresh_half() {
        if (!half_bufs) return;
#ifndef USE_DOUBLE
        for (size_t l = 0; l + 1 < L.size(); l++) be::to_half(L[l].W, L[l].Wh, (size_t)L[l].in * L[l].out, 1);
#endif
    }

    void release() {
        for (Layer &y : L) {
            for (real *p : {y.W, y.b, y.dW, y.db, y.V, y.Vb, y.Z, y.A, y.dZ}) be::dfree(p);
            for (half_t *p : {y.Wh, y.Ah, y.dZh}) be::dfree(p);
        }
        be::dfree(Xb); be::dfree(Xh); be::dfree(yb); be::dfree(pred); be::dfree(correct); be::dfree(loss);
        L.clear();
    }

    std::string shape() const {
        std::string s;
        for (size_t l = 0; l + 1 < L.size(); l++) s += (l ? "x" : "") + std::to_string(L[l].out);
        return s.empty() ? "0" : s;
    }
};

// ---------------------------------------------------------------------- profiling
// With --profile 1 each phase is bracketed by device synchronisations and timed.
enum { P_DATA, P_FWD_GEMM, P_FWD_ELEM, P_LOSS, P_BWD_GEMM, P_BWD_ELEM, P_UPDATE, P_COUNT };
static const char *prof_name[P_COUNT] = {"data", "fwd_gemm", "fwd_elementwise", "softmax_loss",
                                         "bwd_gemm", "bwd_elementwise", "update"};
static bool g_profile = false;
static double g_prof[P_COUNT];
template <class F> static void prof(int cat, F f) {
    if (!g_profile) { f(); return; }
    be::dsync();
    double t0 = now_ms();
    f();
    be::dsync();
    g_prof[cat] += now_ms() - t0;
}

// ---------------------------------------------------------------------- forward / backward
// Forward pass for M rows of X (already on the device). half_path: hidden-layer GEMMs on
// Tensor Cores with FP16 inputs (mixed-precision training or FP16 inference).
static void forward(Net &net, const real *X, int M, bool half_path) {
    int nl = (int)net.L.size();
#ifndef USE_DOUBLE
    int Mg = half_path ? round16(M) : M;
    if (half_path) prof(P_FWD_ELEM, [&] { be::to_half(X, net.Xh, (size_t)Mg * net.D, 1); });
#else
    (void)half_path;
#endif
    for (int l = 0; l < nl; l++) {
        Layer &y = net.L[l];
        const real *Ain = l == 0 ? X : net.L[l - 1].A;
        bool last = l == nl - 1;
        if (last) {
            prof(P_FWD_GEMM, [&] { be::gemm(false, false, M, y.out, y.in, Ain, y.in, y.W, y.out, y.Z, y.out, EPI_BIAS, y.b, nullptr, g.act); });
        }
#ifndef USE_DOUBLE
        else if (half_path) {
            const half_t *Ah = l == 0 ? net.Xh : net.L[l - 1].Ah;
            prof(P_FWD_GEMM, [&] { be::gemm_half(false, false, Mg, y.out, y.in, Ah, y.in, y.Wh, y.out, y.Z, y.out); });
            prof(P_FWD_ELEM, [&] { be::bias_act(y.Z, y.b, y.A, y.Ah, Mg, y.out, g.act); });
        }
#endif
        else if (g.fused) {
            prof(P_FWD_GEMM, [&] { be::gemm(false, false, M, y.out, y.in, Ain, y.in, y.W, y.out, nullptr, y.out, EPI_BIAS_ACT, y.b, y.A, g.act); });
        } else {
            prof(P_FWD_GEMM, [&] { be::gemm(false, false, M, y.out, y.in, Ain, y.in, y.W, y.out, y.Z, y.out, EPI_NONE, nullptr, nullptr, g.act); });
            prof(P_FWD_ELEM, [&] { be::bias_act(y.Z, y.b, y.A, nullptr, M, y.out, g.act); });
        }
    }
}

// Backward pass after softmax_xent has written dZ of the last layer (already scaled).
static void backward(Net &net, const real *X, int M, bool half_path) {
    int nl = (int)net.L.size();
    for (int l = nl - 1; l >= 0; l--) {
        Layer &y = net.L[l];
        const real *Ain = l == 0 ? X : net.L[l - 1].A;
        bool tc = false;
#ifndef USE_DOUBLE
        tc = half_path && l != nl - 1;
        if (tc) {
            const half_t *Ah = l == 0 ? net.Xh : net.L[l - 1].Ah;
            prof(P_BWD_GEMM, [&] { be::gemm_half(true, false, y.in, y.out, M, Ah, y.in, y.dZh, y.out, y.dW, y.out); });
        } else
#endif
            prof(P_BWD_GEMM, [&] { be::gemm(true, false, y.in, y.out, M, Ain, y.in, y.dZ, y.out, y.dW, y.out, EPI_NONE, nullptr, nullptr, g.act); });
        prof(P_BWD_ELEM, [&] { be::colsum(y.dZ, y.db, M, y.out); });
        if (l == 0) break;
        Layer &p = net.L[l - 1];
#ifndef USE_DOUBLE
        if (tc)
            prof(P_BWD_GEMM, [&] { be::gemm_half(false, true, M, y.in, y.out, y.dZh, y.out, y.Wh, y.out, p.dZ, y.in); });
        else
#endif
            prof(P_BWD_GEMM, [&] { be::gemm(false, true, M, y.in, y.out, y.dZ, y.out, y.W, y.out, p.dZ, y.in, EPI_NONE, nullptr, nullptr, g.act); });
        // dZ_prev = dA_prev * act'(A_prev), in place; FP16 copy for the next Tensor Core GEMMs
        prof(P_BWD_ELEM, [&] { be::act_backward(p.dZ, p.A, p.dZ, half_path ? p.dZh : nullptr, (size_t)M * y.in, g.act); });
    }
}

struct TrainParams {
    real lr = 0.01f, mu = 0.9f, wd = 5e-4f, loss_scale = 1;
    bool half_path = false;
};

static void update(Net &net, const TrainParams &tp) {
    real gs = 1 / tp.loss_scale;
    prof(P_UPDATE, [&] {
        for (Layer &y : net.L) {
            be::sgd(y.W, y.dW, y.V, (size_t)y.in * y.out, tp.lr, tp.mu, tp.wd, gs);
            be::sgd(y.b, y.db, y.Vb, y.out, tp.lr, tp.mu, 0, gs);
        }
        if (tp.half_path) net.refresh_half();
    });
}

// One SGD step on M rows already on the device (X, y). Loss and correct counts accumulate.
static void train_step(Net &net, const real *X, const int *y, int M, const TrainParams &tp) {
    forward(net, X, M, tp.half_path);
    Layer &last = net.L.back();
    prof(P_LOSS, [&] { be::softmax_xent(last.Z, y, last.dZ, M, net.C, tp.loss_scale / M, net.loss, net.correct, nullptr); });
    backward(net, X, M, tp.half_path);
    update(net, tp);
}

// ====================================================================== INT8 inference
#ifndef USE_DOUBLE
struct QLayer { int in, out, Kp; int8_t *Wq; float *sw; float s_in; };
struct Int8Net {
    std::vector<QLayer> Q;
    std::vector<int8_t *> act;     // quantized input of each layer (rows x Kp)
    int rows = 0;
};

// Post-training quantization: symmetric per-output-channel weight scales, per-tensor
// activation scales from the largest |value| seen on calibration images.
static Int8Net build_int8(Net &net, const std::vector<float> &act_max) {
    Int8Net q;
    q.rows = net.rows;
    for (size_t l = 0; l < net.L.size(); l++) {
        Layer &y = net.L[l];
        QLayer z;
        z.in = y.in; z.out = y.out; z.Kp = pad4(y.in);
        std::vector<float> W((size_t)y.in * y.out), sw(y.out);
        be::d2h(W.data(), y.W, W.size());
        std::vector<int8_t> Wq((size_t)y.out * z.Kp, 0);
        for (int n = 0; n < y.out; n++) {
            float mx = 0;
            for (int k = 0; k < y.in; k++) mx = std::max(mx, fabsf(W[(size_t)k * y.out + n]));
            sw[n] = mx > 0 ? mx / 127.0f : 1.0f;
            for (int k = 0; k < y.in; k++) Wq[(size_t)n * z.Kp + k] = cpu::sat8(W[(size_t)k * y.out + n] / sw[n]);
        }
        z.s_in = act_max[l] > 0 ? act_max[l] / 127.0f : 1.0f;
        z.Wq = be::dalloc<int8_t>(Wq.size(), "int8 W");
        be::h2d(z.Wq, Wq.data(), Wq.size());
        z.sw = be::dalloc<float>(y.out, "int8 scales");
        be::h2d(z.sw, sw.data(), sw.size());
        int8_t *a = be::dalloc<int8_t>((size_t)net.rows * z.Kp, "int8 activations");
        be::dzero(a, (size_t)net.rows * z.Kp);
        q.act.push_back(a);
        q.Q.push_back(z);
    }
    return q;
}

static void forward_int8(Net &net, Int8Net &q, const real *X, int M) {
    int nl = (int)q.Q.size();
    be::quantize(X, q.act[0], M, net.D, q.Q[0].Kp, 1.0f / q.Q[0].s_in);
    for (int l = 0; l < nl; l++) {
        QLayer &z = q.Q[l];
        if (l == nl - 1)
            be::gemm_int8(M, z.out, z.Kp, q.act[l], z.Wq, z.sw, z.s_in, net.L[l].b, 0, 0, net.L[l].Z, nullptr, 0);
        else
            be::gemm_int8(M, z.out, z.Kp, q.act[l], z.Wq, z.sw, z.s_in, net.L[l].b, 1, 1.0f / q.Q[l + 1].s_in,
                          nullptr, q.act[l + 1], q.Q[l + 1].Kp);
    }
}
#endif

// ====================================================================== data on the device
enum { INFER_FP32 = 0, INFER_FP16 = 1, INFER_INT8 = 2 };

struct DeviceData {
    Benchmark bm;
    int data_mode = DATA_GPU;
    int n_pool = 0, n_val = 0;            // training pool = [0, n_pool), validation = [n_pool, n_pool + n_val)
    const real *dtrX = nullptr, *dteX = nullptr;   // device-visible pointers (gpu / zerocopy modes)
    const int *dtrY = nullptr, *dteY = nullptr;
    int *d_idx = nullptr;                 // batch indices on the device
    int *d_seq = nullptr;                 // 0, 1, 2, ... (sequential evaluation)
    real *hX = nullptr;                   // pinned staging for host modes
    int *hY = nullptr;
};

static HostAlloc host_alloc_for(int mode) {
#ifdef CPU_ONLY
    (void)mode;
    return plain_alloc;
#else
    if (mode == DATA_ZEROCOPY)
        return [](size_t n) -> void * { void *p = nullptr; return cudaHostAlloc(&p, n, cudaHostAllocMapped) == cudaSuccess ? p : nullptr; };
    if (mode == DATA_HOST || mode == DATA_ASYNC)
        return [](size_t n) -> void * { void *p = nullptr; return cudaMallocHost(&p, n) == cudaSuccess ? p : nullptr; };
    return plain_alloc;
#endif
}

template <class T> static const T *device_view(T *host, size_t n, int mode, const char *what) {
#ifdef CPU_ONLY
    (void)n; (void)mode; (void)what;
    return host;
#else
    if (mode == DATA_ZEROCOPY) {
        T *d = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer((void **)&d, host, 0));
        return d;
    }
    if (mode == DATA_GPU) {
        T *d = be::dalloc<T>(n, what);
        be::h2d(d, host, n);
        return d;
    }
    return nullptr;
#endif
}

static void setup_data(DeviceData &dd, const Options &o, int max_batch) {
    std::string ds = o.get("dataset", "cifar10"), dir = o.get("data-dir", "data/" + ds);
    dd.data_mode = o.get("data", "gpu") == "host" ? DATA_HOST : o.get("data", "gpu") == "async" ? DATA_ASYNC
                 : o.get("data", "gpu") == "zerocopy" ? DATA_ZEROCOPY : DATA_GPU;
#ifdef CPU_ONLY
    dd.data_mode = DATA_GPU;
#endif
    HostAlloc ha = host_alloc_for(dd.data_mode);
    double t0 = now_ms();
    if (ds == "cifar10") dd.bm = load_cifar10(dir, ha);
    else if (ds == "mnist" || ds == "fashion") dd.bm = load_mnist_like(dir, ds, ha);
    else if (ds == "synthetic")
        dd.bm = synthetic(o.geti("synthetic-train", 4096), o.geti("synthetic-test", 1024), o.geti("input-dim", 3072),
                          o.geti("classes", 10), ha);
    else die("unknown --dataset (cifar10, mnist, fashion, synthetic)");
    dd.n_val = std::min(o.geti("val", 5000), dd.bm.train.n / 5);
    dd.n_pool = dd.bm.train.n - dd.n_val;
    if (ds != "synthetic") normalize(dd.bm, dd.n_pool);
    printf("data dataset=%s train_pool=%d val=%d test=%d dim=%d classes=%d load_ms=%.0f mode=%s\n", ds.c_str(),
           dd.n_pool, dd.n_val, dd.bm.test.n, dd.bm.train.d, dd.bm.train.c, now_ms() - t0, data_name(dd.data_mode));
    Dataset &tr = dd.bm.train, &te = dd.bm.test;
    dd.dtrX = device_view(tr.x, (size_t)tr.n * tr.d, dd.data_mode, "train images");
    dd.dtrY = device_view(tr.y, (size_t)tr.n, dd.data_mode, "train labels");
    dd.dteX = device_view(te.x, (size_t)te.n * te.d, dd.data_mode, "test images");
    dd.dteY = device_view(te.y, (size_t)te.n, dd.data_mode, "test labels");
    int nmax = std::max(tr.n, te.n);
    dd.d_idx = be::dalloc<int>(2 * (size_t)nmax, "batch indices");   // pool + replayed samples
    dd.d_seq = be::dalloc<int>(nmax, "sequence");
    std::vector<int> seq(nmax);
    for (int i = 0; i < nmax; i++) seq[i] = i;
    be::h2d(dd.d_seq, seq.data(), nmax);
    dd.hX = (real *)host_alloc_for(DATA_HOST)((size_t)round16(max_batch) * tr.d * sizeof(real));
    dd.hY = (int *)host_alloc_for(DATA_HOST)((size_t)round16(max_batch) * sizeof(int));
}

// Put rows idx[0..M) of a set into net.Xb / net.yb. d_idx: same indices on the device.
static void load_batch(DeviceData &dd, Net &net, bool test, const int *idx_h, const int *idx_d, int M) {
    const Dataset &s = test ? dd.bm.test : dd.bm.train;
    if (dd.data_mode == DATA_GPU || dd.data_mode == DATA_ZEROCOPY) {
        be::gather(test ? dd.dteX : dd.dtrX, idx_d, net.Xb, M, s.d);
        be::gather_labels(test ? dd.dteY : dd.dtrY, idx_d, net.yb, M);
    } else {
        for (int m = 0; m < M; m++) {
            memcpy(dd.hX + (size_t)m * s.d, s.x + (size_t)idx_h[m] * s.d, s.d * sizeof(real));
            dd.hY[m] = s.y[idx_h[m]];
        }
        be::h2d(net.Xb, dd.hX, (size_t)M * s.d);
        be::h2d(net.yb, dd.hY, M);
    }
}

struct EvalResult { double loss = 0, acc = 0, ms = 0; std::vector<long> confusion; };

// Evaluate rows [start, start+count) of the training array (validation) or of the test set.
static EvalResult evaluate(DeviceData &dd, Net &net, bool test, int start, int count, int infer, bool confusion,
                           void *qnet = nullptr) {
    EvalResult r;
    int B = net.rows, C = net.C;
    if (confusion) r.confusion.assign((size_t)C * C, 0);
    std::vector<int> idx(B), preds(B), labels(B);
    be::dzero(net.loss, 1);
    be::dzero(net.correct, 1);
    double t0 = now_ms();
    for (int s0 = 0; s0 < count; s0 += B) {
        int M = std::min(B, count - s0);
        for (int m = 0; m < M; m++) idx[m] = start + s0 + m;
        load_batch(dd, net, test, idx.data(), dd.d_seq + start + s0, M);
        if (infer == INFER_INT8) {
#ifndef USE_DOUBLE
            forward_int8(net, *(Int8Net *)qnet, net.Xb, M);
#endif
        } else {
            forward(net, net.Xb, M, infer == INFER_FP16);
        }
        be::softmax_xent(net.L.back().Z, net.yb, nullptr, M, C, 1, net.loss, net.correct, confusion ? net.pred : nullptr);
        if (confusion) {
            be::d2h(preds.data(), net.pred, M);
            be::d2h(labels.data(), net.yb, M);
            for (int m = 0; m < M; m++) r.confusion[(size_t)labels[m] * C + preds[m]]++;
        }
    }
    real loss;
    int correct;
    be::d2h(&loss, net.loss, 1);
    be::d2h(&correct, net.correct, 1);
    r.ms = now_ms() - t0;
    r.loss = count ? loss / count : 0;
    r.acc = count ? (double)correct / count : 0;
    return r;
}

// ====================================================================== checkpoints
static void save_ckpt(Net &net, const std::string &path) {
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) die("cannot write checkpoint");
    int nl = (int)net.L.size(), rs = (int)sizeof(real);
    fwrite("FNNCKPT1", 1, 8, f);
    fwrite(&rs, 4, 1, f);
    fwrite(&nl, 4, 1, f);
    for (Layer &y : net.L) { fwrite(&y.in, 4, 1, f); fwrite(&y.out, 4, 1, f); }
    std::vector<real> h;
    for (Layer &y : net.L)
        for (auto pr : {std::make_pair(y.W, (size_t)y.in * y.out), std::make_pair(y.b, (size_t)y.out),
                        std::make_pair(y.V, (size_t)y.in * y.out), std::make_pair(y.Vb, (size_t)y.out)}) {
            h.resize(pr.second);
            be::d2h(h.data(), pr.first, pr.second);
            fwrite(h.data(), sizeof(real), pr.second, f);
        }
    fclose(f);
}

static std::vector<int> ckpt_hidden(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) die("cannot open checkpoint");
    char magic[8];
    int rs, nl;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "FNNCKPT1", 8) || fread(&rs, 4, 1, f) != 1 ||
        fread(&nl, 4, 1, f) != 1 || rs != (int)sizeof(real))
        die("bad checkpoint (or different precision build)");
    std::vector<int> hidden;
    for (int l = 0; l < nl; l++) {
        int in, out;
        if (fread(&in, 4, 1, f) != 1 || fread(&out, 4, 1, f) != 1) die("bad checkpoint");
        if (l + 1 < nl) hidden.push_back(out);
    }
    fclose(f);
    return hidden;
}

static void load_ckpt(Net &net, const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) die("cannot open checkpoint");
    char magic[8];
    int rs, nl;
    if (fread(magic, 1, 8, f) != 8 || fread(&rs, 4, 1, f) != 1 || fread(&nl, 4, 1, f) != 1) die("bad checkpoint");
    if (nl != (int)net.L.size()) die("checkpoint layer count differs from --hidden");
    for (Layer &y : net.L) {
        int in, out;
        if (fread(&in, 4, 1, f) != 1 || fread(&out, 4, 1, f) != 1 || in != y.in || out != y.out)
            die("checkpoint shape differs from the network");
    }
    std::vector<real> h;
    for (Layer &y : net.L)
        for (auto pr : {std::make_pair(y.W, (size_t)y.in * y.out), std::make_pair(y.b, (size_t)y.out),
                        std::make_pair(y.V, (size_t)y.in * y.out), std::make_pair(y.Vb, (size_t)y.out)}) {
            h.resize(pr.second);
            if (fread(h.data(), sizeof(real), pr.second, f) != pr.second) die("truncated checkpoint");
            be::h2d(pr.first, h.data(), pr.second);
        }
    fclose(f);
    net.refresh_half();
}

// ====================================================================== common setup
static std::string config_string(const Options &o, const Net &net, int B, const char *precision, int data_mode) {
    char buf[512];
    snprintf(buf, sizeof buf,
             "dataset=%s hidden=%s batch=%d precision=%s gemm=%s tile=%d fused=%d fast_math=%d act=%s "
             "softmax=%s data=%s threads=%d blocks=%d build=%s",
             o.get("dataset", "cifar10").c_str(), net.shape().c_str(), B, precision, gemm_name(g.gemm), TILE, g.fused,
             g.fast_math, act_name(g.act), g.softmax == SOFTMAX_WARP ? "warp" : "thread", data_name(data_mode),
             g.threads, g.blocks,
#ifdef CPU_ONLY
             "cpu"
#else
             "gpu"
#endif
    );
    return std::string(o.get("tag", "").empty() ? "" : "tag=" + o.get("tag", "") + " ") + buf;
}

static void apply_config(const Options &o) {
    g.threads = o.geti("threads", 256);
    g.blocks = o.geti("blocks", 0);
    std::string gm = o.get("gemm", "reg");
    g.gemm = gm == "naive" ? GEMM_NAIVE : gm == "tiled" ? GEMM_TILED : GEMM_REG;
    g.fused = o.geti("fused", 1);
    g.fast_math = o.geti("fast-math", 1);
#ifdef USE_DOUBLE
    g.fast_math = 0;
#endif
    std::string a = o.get("act", "relu");
    g.act = a == "sigmoid" ? ACT_SIGMOID : a == "tanh" ? ACT_TANH : ACT_RELU;
    g.softmax = o.get("softmax", "warp") == "thread" ? SOFTMAX_THREAD : SOFTMAX_WARP;
    g_profile = o.geti("profile", 0) != 0;
}

#ifndef CPU_ONLY
static void print_device() {
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    size_t fr, tot;
    CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
    printf("device name=\"%s\" cc=%d.%d sms=%d mem_total_mib=%zu mem_free_mib=%zu\n", p.name, p.major, p.minor,
           p.multiProcessorCount, tot >> 20, fr >> 20);
}
#endif

// ====================================================================== mode: train
static int mode_train(const Options &o) {
    int B = o.geti("batch", 128), epochs = o.geti("epochs", 20);
    std::string precision = o.get("precision", "fp32");
    TrainParams tp;
    tp.lr = (real)o.getd("lr", 0.01);
    tp.mu = (real)o.getd("momentum", 0.9);
    tp.wd = (real)o.getd("wd", 5e-4);
    double decay = o.getd("lr-decay", 0.5);
    int decay_every = o.geti("decay-every", 10);
    tp.half_path = precision == "mixed";
#ifdef USE_DOUBLE
    if (tp.half_path) die("mixed precision is not available in the double build");
#endif
    if (tp.half_path) {
        tp.loss_scale = (real)o.getd("loss-scale", 1024);
        if (B % 16) die("mixed precision needs --batch to be a multiple of 16");
    }
    DeviceData dd;
    setup_data(dd, o, B);
    std::vector<int> hidden = parse_ints(o.get("hidden", "1024,1024"));
    if (tp.half_path)
        for (int h : hidden)
            if (h % 16) die("mixed precision needs hidden widths that are multiples of 16");
    Rng rng((uint64_t)o.geti("seed", 1));
    Net net;
    net.build(dd.bm.train.d, hidden, dd.bm.train.c, B, tp.half_path, rng, g.act);
    if (!o.get("load", "").empty()) {
        load_ckpt(net, o.get("load", ""));
        printf("loaded checkpoint %s\n", o.get("load", "").c_str());
    }
    std::string cfg = config_string(o, net, B, precision.c_str(), dd.data_mode);
    printf("network params=%zu device_bytes=%zu %s\n", net.param_count, net.bytes, cfg.c_str());

    // Training pool: a range of the pool, optionally only some classes, plus replayed old data.
    auto rr = parse_range(o.get("train-range", ""), 0, dd.n_pool);
    std::vector<int> classes = parse_ints(o.get("classes", ""));
    std::vector<int> base;
    for (int i = rr.first; i < rr.second; i++)
        if (classes.empty() || std::find(classes.begin(), classes.end(), dd.bm.train.y[i]) != classes.end())
            base.push_back(i);
    auto rp = parse_range(o.get("replay-range", "0:0"), 0, dd.n_pool);
    int replay = std::min(o.geti("replay-count", 0), std::max(0, rp.second - rp.first));
    int max_steps = o.geti("max-steps", 0);
    bool sync_each = o.geti("sync-every-step", 0) != 0;
    printf("pool base=%zu replay=%d range=%d:%d classes=%s\n", base.size(), replay, rr.first, rr.second,
           o.get("classes", "all").c_str());
    if ((int)base.size() + replay < B) die("training pool is smaller than one batch");

#ifndef CPU_ONLY
    cudaStream_t cs = nullptr;
    cudaEvent_t ev_copy[2], ev_done[2];
    real *aX[2] = {nullptr, nullptr}, *ahX[2] = {nullptr, nullptr};
    int *aY[2] = {nullptr, nullptr}, *ahY[2] = {nullptr, nullptr};
    if (dd.data_mode == DATA_ASYNC) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
        for (int s = 0; s < 2; s++) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_copy[s], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_done[s], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventRecord(ev_copy[s], cs));
            CUDA_CHECK(cudaEventRecord(ev_done[s], gpu::stream));
            aX[s] = be::dalloc<real>((size_t)B * net.D, "async X");
            aY[s] = be::dalloc<int>(B, "async y");
            CUDA_CHECK(cudaMallocHost((void **)&ahX[s], (size_t)B * net.D * sizeof(real)));
            CUDA_CHECK(cudaMallocHost((void **)&ahY[s], (size_t)B * sizeof(int)));
        }
    }
#endif

    Rng drng((uint64_t)o.geti("seed", 1) + 99);
    double train_ms = 0, best_val = 0;
    long steps_total = 0;
    EvalResult vr;
    for (int ep = 0; ep < epochs; ep++) {
        TrainParams cur = tp;
        cur.lr = (real)(tp.lr * pow(decay, ep / std::max(1, decay_every)));
        std::vector<int> pool = base;
        for (int k = 0; k < replay; k++) pool.push_back(rp.first + drng.below(rp.second - rp.first));
        shuffle(pool, drng);
        int nb = (int)pool.size() / B;                       // drop the last partial batch
        if (max_steps > 0) nb = std::min(nb, max_steps);
        if (dd.data_mode == DATA_GPU || dd.data_mode == DATA_ZEROCOPY) be::h2d(dd.d_idx, pool.data(), pool.size());
        be::dzero(net.loss, 1);
        be::dzero(net.correct, 1);
        be::dsync();
        double t0 = now_ms();
        if (dd.data_mode != DATA_ASYNC) {
            for (int k = 0; k < nb; k++) {
                prof(P_DATA, [&] { load_batch(dd, net, false, pool.data() + (size_t)k * B, dd.d_idx + (size_t)k * B, B); });
                train_step(net, net.Xb, net.yb, B, cur);
                if (sync_each) { real tmp; be::d2h(&tmp, net.loss, 1); }
            }
        }
#ifndef CPU_ONLY
        else {
            // Double buffering: the CPU gathers batch k+1 into pinned memory and a copy
            // stream uploads it while the GPU trains on batch k.
            int D = net.D;
            auto stage = [&](int k, int s) {
                CUDA_CHECK(cudaEventSynchronize(ev_copy[s]));     // previous upload from this buffer finished
                for (int m = 0; m < B; m++) {
                    int i = pool[(size_t)k * B + m];
                    memcpy(ahX[s] + (size_t)m * D, dd.bm.train.x + (size_t)i * D, D * sizeof(real));
                    ahY[s][m] = dd.bm.train.y[i];
                }
                CUDA_CHECK(cudaStreamWaitEvent(cs, ev_done[s], 0)); // GPU finished with this device buffer
                CUDA_CHECK(cudaMemcpyAsync(aX[s], ahX[s], (size_t)B * D * sizeof(real), cudaMemcpyHostToDevice, cs));
                CUDA_CHECK(cudaMemcpyAsync(aY[s], ahY[s], (size_t)B * sizeof(int), cudaMemcpyHostToDevice, cs));
                CUDA_CHECK(cudaEventRecord(ev_copy[s], cs));
            };
            if (nb > 0) stage(0, 0);
            for (int k = 0; k < nb; k++) {
                int s = k % 2;
                CUDA_CHECK(cudaStreamWaitEvent(gpu::stream, ev_copy[s], 0));
                train_step(net, aX[s], aY[s], B, cur);
                CUDA_CHECK(cudaEventRecord(ev_done[s], gpu::stream));
                if (k + 1 < nb) stage(k + 1, (k + 1) % 2);       // overlaps with step k on the GPU
                if (sync_each) { real tmp; be::d2h(&tmp, net.loss, 1); }
            }
        }
#endif
        be::dsync();
        double ep_ms = now_ms() - t0;
        train_ms += ep_ms;
        steps_total += nb;
        real loss_sum;
        int corr;
        be::d2h(&loss_sum, net.loss, 1);
        be::d2h(&corr, net.correct, 1);
        double seen = (double)nb * B;
        vr = evaluate(dd, net, false, dd.n_pool, dd.n_val, INFER_FP32, false);
        best_val = std::max(best_val, vr.acc);
        printf("EPOCH epoch=%d lr=%.5f steps=%d train_loss=%.4f train_acc=%.4f val_loss=%.4f val_acc=%.4f "
               "epoch_ms=%.1f step_ms=%.3f images_per_s=%.0f\n",
               ep + 1, (double)cur.lr, nb, seen ? loss_sum / seen : 0, seen ? corr / seen : 0, vr.loss, vr.acc,
               ep_ms, nb ? ep_ms / nb : 0, ep_ms > 0 ? seen / (ep_ms / 1e3) : 0);
        fflush(stdout);
        if (!std::isfinite((double)loss_sum)) { printf("training diverged (non-finite loss)\n"); break; }
    }
    if (!o.get("save", "").empty()) {
        save_ckpt(net, o.get("save", ""));
        printf("saved checkpoint %s\n", o.get("save", "").c_str());
    }
    bool want_conf = o.geti("confusion", 1) != 0;
    EvalResult tr = evaluate(dd, net, true, 0, dd.bm.test.n, INFER_FP32, want_conf);
    printf("RESULT exp=%s %s epochs=%d lr=%g | train_s=%.3f step_ms=%.4f images_per_s=%.0f val_acc=%.4f "
           "best_val_acc=%.4f test_loss=%.4f test_acc=%.4f test_eval_ms=%.1f\n",
           o.get("exp", "train").c_str(), cfg.c_str(), epochs, (double)tp.lr, train_ms / 1e3,
           steps_total ? train_ms / steps_total : 0, train_ms > 0 ? steps_total * (double)B / (train_ms / 1e3) : 0,
           vr.acc, best_val, tr.loss, tr.acc, tr.ms);
    if (want_conf) {
        int C = net.C;
        for (int c = 0; c < C; c++) {
            long row = 0;
            printf("CONFUSION class=%s", dd.bm.class_names[c].c_str());
            for (int k = 0; k < C; k++) { printf(" %ld", tr.confusion[(size_t)c * C + k]); row += tr.confusion[(size_t)c * C + k]; }
            printf(" | class_acc=%.4f\n", row ? (double)tr.confusion[(size_t)c * C + c] / row : 0);
        }
    }
    if (g_profile) {
        double tot = 0;
        for (int c = 0; c < P_COUNT; c++) tot += g_prof[c];
        for (int c = 0; c < P_COUNT; c++)
            printf("RESULT exp=profile %s phase=%s | ms_per_step=%.4f share=%.3f\n", cfg.c_str(), prof_name[c],
                   steps_total ? g_prof[c] / steps_total : 0, tot > 0 ? g_prof[c] / tot : 0);
    }
    net.release();
    return 0;
}

// ====================================================================== mode: eval
#ifndef USE_DOUBLE
static std::vector<float> calibrate(DeviceData &dd, Net &net, int n_calib) {
    // Largest |value| of each layer's input over the first n_calib training images (FP32 model).
    std::vector<float> mx(net.L.size(), 0.0f);
    std::vector<float> h;
    std::vector<int> idx(net.rows);
    for (int s0 = 0; s0 < n_calib; s0 += net.rows) {
        int M = std::min(net.rows, n_calib - s0);
        for (int m = 0; m < M; m++) idx[m] = s0 + m;
        load_batch(dd, net, false, idx.data(), dd.d_seq + s0, M);
        forward(net, net.Xb, M, false);
        for (size_t l = 0; l < net.L.size(); l++) {
            const real *src = l == 0 ? net.Xb : net.L[l - 1].A;
            size_t n = (size_t)M * net.L[l].in;
            h.resize(n);
            be::d2h(h.data(), src, n);
            for (float v : h) mx[l] = std::max(mx[l], fabsf(v));
        }
    }
    return mx;
}
#endif

static int mode_eval(const Options &o) {
    std::string ck = o.get("load", "");
    if (ck.empty()) die("--mode eval needs --load CHECKPOINT");
    int B = o.geti("batch", 256);
    DeviceData dd;
    setup_data(dd, o, B);
    Rng rng(1);
    Net net;
    std::vector<std::string> kinds;
    for (const std::string &k : {"fp32", "fp16", "int8"})
        if (o.get("infer", "fp32,fp16,int8").find(k) != std::string::npos) kinds.push_back(k);
    bool need_half = std::find(kinds.begin(), kinds.end(), "fp16") != kinds.end();
#ifdef USE_DOUBLE
    need_half = false;
#endif
    net.build(dd.bm.train.d, ckpt_hidden(ck), dd.bm.train.c, B, need_half, rng, g.act);
    load_ckpt(net, ck);
    std::string cfg = config_string(o, net, B, "eval", dd.data_mode);
    for (const std::string &k : kinds) {
        int infer = k == "fp16" ? INFER_FP16 : k == "int8" ? INFER_INT8 : INFER_FP32;
        void *q = nullptr;
#ifndef USE_DOUBLE
        Int8Net qn;
        if (infer == INFER_INT8) {
            qn = build_int8(net, calibrate(dd, net, o.geti("calib", 1000)));
            q = &qn;
        }
        if (infer == INFER_FP16) {
            for (int h : ckpt_hidden(ck))
                if (h % 16) die("fp16 inference needs hidden widths that are multiples of 16");
        }
#else
        if (infer != INFER_FP32) continue;
#endif
        evaluate(dd, net, true, 0, std::min(dd.bm.test.n, 2 * B), infer, false, q);   // warm-up
        EvalResult r = evaluate(dd, net, true, 0, dd.bm.test.n, infer, false, q);
        printf("RESULT exp=%s %s infer=%s | test_acc=%.4f test_loss=%.4f eval_ms=%.2f images_per_s=%.0f\n",
               o.get("exp", "eval").c_str(), cfg.c_str(), k.c_str(), r.acc, r.loss, r.ms,
               r.ms > 0 ? dd.bm.test.n / (r.ms / 1e3) : 0);
        fflush(stdout);
    }
    return 0;
}

// ====================================================================== mode: latency
static int mode_latency(const Options &o) {
#ifdef CPU_ONLY
    bool use_graph = false;
#else
    bool use_graph = o.geti("graph", 0) != 0;
#endif
    std::vector<int> batches = parse_ints(o.get("batches", "1,8,32,128,512"));
    int maxB = *std::max_element(batches.begin(), batches.end());
    int iters = o.geti("iters", 500);
    DeviceData dd;
    setup_data(dd, o, maxB);
    Rng rng(1);
    Net net;
    std::string ck = o.get("load", "");
    std::vector<int> hidden = ck.empty() ? parse_ints(o.get("hidden", "1024,1024")) : ckpt_hidden(ck);
    std::string kinds = o.get("infer", "fp32");
    bool need_half = kinds.find("fp16") != std::string::npos;
#ifdef USE_DOUBLE
    need_half = false;
#endif
    net.build(dd.bm.train.d, hidden, dd.bm.train.c, maxB, need_half, rng, g.act);
    if (!ck.empty()) load_ckpt(net, ck);
    std::string cfg = config_string(o, net, 0, "latency", dd.data_mode);
#ifndef USE_DOUBLE
    Int8Net qn;
    bool have_q = false;
#endif
    // Pinned host buffers: one batch of test images in, predicted classes out.
    real *hin = (real *)host_alloc_for(DATA_HOST)((size_t)net.rows * net.D * sizeof(real));
    int *hpred = (int *)host_alloc_for(DATA_HOST)((size_t)net.rows * sizeof(int));
    memcpy(hin, dd.bm.test.x, (size_t)std::min(net.rows, dd.bm.test.n) * net.D * sizeof(real));
    for (const std::string &k : {"fp32", "fp16", "int8"}) {
        if (kinds.find(k) == std::string::npos) continue;
        int infer = k == "fp16" ? INFER_FP16 : k == "int8" ? INFER_INT8 : INFER_FP32;
#ifdef USE_DOUBLE
        if (infer != INFER_FP32) continue;
#else
        if (infer == INFER_INT8 && !have_q) { qn = build_int8(net, calibrate(dd, net, o.geti("calib", 1000))); have_q = true; }
#endif
        for (int B : batches) {
            // One inference = copy B images in, forward pass, argmax, copy B predictions out.
            auto once = [&]() {
#ifdef CPU_ONLY
                memcpy(net.Xb, hin, (size_t)B * net.D * sizeof(real));
#else
                CUDA_CHECK(cudaMemcpyAsync(net.Xb, hin, (size_t)B * net.D * sizeof(real), cudaMemcpyHostToDevice, gpu::stream));
#endif
#ifndef USE_DOUBLE
                if (infer == INFER_INT8) forward_int8(net, qn, net.Xb, B);
                else
#endif
                    forward(net, net.Xb, B, infer == INFER_FP16);
                be::softmax_xent(net.L.back().Z, nullptr, nullptr, B, net.C, 1, nullptr, nullptr, net.pred);
#ifdef CPU_ONLY
                memcpy(hpred, net.pred, B * sizeof(int));
#else
                CUDA_CHECK(cudaMemcpyAsync(hpred, net.pred, B * sizeof(int), cudaMemcpyDeviceToHost, gpu::stream));
#endif
            };
#ifndef CPU_ONLY
            cudaGraphExec_t exec = nullptr;
            cudaGraph_t graph = nullptr;
            if (use_graph) {
                CUDA_CHECK(cudaStreamBeginCapture(gpu::stream, cudaStreamCaptureModeGlobal));
                once();
                CUDA_CHECK(cudaStreamEndCapture(gpu::stream, &graph));
                CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
            }
            auto run = [&]() { if (use_graph) CUDA_CHECK(cudaGraphLaunch(exec, gpu::stream)); else once(); be::dsync(); };
#else
            auto run = [&]() { once(); };
#endif
            for (int w = 0; w < 20; w++) run();
            std::vector<double> t(iters);
            for (int i = 0; i < iters; i++) {
                double t0 = now_ms();
                run();
                t[i] = now_ms() - t0;
            }
            std::sort(t.begin(), t.end());
            double mean = 0;
            for (double v : t) mean += v;
            mean /= iters;
            printf("RESULT exp=%s %s infer=%s graph=%d batch=%d | p50_ms=%.4f p99_ms=%.4f mean_ms=%.4f min_ms=%.4f "
                   "images_per_s=%.0f\n",
                   o.get("exp", "latency").c_str(), cfg.c_str(), k.c_str(), use_graph ? 1 : 0, B, t[iters / 2],
                   t[(size_t)(iters * 0.99)], mean, t[0], B / (mean / 1e3));
            fflush(stdout);
#ifndef CPU_ONLY
            if (use_graph) { CUDA_CHECK(cudaGraphExecDestroy(exec)); CUDA_CHECK(cudaGraphDestroy(graph)); }
#endif
        }
    }
    return 0;
}

// ====================================================================== mode: memory (size limits)
static int mode_memory(const Options &o_in) {
    Options o = o_in;
    o.kv["dataset"] = "synthetic";
    int B = o.geti("batch", 128), steps = o.geti("steps", 5), D = o.geti("input-dim", 3072), C = o.geti("classes", 10);
    std::vector<int> hidden = parse_ints(o.get("hidden", "1024,1024"));
    std::string precision = o.get("precision", "fp32");
    TrainParams tp;
    tp.half_path = precision == "mixed";
    if (tp.half_path) tp.loss_scale = 1024;
#ifndef CPU_ONLY
    print_device();
    size_t free0, tot;
    CUDA_CHECK(cudaMemGetInfo(&free0, &tot));
#endif
    Rng rng(1);
    Net net;
    net.build(D, hidden, C, B, tp.half_path, rng, g.act);
    std::vector<real> hx((size_t)B * D);
    std::vector<int> hy(B);
    for (real &v : hx) v = (real)rng.normal();
    for (int &v : hy) v = rng.below(C);
    be::h2d(net.Xb, hx.data(), hx.size());
    be::h2d(net.yb, hy.data(), hy.size());
    train_step(net, net.Xb, net.yb, B, tp);   // warm-up
    be::dsync();
    double t0 = now_ms();
    for (int s = 0; s < steps; s++) train_step(net, net.Xb, net.yb, B, tp);
    be::dsync();
    double ms = (now_ms() - t0) / steps;
    // Per layer: forward GEMM and weight-gradient GEMM (2 B in out each); input-gradient GEMM
    // for every layer except the first, whose input gradient is not needed.
    double flops = 0;
    for (size_t l = 0; l < net.L.size(); l++) flops += (l ? 6.0 : 4.0) * B * net.L[l].in * net.L[l].out;
    size_t used_mib = 0;
#ifndef CPU_ONLY
    size_t free1;
    CUDA_CHECK(cudaMemGetInfo(&free1, &tot));
    used_mib = (free0 - std::min(free0, free1)) >> 20;
#endif
    real loss;
    be::d2h(&loss, net.loss, 1);
    printf("RESULT exp=%s %s | params=%zu param_mib=%.1f device_mib=%.1f measured_mib=%zu step_ms=%.3f gflops=%.1f "
           "loss_finite=%d\n",
           o.get("exp", "memory").c_str(), config_string(o, net, B, precision.c_str(), DATA_GPU).c_str(), net.param_count,
           net.param_count * sizeof(real) / 1048576.0, net.bytes / 1048576.0, used_mib, ms, flops / (ms * 1e6),
           std::isfinite((double)loss) ? 1 : 0);
    net.release();
    return 0;
}

// ====================================================================== mode: gradcheck
// Analytic gradients from backward() against central differences of the loss.
static int mode_gradcheck(const Options &o) {
    int D = 7, C = 4, B = 5;
    std::vector<int> hidden = {6, 5};
    g.fast_math = 0;   // accurate exp/log so that finite differences are meaningful
    double eps = sizeof(real) == 8 ? 1e-6 : 1e-2, tol = sizeof(real) == 8 ? 1e-6 : 2e-2;
    double floor_g = sizeof(real) == 8 ? 1e-6 : 1e-3;
    int fails = 0;
    for (int act : {ACT_TANH, ACT_SIGMOID, ACT_RELU}) {
        g.act = act;
        Rng rng(7);
        Net net;
        net.build(D, hidden, C, B, false, rng, act);
        std::vector<real> hx((size_t)B * D);
        std::vector<int> hy(B);
        for (real &v : hx) v = (real)rng.normal();
        for (int &v : hy) v = rng.below(C);
        be::h2d(net.Xb, hx.data(), hx.size());
        be::h2d(net.yb, hy.data(), hy.size());
        // random biases so that ReLU units are not all at the same point
        for (Layer &y : net.L) {
            std::vector<real> b(y.out);
            for (real &v : b) v = (real)(0.1 * rng.normal());
            be::h2d(y.b, b.data(), b.size());
        }
        auto loss_of = [&]() {
            be::dzero(net.loss, 1);
            forward(net, net.Xb, B, false);
            be::softmax_xent(net.L.back().Z, net.yb, nullptr, B, C, 1, net.loss, nullptr, nullptr);
            real l;
            be::d2h(&l, net.loss, 1);
            return (double)l / B;
        };
        forward(net, net.Xb, B, false);
        be::softmax_xent(net.L.back().Z, net.yb, net.L.back().dZ, B, C, (real)1.0 / B, nullptr, nullptr, nullptr);
        backward(net, net.Xb, B, false);
        double worst = 0, worst_abs = 0;
        int checked = 0;
        for (Layer &y : net.L)
            for (int which = 0; which < 2; which++) {
                real *P = which ? y.b : y.W, *G = which ? y.db : y.dW;
                size_t n = which ? y.out : (size_t)y.in * y.out;
                std::vector<real> p(n), gr(n);
                be::d2h(p.data(), P, n);
                be::d2h(gr.data(), G, n);
                for (size_t i = 0; i < n; i++) {
                    real keep = p[i];
                    p[i] = (real)(keep + eps); be::h2d(P, p.data(), n);
                    double lp = loss_of();
                    p[i] = (real)(keep - eps); be::h2d(P, p.data(), n);
                    double lm = loss_of();
                    p[i] = keep; be::h2d(P, p.data(), n);
                    double num = (lp - lm) / (2 * eps), ana = gr[i];
                    // relative error, with a floor so that gradients that are ~0 do not divide by ~0
                    double rel = fabs(num - ana) / std::max(floor_g, std::max(fabs(num), fabs(ana)));
                    worst = std::max(worst, rel);
                    worst_abs = std::max(worst_abs, fabs(num - ana));
                    checked++;
                }
            }
        // Pass on small relative error, or absolute error at round-off level for this precision.
        double abs_tol = sizeof(real) == 8 ? 1e-8 : 1e-4;
        bool ok = worst < tol || worst_abs < abs_tol;
        fails += !ok;
        printf("RESULT exp=gradcheck act=%s precision=%s params=%d | max_rel_err=%.3e max_abs_err=%.3e "
               "rel_tol=%.0e abs_tol=%.0e pass=%d\n", act_name(act), REAL_NAME, checked, worst, worst_abs, tol, abs_tol,
               ok ? 1 : 0);
        net.release();
    }
    (void)o;
    return fails ? 1 : 0;
}

// ====================================================================== mode: selftest (GPU vs CPU)
#ifndef CPU_ONLY
static int st_pass = 0, st_fail = 0;
template <class T> static double max_rel(const std::vector<T> &a, const std::vector<T> &b) {
    double w = 0, scale = 1e-6;
    for (size_t i = 0; i < a.size(); i++) scale = std::max(scale, fabs((double)b[i]));
    for (size_t i = 0; i < a.size(); i++) {
        double d = fabs((double)a[i] - (double)b[i]) / scale;
        if (!(d <= w)) w = d;
    }
    return w;
}
static void st_report(const std::string &name, double err, double tol) {
    bool ok = err <= tol;
    (ok ? st_pass : st_fail)++;
    if (!ok || getenv("SELFTEST_VERBOSE")) printf("selftest %-48s err=%.2e tol=%.0e %s\n", name.c_str(), err, tol, ok ? "ok" : "FAIL");
}
template <class T> static std::vector<T> rnd(size_t n, Rng &r, double s = 1) {
    std::vector<T> v(n);
    for (auto &x : v) x = (T)(s * r.normal());
    return v;
}
template <class T> static T *up(const std::vector<T> &h) { T *d = gpu::dalloc<T>(h.size(), "selftest"); gpu::h2d(d, h.data(), h.size()); return d; }
template <class T> static std::vector<T> down(const T *d, size_t n) { std::vector<T> h(n); gpu::d2h(h.data(), d, n); return h; }

static int mode_selftest(const Options &o) {
    print_device();
    Rng r(3);
    double tol = sizeof(real) == 8 ? 1e-10 : 2e-5;
    // GEMM: every implementation, every transpose case, odd sizes, all epilogues.
    int sizes[][3] = {{1, 1, 1}, {17, 33, 9}, {64, 64, 64}, {130, 70, 129}, {128, 10, 300}};
    for (int kind : {GEMM_NAIVE, GEMM_TILED, GEMM_REG})
        for (int ta = 0; ta < 2; ta++)
            for (int tb = 0; tb < 2; tb++)
                for (auto &s : sizes)
                    for (int epi : {EPI_NONE, EPI_BIAS, EPI_BIAS_ACT}) {
                        int M = s[0], N = s[1], K = s[2];
                        auto A = rnd<real>((size_t)M * K, r), B = rnd<real>((size_t)K * N, r), bias = rnd<real>(N, r);
                        int lda = ta ? M : K, ldb = tb ? K : N;
                        std::vector<real> Cc((size_t)M * N, 0);
                        cpu::gemm(ta, tb, M, N, K, A.data(), lda, B.data(), ldb, Cc.data(), N, epi, bias.data(), Cc.data(), ACT_RELU);
                        real *dA = up(A), *dB = up(B), *db = up(bias), *dC = gpu::dalloc<real>((size_t)M * N, "C");
                        g.gemm = kind; g.fast_math = 0;
                        gpu::gemm(ta, tb, M, N, K, dA, lda, dB, ldb, dC, N, epi, db, dC, ACT_RELU);
                        char nm[96];
                        snprintf(nm, sizeof nm, "gemm %s ta=%d tb=%d %dx%dx%d epi=%d", gemm_name(kind), ta, tb, M, N, K, epi);
                        st_report(nm, max_rel(down(dC, (size_t)M * N), Cc), 1e-4);
                        for (real *p : {dA, dB, db, dC}) gpu::dfree(p);
                    }
    g.gemm = GEMM_REG;
    // Elementwise, softmax, reductions, update.
    for (int act : {ACT_RELU, ACT_SIGMOID, ACT_TANH})
        for (int fast : {0, 1}) {
            g.fast_math = fast;
            int M = 37, N = 53;
            auto Z = rnd<real>((size_t)M * N, r, 2), b = rnd<real>(N, r);
            std::vector<real> Ac((size_t)M * N);
            cpu::bias_act(Z.data(), b.data(), Ac.data(), nullptr, M, N, act);
            real *dZ = up(Z), *dbias = up(b), *dA = gpu::dalloc<real>((size_t)M * N, "A");
            gpu::bias_act(dZ, dbias, dA, nullptr, M, N, act);
            st_report(std::string("bias_act ") + act_name(act) + (fast ? " fast" : ""), max_rel(down(dA, (size_t)M * N), Ac), fast ? 1e-5 : 2e-6);
            auto G = rnd<real>((size_t)M * N, r);
            std::vector<real> dZc((size_t)M * N);
            cpu::act_backward(G.data(), Ac.data(), dZc.data(), nullptr, (size_t)M * N, act);
            real *dG = up(G), *dAc = up(Ac), *dOut = gpu::dalloc<real>((size_t)M * N, "dZ");
            gpu::act_backward(dG, dAc, dOut, nullptr, (size_t)M * N, act);
            st_report(std::string("act_backward ") + act_name(act), max_rel(down(dOut, (size_t)M * N), dZc), tol);
            for (real *p : {dZ, dbias, dA, dG, dAc, dOut}) gpu::dfree(p);
        }
    for (int sm : {SOFTMAX_WARP, SOFTMAX_THREAD})
        for (int fast : {0, 1})
            for (int C : {10, 37}) {
                g.softmax = sm; g.fast_math = fast;
                int M = 203;
                auto Z = rnd<real>((size_t)M * C, r, 3);
                std::vector<int> y(M);
                for (int &v : y) v = r.below(C);
                std::vector<real> dZc((size_t)M * C);
                std::vector<int> pc(M);
                real lc = 0;
                int cc = 0;
                cpu::softmax_xent(Z.data(), y.data(), dZc.data(), M, C, (real)0.5, &lc, &cc, pc.data());
                real *dz = up(Z), *ddz = gpu::dalloc<real>((size_t)M * C, "dZ"), *dl = gpu::dalloc<real>(1, "l");
                int *dy = up(y), *dc = gpu::dalloc<int>(1, "c"), *dp = gpu::dalloc<int>(M, "p");
                gpu::dzero(dl, 1); gpu::dzero(dc, 1);
                gpu::softmax_xent(dz, dy, ddz, M, C, (real)0.5, dl, dc, dp);
                char nm[64];
                snprintf(nm, sizeof nm, "softmax %s fast=%d C=%d", sm == SOFTMAX_WARP ? "warp" : "thread", fast, C);
                st_report(std::string(nm) + " dZ", max_rel(down(ddz, (size_t)M * C), dZc), fast ? 1e-5 : 2e-6);
                st_report(std::string(nm) + " loss", fabs(down(dl, 1)[0] - lc) / fabs(lc), fast ? 1e-5 : 2e-6);
                st_report(std::string(nm) + " correct", fabs((double)down(dc, 1)[0] - cc), 0);
                st_report(std::string(nm) + " argmax", max_rel(down(dp, M), pc), 0);
                gpu::dfree(dz); gpu::dfree(ddz); gpu::dfree(dl); gpu::dfree(dy); gpu::dfree(dc); gpu::dfree(dp);
            }
    g.softmax = SOFTMAX_WARP;
    {
        int M = 129, N = 77;
        auto Zs = rnd<real>((size_t)M * N, r);
        std::vector<real> sc(N);
        cpu::colsum(Zs.data(), sc.data(), M, N);
        real *dz = up(Zs), *ds = gpu::dalloc<real>(N, "s");
        gpu::colsum(dz, ds, M, N);
        st_report("colsum", max_rel(down(ds, N), sc), 1e-5);
        size_t n = 10007;
        auto W = rnd<real>(n, r), dW = rnd<real>(n, r), V = rnd<real>(n, r);
        auto Wc = W, Vc = V;
        cpu::sgd(Wc.data(), dW.data(), Vc.data(), n, (real)0.05, (real)0.9, (real)5e-4, (real)0.5);
        real *dw = up(W), *ddw = up(dW), *dv = up(V);
        for (int blocks : {0, 7}) {
            g.blocks = blocks;
            gpu::h2d(dw, W.data(), n); gpu::h2d(dv, V.data(), n);
            gpu::sgd(dw, ddw, dv, n, (real)0.05, (real)0.9, (real)5e-4, (real)0.5);
            st_report("sgd blocks=" + std::to_string(blocks), max_rel(down(dw, n), Wc) + max_rel(down(dv, n), Vc), tol);
        }
        g.blocks = 0;
        int D = 31, nrows = 50, Mb = 20;
        auto X = rnd<real>((size_t)nrows * D, r);
        std::vector<int> yy(nrows), idx(Mb);
        for (int i = 0; i < nrows; i++) yy[i] = i * 3;
        for (int &v : idx) v = r.below(nrows);
        std::vector<real> Xc((size_t)Mb * D);
        std::vector<int> yc(Mb);
        cpu::gather(X.data(), idx.data(), Xc.data(), Mb, D);
        cpu::gather_labels(yy.data(), idx.data(), yc.data(), Mb);
        real *dx = up(X), *dxb = gpu::dalloc<real>((size_t)Mb * D, "xb");
        int *dyy = up(yy), *di = up(idx), *dyb = gpu::dalloc<int>(Mb, "yb");
        gpu::gather(dx, di, dxb, Mb, D);
        gpu::gather_labels(dyy, di, dyb, Mb);
        st_report("gather", max_rel(down(dxb, (size_t)Mb * D), Xc), 0);
        st_report("gather_labels", max_rel(down(dyb, Mb), yc), 0);
        for (real *p : {dz, ds, dw, ddw, dv, dx, dxb}) gpu::dfree(p);
        gpu::dfree(dyy); gpu::dfree(di); gpu::dfree(dyb);
    }
#ifndef USE_DOUBLE
    // Tensor Core GEMM against the CPU FP16-input / FP32-accumulate reference.
    int hs[][3] = {{16, 16, 16}, {32, 48, 64}, {128, 80, 784}, {80, 128, 32}};
    for (int ta = 0; ta < 2; ta++)
        for (int tb = 0; tb < 2; tb++)
            for (auto &s : hs) {
                int M = s[0], N = s[1], K = s[2];
                std::vector<half_t> A((size_t)M * K), B((size_t)K * N);
                for (auto &v : A) v = f2h((float)r.normal());
                for (auto &v : B) v = f2h((float)r.normal());
                int lda = ta ? M : K, ldb = tb ? K : N;
                std::vector<float> Cc((size_t)M * N);
                cpu::gemm_half(ta, tb, M, N, K, A.data(), lda, B.data(), ldb, Cc.data(), N);
                half_t *dA = up(A), *dB = up(B);
                float *dC = gpu::dalloc<float>((size_t)M * N, "C");
                gpu::gemm_half(ta, tb, M, N, K, dA, lda, dB, ldb, dC, N);
                char nm[80];
                snprintf(nm, sizeof nm, "gemm_half ta=%d tb=%d %dx%dx%d", ta, tb, M, N, K);
                st_report(nm, max_rel(down(dC, (size_t)M * N), Cc), 1e-4);
                gpu::dfree(dA); gpu::dfree(dB); gpu::dfree(dC);
            }
    // INT8: quantize and dp4a GEMM against the CPU integer reference.
    for (auto &s : std::vector<std::array<int, 3>>{{1, 10, 784}, {33, 70, 101}, {128, 1024, 3072}}) {
        int M = s[0], N = s[1], K = s[2], Kp = pad4(K);
        auto X = rnd<float>((size_t)M * K, r);
        std::vector<int8_t> qc((size_t)M * Kp), Bt((size_t)N * Kp);
        cpu::quantize(X.data(), qc.data(), M, K, Kp, 40.0f);
        for (int n = 0; n < N; n++)
            for (int k = 0; k < Kp; k++) Bt[(size_t)n * Kp + k] = k < K ? (int8_t)(r.below(255) - 127) : 0;
        auto sw = rnd<float>(N, r, 0.001), bias = rnd<float>(N, r);
        for (auto &v : sw) v = fabsf(v) + 1e-4f;
        float *dX = up(X), *dsw = up(sw), *dbias = up(bias);
        int8_t *dq = gpu::dalloc<int8_t>((size_t)M * Kp, "q"), *dBt = up(Bt);
        gpu::quantize(dX, dq, M, K, Kp, 40.0f);
        auto qg = down(dq, (size_t)M * Kp);
        double qd = 0;
        for (size_t i = 0; i < qg.size(); i++) qd = std::max(qd, fabs((double)qg[i] - qc[i]));
        st_report("quantize " + std::to_string(M) + "x" + std::to_string(K), qd, 0);
        std::vector<float> fc((size_t)M * N);
        cpu::gemm_int8(M, N, Kp, qc.data(), Bt.data(), sw.data(), 0.025f, bias.data(), 0, 0, fc.data(), nullptr, 0);
        float *dout = gpu::dalloc<float>((size_t)M * N, "out");
        gpu::gemm_int8(M, N, Kp, dq, dBt, dsw, 0.025f, dbias, 0, 0, dout, nullptr, 0);
        st_report("gemm_int8 float-out " + std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K),
                  max_rel(down(dout, (size_t)M * N), fc), 1e-6);
        int Np = pad4(N);
        std::vector<int8_t> oc((size_t)M * Np, 0);
        cpu::gemm_int8(M, N, Kp, qc.data(), Bt.data(), sw.data(), 0.025f, bias.data(), 1, 30.0f, nullptr, oc.data(), Np);
        int8_t *dout8 = gpu::dalloc<int8_t>((size_t)M * Np, "out8");
        gpu::dzero(dout8, (size_t)M * Np);
        gpu::gemm_int8(M, N, Kp, dq, dBt, dsw, 0.025f, dbias, 1, 30.0f, nullptr, dout8, Np);
        auto og = down(dout8, (size_t)M * Np);
        double od = 0;
        for (size_t i = 0; i < og.size(); i++) od = std::max(od, fabs((double)og[i] - oc[i]));
        st_report("gemm_int8 requantize " + std::to_string(M) + "x" + std::to_string(N), od, 0);
        gpu::dfree(dX); gpu::dfree(dsw); gpu::dfree(dbias); gpu::dfree(dq); gpu::dfree(dBt); gpu::dfree(dout); gpu::dfree(dout8);
    }
#endif
    printf("RESULT exp=selftest precision=%s | passed=%d failed=%d\n", REAL_NAME, st_pass, st_fail);
    (void)o;
    return st_fail ? 1 : 0;
}
#endif

// ====================================================================== main
int main(int argc, char **argv) {
    Options o;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a.rfind("--", 0) != 0 || i + 1 >= argc) {
            fprintf(stderr, "usage: %s --mode train|eval|latency|memory|selftest|gradcheck [--key value ...]\n"
                            "see README.md for all options\n", argv[0]);
            return 2;
        }
        o.kv[a.substr(2)] = argv[++i];
    }
    apply_config(o);
#ifndef CPU_ONLY
    CUDA_CHECK(cudaStreamCreateWithFlags(&gpu::stream, cudaStreamNonBlocking));
#endif
    std::string mode = o.get("mode", "train");
    printf("fnn mode=%s precision_build=%s\n", mode.c_str(), REAL_NAME);
#ifndef CPU_ONLY
    if (mode != "memory") print_device();
#endif
    fflush(stdout);
    if (mode == "train") return mode_train(o);
    if (mode == "eval") return mode_eval(o);
    if (mode == "latency") return mode_latency(o);
    if (mode == "memory") return mode_memory(o);
    if (mode == "gradcheck") return mode_gradcheck(o);
#ifndef CPU_ONLY
    if (mode == "selftest") return mode_selftest(o);
#endif
    die("unknown --mode");
}
