#include "fnn.h"
#include <cmath>

// how to train (everything except the network shape)
struct RunOpts {
    int epochs = 20;
    int batch = 128;
    int flip = 0;                  // 1 = randomly flip images left to right
    float lr = 0.01f;
    std::string pipeline = "gpu";  // "gpu" = data stays on the GPU
                                   // "host" = CPU builds the batches while the GPU trains
                                   // "host-sync" = CPU builds the batches, no overlap
    bool graph = true;             // replay the training step as a CUDA graph
    std::string val = "gpu";       // "gpu", "cpu-async" (CPU checks the last epoch while the GPU trains) or "none"
    uint64_t seed = 1;
    bool quiet = false;            // don't print the setup line and the per-class accuracy
};

// what one training run gives back
struct TrainResult {
    double timeMs = 0;
    double testAcc = 0;
    double valAcc = 0;
    double trainLoss = 0;
    std::vector<float> params;     // the trained weights
};

// name of class c, for printing the per-class accuracy
static const char* class_names(const std::string& data, int c) {
    static const char* cifar[] = {"airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"};
    static const char* fashion[] = {"tshirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "boot"};
    static const char* digits[] = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"};
    if (data == "cifar10") return cifar[c];
    if (data == "fashion") return fashion[c];
    return digits[c];
}

// accuracy of a given set of weights on a dataset
template <typename T>
static double eval_params(const FnnConfig& cfg, const std::vector<float>& params, const Dataset& d, const Norm& nm) {
    Fnn<T> net(cfg, 1000, 1);
    net.set_params(params);
    GpuSet g;
    upload_set(d, g);
    double loss, acc;
    net.evaluate(g, nm, loss, acc);
    free_set(g);
    return acc;
}

// trains one network and prints one EPOCH line per epoch and a FINAL line at the end
// va = validation set (can be null), start = starting weights (null = random start)
template <typename T>
static TrainResult train_run(const RunOpts& o, const FnnConfig& cfg, const Dataset& tr, const Dataset* va,
                             const Dataset& te, const Norm& nm, const std::vector<float>* start, const char* tag) {
    TrainResult res;
    const char* P = prec_name(T());
    const int B = o.batch;
    const int steps = tr.n / B;                // the last partial batch is skipped

    Fnn<T> net(cfg, std::max(B, 1000), o.seed);
    if (start) net.set_params(*start);

    // put the training, validation and test images on the GPU
    GpuSet gtr, gva, gte;
    upload_set(tr, gtr);
    if (va) upload_set(*va, gva);
    upload_set(te, gte);

    // CPU-side batch buffers, only for the "host" pipelines
    HostPipe<T>* hp = nullptr;
    if (o.pipeline != "gpu") hp = new HostPipe<T>(B, tr.D);

    // record one training step as a graph, then replay it every batch
    bool useGraph = o.graph && o.pipeline == "gpu";
    if (useGraph) net.capture(gtr, nm, o.flip, o.seed, B);

    // for --val cpu-async: a CPU copy of the network that checks the last epoch on another thread
    CpuFnn<float>* cpuNet = nullptr;
    std::thread valThread;
    double asyncAcc = -1;
    int asyncEpoch = -1;
    if (o.val == "cpu-async" && va) cpuNet = new CpuFnn<float>(cfg.sizes, cfg.act, 500);

    // numbers of every epoch, kept so the async result can be printed next to its own epoch
    struct EpochStats {
        double ms, loss, acc;
        float lr;
    };
    std::vector<EpochStats> history;

    if (!o.quiet) {
        printf("# [%s] %s %s, %d train images, %d steps/epoch, batch %d, pipeline %s, graph %d\n", tag,
               sizes_str(cfg.sizes).c_str(), P, tr.n, steps, B, o.pipeline.c_str(), (int)useGraph);
    }

    std::vector<int> perm(tr.n);
    for (int i = 0; i < tr.n; ++i) perm[i] = i;
    Lcg shuf(o.seed * 977 + 3);
    CpuTimer total;
    total.start();
    double trainMs = 0;

    auto print_epoch = [&](int e, double ms, double loss, double acc, double vloss, double vacc, float lr) {
        printf("EPOCH,%s,%s,%d,%.3f,%.1f,%.5f,%.5f,%.5f,%.5f,%.6f\n", tag, P, e, ms, B * steps / (ms * 1e-3), loss,
               acc, vloss, vacc, lr);
        fflush(stdout);
    };

    for (int e = 0; e < o.epochs; ++e) {
        // learning rate follows a cosine curve from lr down to 0
        float lr = (float)(o.lr * 0.5 * (1.0 + std::cos(3.141592653589793 * e / o.epochs)));
        net.set_lr(lr);

        // new random order of the images every epoch
        shuffle_ints(perm, shuf);
        if (o.pipeline == "gpu") {
            memcpy(gtr.hPerm, perm.data(), tr.n * sizeof(int));
            CUDA_CHECK(cudaMemcpyAsync(gtr.perm, gtr.hPerm, tr.n * sizeof(int), cudaMemcpyHostToDevice, net.st));
        }
        net.reset_counters();

        // train one epoch
        CpuTimer t;
        t.start();
        if (o.pipeline == "gpu") {
            for (int s = 0; s < steps; ++s) {
                if (useGraph) net.step_graph();
                else net.train_step(gtr, nm, o.flip, o.seed, B);
            }
        } else {
            bool overlap = (o.pipeline == "host");
            run_epoch_host(net, tr, perm.data(), nm, o.flip, o.seed, B, *hp, overlap);
        }
        double loss = 0;
        int correct = 0;
        net.read_counters(loss, correct);      // the only time the CPU waits for the GPU in an epoch
        double ms = t.stop();
        trainMs += ms;

        int seen = B * steps;
        loss /= (double)seen;
        double acc = (double)correct / (double)seen;
        res.trainLoss = loss;
        history.push_back({ms, loss, acc, lr});

        // check the validation set
        double vloss = 0;
        double vacc = 0;
        if (va && o.val == "gpu") {
            net.evaluate(gva, nm, vloss, vacc);
            res.valAcc = vacc;
            print_epoch(e, ms, loss, acc, vloss, vacc, lr);
        } else if (cpuNet) {
            // the CPU check of the previous epoch should be done by now, print it
            if (valThread.joinable()) {
                valThread.join();
                const EpochStats& h = history[asyncEpoch];
                print_epoch(asyncEpoch, h.ms, h.loss, h.acc, 0, asyncAcc, h.lr);
            }
            // copy this epoch's weights and let the CPU check them while the GPU goes on training
            std::vector<float> snapshot = net.get_params();
            asyncEpoch = e;
            valThread = std::thread([&, snapshot]() {
                cpuNet->set_params(snapshot);
                asyncAcc = cpuNet->evaluate(*va, nm, 500);
            });
        } else {
            print_epoch(e, ms, loss, acc, 0, 0, lr);
        }
    }

    // wait for the CPU check of the last epoch
    if (valThread.joinable()) {
        valThread.join();
        res.valAcc = asyncAcc;
        const EpochStats& h = history[asyncEpoch];
        print_epoch(asyncEpoch, h.ms, h.loss, h.acc, 0, asyncAcc, h.lr);
    }
    res.timeMs = total.stop();

    // final test accuracy
    double testLoss = 0;
    net.evaluate(gte, nm, testLoss, res.testAcc);
    res.params = net.get_params();
    printf("FINAL,%s,%s,%s,%d,%d,%.1f,%.1f,%.5f,%.5f,%.5f\n", tag, P, sizes_str(cfg.sizes).c_str(), o.epochs, B,
           res.timeMs, trainMs, res.trainLoss, res.valAcc, res.testAcc);

    // accuracy for each class
    if (!o.quiet) {
        std::vector<int> pred = net.predict(gte, nm);
        std::vector<int> right(10, 0), count(10, 0);
        for (int i = 0; i < te.n; ++i) {
            count[te.y[i]]++;
            if (pred[i] == te.y[i]) right[te.y[i]]++;
        }
        for (int c = 0; c < 10; ++c) {
            double classAcc = (double)right[c] / std::max(1, count[c]);
            printf("CLASSACC,%s,%s,%d,%s,%.4f\n", tag, P, c, class_names(te.name, c), classAcc);
        }
    }
    fflush(stdout);

    if (hp) delete hp;
    if (cpuNet) delete cpuNet;
    free_set(gtr);
    if (va) free_set(gva);
    free_set(gte);
    return res;
}

// What happens when new training data arrives after the network is already trained.
// scenario "classes": classes 8 and 9 only show up later. scenario "data": half the images show up later.
// Compares fine-tuning on the new data only, fine-tuning with old data mixed in (replay), and starting over.
template <typename T>
static void incremental(const RunOpts& o, const FnnConfig& cfg, const Dataset& tr, const Dataset& te,
                        const std::string& scenario, int fineEpochs) {
    // split the training images into "first training" and "arrives later"
    std::vector<int> baseIdx, newIdx;
    if (scenario == "classes") {
        for (int i = 0; i < tr.n; ++i) {
            if (tr.y[i] < 8) baseIdx.push_back(i);
            else newIdx.push_back(i);
        }
    } else {
        std::vector<int> idx(tr.n);
        std::iota(idx.begin(), idx.end(), 0);
        Lcg r(o.seed + 11);
        shuffle_ints(idx, r);
        baseIdx.assign(idx.begin(), idx.begin() + tr.n / 2);
        newIdx.assign(idx.begin() + tr.n / 2, idx.end());
    }
    Dataset base = subset(tr, baseIdx);
    Dataset fresh = subset(tr, newIdx);

    // the normalization is fixed by the first training, like in a deployed system
    Norm nm = channel_stats(base);
    upload_norm(nm);

    // test images of the old classes and of the new classes
    std::vector<int> oldIdx, newTestIdx;
    for (int i = 0; i < te.n; ++i) {
        bool isNew = (scenario == "classes" && te.y[i] >= 8);
        if (isNew) newTestIdx.push_back(i);
        else oldIdx.push_back(i);
    }
    Dataset teOld = subset(te, oldIdx);
    Dataset teNew = subset(te, newTestIdx);

    // prints one INCR line: accuracy on all, old and new test images
    auto print_result = [&](const char* strategy, int nTrain, double ms, const std::vector<float>& p) {
        double accAll = eval_params<T>(cfg, p, te, nm);
        double accOld = eval_params<T>(cfg, p, teOld, nm);
        double accNew = 0;
        if (teNew.n > 0) accNew = eval_params<T>(cfg, p, teNew, nm);
        printf("INCR,%s,%s,%s,%d,%.1f,%.5f,%.5f,%.5f\n", scenario.c_str(), strategy, prec_name(T()), nTrain, ms,
               accAll, accOld, accNew);
        fflush(stdout);
    };

    RunOpts first = o;
    first.quiet = true;
    first.val = "none";
    std::string tag = "incr_" + scenario;

    // 1) the first training, on the base data only
    TrainResult r0 = train_run<T>(first, cfg, base, nullptr, te, nm, nullptr, (tag + "_base").c_str());
    print_result("base_only", base.n, r0.timeMs, r0.params);

    // 2) fine-tune on the new data only: fewer epochs, smaller learning rate
    RunOpts fine = first;
    fine.epochs = fineEpochs;
    fine.lr = o.lr * 0.3f;
    TrainResult r1 = train_run<T>(fine, cfg, fresh, nullptr, te, nm, &r0.params, (tag + "_finetune_new").c_str());
    print_result("finetune_new_only", fresh.n, r1.timeMs, r1.params);

    // 3) fine-tune on the new data plus the same number of random old images (replay)
    std::vector<int> pick(base.n);
    std::iota(pick.begin(), pick.end(), 0);
    Lcg r(o.seed + 5);
    shuffle_ints(pick, r);
    pick.resize(std::min(base.n, fresh.n));
    Dataset replay = subset(base, pick);
    replay.x.insert(replay.x.end(), fresh.x.begin(), fresh.x.end());
    replay.y.insert(replay.y.end(), fresh.y.begin(), fresh.y.end());
    replay.n += fresh.n;
    TrainResult r2 = train_run<T>(fine, cfg, replay, nullptr, te, nm, &r0.params, (tag + "_finetune_replay").c_str());
    print_result("finetune_new_plus_replay", replay.n, r2.timeMs, r2.params);

    // 4) start over and train on everything
    TrainResult r3 = train_run<T>(first, cfg, tr, nullptr, te, nm, nullptr, (tag + "_scratch").c_str());
    print_result("retrain_from_scratch", tr.n, r3.timeMs, r3.params);
}

// sets up the data and runs either normal training or the incremental study
template <typename T>
static int run(int argc, char** argv, const RunOpts& o, FnnConfig cfg, Dataset& trAll, Dataset& te) {
    // hold out a validation set
    int nVal = get_int(argc, argv, "--val-size", 5000);
    Dataset tr, va;
    split_train_val(trAll, nVal, 42, tr, va);

    // optionally train on fewer images (for the quick test)
    int maxTrain = get_int(argc, argv, "--max-train", 0);
    if (maxTrain > 0 && maxTrain < tr.n) {
        std::vector<int> idx(maxTrain);
        std::iota(idx.begin(), idx.end(), 0);
        tr = subset(tr, idx);
    }

    if (has_flag(argc, argv, "--incremental")) {
        std::string scenario = get_str(argc, argv, "--incremental", "data");
        int fineEpochs = get_int(argc, argv, "--fine-epochs", std::max(1, o.epochs / 3));
        incremental<T>(o, cfg, tr, te, scenario, fineEpochs);
        return 0;
    }

    Norm nm = channel_stats(tr);
    upload_norm(nm);
    std::string tag = get_str(argc, argv, "--tag", "main");
    TrainResult r = train_run<T>(o, cfg, tr, &va, te, nm, nullptr, tag.c_str());

    // save the trained network so fnn_infer can use it
    const char* savePath = get_str(argc, argv, "--save", nullptr);
    if (savePath) {
        Model m;
        m.dataset = tr.name;
        m.sizes = cfg.sizes;
        m.act = cfg.act;
        m.channels = tr.channels;
        m.height = tr.height;
        m.width = tr.width;
        m.mean = nm.mean;
        m.invStd = nm.invStd;
        m.params = r.params;
        if (save_model(savePath, m)) printf("# saved model to %s\n", savePath);
        else printf("# could not save the model to %s\n", savePath);
    }
    return 0;
}

int main(int argc, char** argv) {
    if (has_flag(argc, argv, "--help")) {
        printf("usage: %s --data cifar10|fashion|mnist [--data-dir data] [--hidden 1024,512] [--epochs 20]\n"
               "  [--batch 128] [--lr 0.01] [--act relu|sigmoid|tanh] [--fast] [--prec fp32|fp64]\n"
               "  [--gemm auto|naive|tiled16|tiled32|regblock64|regblock128] [--no-fuse] [--explicit-transpose]\n"
               "  [--pipeline gpu|host|host-sync] [--no-graph] [--val gpu|cpu-async|none] [--flip]\n"
               "  [--save model.bin] [--tag name] [--incremental data|classes] [--fine-epochs N] [--max-train N]\n", argv[0]);
        return 0;
    }
    print_header("FNN TRAINING (backpropagation + SGD with momentum)");
    print_device_info();

    // load the dataset
    std::string data = get_str(argc, argv, "--data", "cifar10");
    Dataset trAll, te;
    if (!load_dataset(data, get_str(argc, argv, "--data-dir", "data"), trAll, te)) return 1;
    printf("# dataset %s: %d train + %d test images, %d x %d x %d\n", data.c_str(), trAll.n, te.n, trAll.channels,
           trAll.height, trAll.width);

    // training options
    RunOpts o;
    o.epochs = get_int(argc, argv, "--epochs", 20);
    o.batch = get_int(argc, argv, "--batch", 128);
    o.lr = (float)get_double(argc, argv, "--lr", 0.01);
    o.flip = (int)has_flag(argc, argv, "--flip");
    o.pipeline = get_str(argc, argv, "--pipeline", "gpu");
    o.graph = !has_flag(argc, argv, "--no-graph");
    o.val = get_str(argc, argv, "--val", "gpu");
    o.seed = get_int(argc, argv, "--seed", 1);

    // network: input size, the hidden layers from --hidden, then 10 classes
    FnnConfig cfg;
    cfg.sizes.push_back(trAll.D);
    std::vector<int> hidden = parse_int_list(get_str(argc, argv, "--hidden", "1024,512"));
    for (int h : hidden) cfg.sizes.push_back(h);
    cfg.sizes.push_back(10);
    cfg.act = act_from_name(get_str(argc, argv, "--act", "relu"));
    cfg.fast = has_flag(argc, argv, "--fast");
    cfg.fused = !has_flag(argc, argv, "--no-fuse");
    cfg.explicitT = has_flag(argc, argv, "--explicit-transpose");
    cfg.momentum = (float)get_double(argc, argv, "--momentum", 0.9);
    cfg.wd = (float)get_double(argc, argv, "--wd", 5e-4);

    std::string gemmChoice = get_str(argc, argv, "--gemm", "auto");
    for (int i = 0; i <= GEMM_AUTO; ++i) {
        if (gemmChoice == gemm_name(i)) cfg.gemm = i;
    }

    printf("# network %s, activation %s, fast math %d, gemm %s, fused %d, lr %.4f, momentum %.2f, wd %.1e, flip %d\n",
           sizes_str(cfg.sizes).c_str(), act_name(cfg.act), (int)cfg.fast, gemm_name(cfg.gemm), (int)cfg.fused,
           o.lr, cfg.momentum, cfg.wd, o.flip);
    printf("EPOCH header: tag,prec,epoch,ms,img_per_s,train_loss,train_acc,val_loss,val_acc,lr\n");

    if (std::string(get_str(argc, argv, "--prec", "fp32")) == "fp64") return run<double>(argc, argv, o, cfg, trAll, te);
    return run<float>(argc, argv, o, cfg, trAll, te);
}
