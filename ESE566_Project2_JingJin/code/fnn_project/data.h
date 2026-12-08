// data.h - image benchmark loaders (CIFAR-10 binary, MNIST / Fashion-MNIST idx).
//
// Images are flattened to rows of D floats and normalised per channel with the
// mean and standard deviation of the training images (validation and test
// images use the same statistics). Labels are ints in [0, C).
#pragma once
#include "common.h"

struct Dataset {
    int n = 0, d = 0, c = 0;      // images, features per image, classes
    real *x = nullptr;            // n x d, row-major (host memory from the caller's allocator)
    int *y = nullptr;             // n labels
};

struct Benchmark {
    std::string name;
    Dataset train;                // official training set (training + validation pool)
    Dataset test;                 // official test set
    int channels = 1, height = 0, width = 0;
    std::vector<std::string> class_names;
};

typedef void *(*HostAlloc)(size_t bytes);
static void *plain_alloc(size_t bytes) { return malloc(bytes); }

static std::vector<unsigned char> read_file(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open %s (run get_data.sh first)\n", path.c_str());
        exit(EXIT_FAILURE);
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<unsigned char> buf((size_t)n);
    if (n > 0 && fread(buf.data(), 1, (size_t)n, f) != (size_t)n) die("short read");
    fclose(f);
    return buf;
}

static uint32_t be32(const unsigned char *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}

static void alloc_set(Dataset &s, int n, int d, int c, HostAlloc alloc) {
    s.n = n; s.d = d; s.c = c;
    s.x = (real *)alloc((size_t)n * d * sizeof(real));
    s.y = (int *)alloc((size_t)n * sizeof(int));
    if (!s.x || !s.y) alloc_failed((size_t)n * d * sizeof(real), "host dataset");
}

// MNIST and Fashion-MNIST share the idx format.
static void load_idx_pair(const std::string &img_path, const std::string &lab_path, Dataset &s,
                          HostAlloc alloc) {
    std::vector<unsigned char> im = read_file(img_path), lb = read_file(lab_path);
    if (im.size() < 16 || be32(&im[0]) != 0x00000803) die("bad idx image file");
    if (lb.size() < 8 || be32(&lb[0]) != 0x00000801) die("bad idx label file");
    int n = (int)be32(&im[4]), rows = (int)be32(&im[8]), cols = (int)be32(&im[12]);
    if ((int)be32(&lb[4]) != n) die("idx image/label count mismatch");
    if (im.size() < 16 + (size_t)n * rows * cols || lb.size() < 8 + (size_t)n) die("truncated idx file");
    alloc_set(s, n, rows * cols, 10, alloc);
    for (size_t i = 0; i < (size_t)n * rows * cols; i++) s.x[i] = im[16 + i] / (real)255;
    for (int i = 0; i < n; i++) s.y[i] = lb[8 + i];
}

static Benchmark load_mnist_like(const std::string &dir, const std::string &name, HostAlloc alloc) {
    Benchmark b;
    b.name = name;
    load_idx_pair(dir + "/train-images-idx3-ubyte", dir + "/train-labels-idx1-ubyte", b.train, alloc);
    load_idx_pair(dir + "/t10k-images-idx3-ubyte", dir + "/t10k-labels-idx1-ubyte", b.test, alloc);
    b.channels = 1; b.height = 28; b.width = 28;
    if (name == "fashion")
        b.class_names = {"tshirt", "trouser", "pullover", "dress", "coat",
                         "sandal", "shirt", "sneaker", "bag", "boot"};
    else
        b.class_names = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"};
    return b;
}

// CIFAR-10 binary version: each record is 1 label byte + 3072 pixel bytes
// (1024 red, 1024 green, 1024 blue, row-major 32x32).
static void load_cifar_files(const std::vector<std::string> &files, Dataset &s, HostAlloc alloc) {
    const int rec = 1 + 3072;
    std::vector<std::vector<unsigned char>> bufs;
    size_t total = 0;
    for (const std::string &f : files) {
        bufs.push_back(read_file(f));
        if (bufs.back().size() % rec) die("CIFAR-10 file size is not a multiple of 3073 bytes");
        total += bufs.back().size() / rec;
    }
    alloc_set(s, (int)total, 3072, 10, alloc);
    size_t i = 0;
    for (const auto &buf : bufs) {
        for (size_t r = 0; r < buf.size() / rec; r++, i++) {
            const unsigned char *p = &buf[r * rec];
            if (p[0] > 9) die("CIFAR-10 label out of range");
            s.y[i] = p[0];
            for (int j = 0; j < 3072; j++) s.x[i * 3072 + j] = p[1 + j] / (real)255;
        }
    }
}

static Benchmark load_cifar10(std::string dir, HostAlloc alloc) {
    FILE *probe = fopen((dir + "/data_batch_1.bin").c_str(), "rb");
    if (!probe) dir += "/cifar-10-batches-bin";
    else fclose(probe);
    Benchmark b;
    b.name = "cifar10";
    std::vector<std::string> tr;
    for (int k = 1; k <= 5; k++) tr.push_back(dir + "/data_batch_" + std::to_string(k) + ".bin");
    load_cifar_files(tr, b.train, alloc);
    load_cifar_files({dir + "/test_batch.bin"}, b.test, alloc);
    b.channels = 3; b.height = 32; b.width = 32;
    b.class_names = {"airplane", "automobile", "bird", "cat", "deer",
                     "dog", "frog", "horse", "ship", "truck"};
    return b;
}

// Per-channel standardisation using statistics of the first `n_fit` training images.
static void normalize(Benchmark &b, int n_fit) {
    int C = b.channels, P = b.train.d / C;
    for (int ch = 0; ch < C; ch++) {
        double sum = 0, sq = 0;
        for (int i = 0; i < n_fit; i++)
            for (int p = 0; p < P; p++) {
                double v = b.train.x[(size_t)i * b.train.d + ch * P + p];
                sum += v; sq += v * v;
            }
        double cnt = (double)n_fit * P, mean = sum / cnt;
        double sd = sqrt(std::max(sq / cnt - mean * mean, 1e-12));
        for (Dataset *s : {&b.train, &b.test})
            for (int i = 0; i < s->n; i++)
                for (int p = 0; p < P; p++) {
                    real &v = s->x[(size_t)i * s->d + ch * P + p];
                    v = (real)((v - mean) / sd);
                }
        printf("normalize channel=%d mean=%.4f std=%.4f\n", ch, mean, sd);
    }
}

// Random data with the same shapes, for size and timing sweeps that do not need
// a real dataset (accuracy is meaningless there).
static Benchmark synthetic(int n_train, int n_test, int d, int c, HostAlloc alloc) {
    Benchmark b;
    b.name = "synthetic";
    alloc_set(b.train, n_train, d, c, alloc);
    alloc_set(b.test, n_test, d, c, alloc);
    Rng r(12345);
    for (Dataset *s : {&b.train, &b.test}) {
        for (size_t i = 0; i < (size_t)s->n * d; i++) s->x[i] = (real)r.normal();
        for (int i = 0; i < s->n; i++) s->y[i] = r.below(c);
    }
    b.channels = 1; b.height = 1; b.width = d;
    for (int k = 0; k < c; k++) b.class_names.push_back(std::to_string(k));
    return b;
}
