#pragma once
#include "common.h"
#include <numeric>

// one image dataset, kept as raw bytes (0-255) to save memory
struct Dataset {
    std::string name;
    int n = 0;                     // number of images
    int D = 0;                     // numbers per image (3072 for CIFAR-10, 784 for MNIST)
    int classes = 10;
    int channels = 1;              // 3 for color, 1 for grey
    int height = 0;
    int width = 0;
    std::vector<uint8_t> x;        // all pixels, one image after another, one color plane at a time
    std::vector<uint8_t> y;        // one label per image

    // pixels in one color plane
    int hw() const { return height * width; }
};

// reads a whole file into memory
static bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;

    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);

    out.resize(size);
    size_t got = fread(out.data(), 1, size, f);
    fclose(f);
    return got == (size_t)size;
}

// MNIST files store their numbers big-endian (most significant byte first)
static uint32_t be32(const uint8_t* p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}

// loads MNIST or Fashion-MNIST (one image file + one label file)
static bool load_idx(const std::string& imgPath, const std::string& lblPath, Dataset& d) {
    std::vector<uint8_t> img, lbl;
    if (!read_file(imgPath, img) || !read_file(lblPath, lbl)) return false;

    // the first 4 bytes tell us the file type
    if (be32(&img[0]) != 2051 || be32(&lbl[0]) != 2049) return false;

    d.n = be32(&img[4]);
    d.height = be32(&img[8]);
    d.width = be32(&img[12]);
    d.channels = 1;
    d.D = d.height * d.width;

    // pixels start after a 16-byte header, labels after an 8-byte header
    d.x.assign(img.begin() + 16, img.begin() + 16 + (size_t)d.n * d.D);
    d.y.assign(lbl.begin() + 8, lbl.begin() + 8 + d.n);
    return true;
}

// loads CIFAR-10 binary files: each image is 1 label byte followed by 3072 pixel bytes
static bool load_cifar_files(const std::vector<std::string>& files, Dataset& d) {
    d.channels = 3;
    d.height = 32;
    d.width = 32;
    d.D = 3072;
    d.n = 0;
    d.x.clear();
    d.y.clear();

    for (const auto& file : files) {
        std::vector<uint8_t> buf;
        if (!read_file(file, buf)) return false;

        int count = (int)(buf.size() / 3073);
        for (int i = 0; i < count; ++i) {
            const uint8_t* rec = &buf[(size_t)i * 3073];
            d.y.push_back(rec[0]);
            d.x.insert(d.x.end(), rec + 1, rec + 3073);   // already stored as red, green, blue planes
        }
        d.n += count;
    }
    return d.n > 0;
}

// loads the training and test sets for "cifar10", "fashion" or "mnist"
// from the folder that scripts/get_data.sh downloads them to
static bool load_dataset(const std::string& name, const std::string& dir, Dataset& train, Dataset& test) {
    bool ok = false;

    if (name == "cifar10") {
        std::string folder = dir + "/cifar-10-batches-bin/";
        std::vector<std::string> trainFiles;
        for (int i = 1; i <= 5; ++i) {
            trainFiles.push_back(folder + "data_batch_" + std::to_string(i) + ".bin");
        }
        ok = load_cifar_files(trainFiles, train) && load_cifar_files({folder + "test_batch.bin"}, test);
    } else if (name == "fashion" || name == "mnist") {
        std::string folder = dir + "/" + name + "/";
        ok = load_idx(folder + "train-images-idx3-ubyte", folder + "train-labels-idx1-ubyte", train) &&
             load_idx(folder + "t10k-images-idx3-ubyte", folder + "t10k-labels-idx1-ubyte", test);
    }

    if (!ok) {
        fprintf(stderr, "could not load dataset '%s' from '%s' (run scripts/get_data.sh first)\n",
                name.c_str(), dir.c_str());
        return false;
    }

    train.name = name;
    test.name = name;
    train.classes = 10;
    test.classes = 10;
    return true;
}

// makes a new dataset with only the images listed in idx
static Dataset subset(const Dataset& d, const std::vector<int>& idx) {
    Dataset s = d;
    s.n = (int)idx.size();
    s.x.resize((size_t)s.n * d.D);
    s.y.resize(s.n);
    for (int i = 0; i < s.n; ++i) {
        memcpy(&s.x[(size_t)i * d.D], &d.x[(size_t)idx[i] * d.D], d.D);
        s.y[i] = d.y[idx[i]];
    }
    return s;
}

// shuffles a list of numbers into a random order
static void shuffle_ints(std::vector<int>& v, Lcg& r) {
    for (int i = (int)v.size() - 1; i > 0; --i) {
        int j = (int)(r.next01() * (i + 1));
        std::swap(v[i], v[j]);
    }
}

// splits the training images into a training set and a validation set of nVal images
// the split is random, but the same seed always gives the same split
static void split_train_val(const Dataset& all, int nVal, uint64_t seed, Dataset& tr, Dataset& va) {
    std::vector<int> idx(all.n);
    std::iota(idx.begin(), idx.end(), 0);      // 0, 1, 2, ...
    Lcg r(seed);
    shuffle_ints(idx, r);

    std::vector<int> trainIdx(idx.begin(), idx.end() - nVal);
    std::vector<int> valIdx(idx.end() - nVal, idx.end());
    tr = subset(all, trainIdx);
    va = subset(all, valIdx);
}

// mean and 1/std of the pixels for each color channel, on the CPU and on the GPU
struct Norm {
    std::vector<float> mean, invStd;
    float* dMean = nullptr;
    float* dInv = nullptr;
};

// works out the mean and std of each color channel (pixels scaled to 0-1)
static Norm channel_stats(const Dataset& d) {
    Norm s;
    s.mean.assign(d.channels, 0.f);
    s.invStd.assign(d.channels, 1.f);
    int hw = d.hw();

    for (int c = 0; c < d.channels; ++c) {
        double sum = 0;
        double sumSq = 0;
        for (int i = 0; i < d.n; ++i) {
            const uint8_t* plane = &d.x[(size_t)i * d.D + (size_t)c * hw];
            for (int k = 0; k < hw; ++k) {
                double v = plane[k] / 255.0;
                sum += v;
                sumSq += v * v;
            }
        }
        double count = (double)d.n * hw;
        double mean = sum / count;
        double variance = sumSq / count - mean * mean;
        s.mean[c] = (float)mean;
        s.invStd[c] = (float)(1.0 / std::sqrt(variance + 1e-8));
    }
    return s;
}

// copies the mean and 1/std to the GPU
static void upload_norm(Norm& s) {
    int c = (int)s.mean.size();
    CUDA_CHECK(cudaMalloc(&s.dMean, c * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&s.dInv, c * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(s.dMean, s.mean.data(), c * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(s.dInv, s.invStd.data(), c * sizeof(float), cudaMemcpyHostToDevice));
}

// random images with the same shape as a real dataset, only used for timing
static Dataset make_synthetic(int n, int channels, int height, int width, uint64_t seed) {
    Dataset d;
    d.name = "synthetic";
    d.n = n;
    d.channels = channels;
    d.height = height;
    d.width = width;
    d.D = channels * height * width;
    d.x.resize((size_t)n * d.D);
    d.y.resize(n);
    for (size_t i = 0; i < d.x.size(); ++i) d.x[i] = (uint8_t)(mix64(seed + i) & 255);
    for (int i = 0; i < n; ++i) d.y[i] = (uint8_t)(mix64(seed * 7 + i) % 10);
    return d;
}

// a dataset copied to the GPU, still as bytes
struct GpuSet {
    uint8_t* X = nullptr;          // pixels
    uint8_t* Y = nullptr;          // labels
    int* perm = nullptr;           // order of the images for this epoch (on the GPU)
    int* hPerm = nullptr;          // the same order on the CPU (pinned memory)
    int n = 0;
    int D = 0;
    int hw = 0;
    int width = 0;
};

// copies a dataset to the GPU
static void upload_set(const Dataset& d, GpuSet& g) {
    g.n = d.n;
    g.D = d.D;
    g.hw = d.hw();
    g.width = d.width;

    CUDA_CHECK(cudaMalloc(&g.X, d.x.size()));
    CUDA_CHECK(cudaMalloc(&g.Y, d.y.size()));
    CUDA_CHECK(cudaMalloc(&g.perm, d.n * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&g.hPerm, d.n * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(g.X, d.x.data(), d.x.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.Y, d.y.data(), d.y.size(), cudaMemcpyHostToDevice));

    // start with the images in their normal order
    for (int i = 0; i < d.n; ++i) g.hPerm[i] = i;
    CUDA_CHECK(cudaMemcpy(g.perm, g.hPerm, d.n * sizeof(int), cudaMemcpyHostToDevice));
}

// frees everything upload_set allocated
static void free_set(GpuSet& g) {
    if (g.X) CUDA_CHECK(cudaFree(g.X));
    if (g.Y) CUDA_CHECK(cudaFree(g.Y));
    if (g.perm) CUDA_CHECK(cudaFree(g.perm));
    if (g.hPerm) CUDA_CHECK(cudaFreeHost(g.hPerm));
    g = GpuSet();
}

// builds one batch on the CPU: takes B images in the order given by perm, normalizes them,
// and flips some left to right. It flips exactly the same images as the GPU kernel gather_batch.
template <typename T>
static void cpu_gather(const Dataset& d, const int* perm, int step, int B, const Norm& nm, int flip,
                       uint64_t seed, T* X, int* labels) {
    const int D = d.D;
    const int hw = d.hw();
    const int width = d.width;

#pragma omp parallel for schedule(static)
    for (int r = 0; r < B; ++r) {
        int src = perm[step * B + r];          // which image goes in row r

        // same coin flip as the GPU: one random bit from the seed, the step and the image number
        bool doFlip = flip && (mix64(seed ^ ((uint64_t)step << 32) ^ (uint64_t)src) & 1);

        const uint8_t* in = &d.x[(size_t)src * D];
        T* out = X + (size_t)r * D;
        for (int ch = 0; ch < d.channels; ++ch) {
            float mean = nm.mean[ch];
            float invStd = nm.invStd[ch];
            for (int p = 0; p < hw; ++p) {
                // when flipping, read from the mirrored column in the same row
                int q = p;
                if (doFlip) {
                    int row = p / width;
                    int col = p % width;
                    q = row * width + (width - 1 - col);
                }
                out[ch * hw + p] = (T)((in[ch * hw + q] * (1.0f / 255.0f) - mean) * invStd);
            }
        }
        labels[r] = d.y[src];
    }
}