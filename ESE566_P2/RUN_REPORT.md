# ESE566 Project 2: Full Experiment Run Report (11 Dec 2026)

This report covers a complete re-run of every Project 2 experiment on the Jetson Orin: building and checking the network, the kernel benchmarks, training on three datasets, real-time classification, incremental retraining, and the CIFAR-10 settings study. For each experiment it explains how the measurements were made, what the numbers mean, and how they compare with the original report (`ESE566_Project2.pdf`).

All raw output is in [`results/20261211_165704/`](results/20261211_165704/):

| File | Contents |
|---|---|
| one `.log` per command | Full output of each command |
| `result.csv` | Benchmark and inference measurements (`RESULT` lines) |
| `epoch.csv` | Per-epoch training curves |
| `final.csv` | Final accuracy and time of each training run |
| `classacc.csv` | Per-class test accuracy |
| `incr.csv` | Incremental retraining results |
| `kinfo.csv` | Registers, shared memory and occupancy of each kernel |
| `commands.csv` | Every command run, its exit code and duration |

## Contents

1. [Summary](#1-summary)
2. [Platform and how the run was done](#2-platform-and-how-the-run-was-done)
3. [Metrics](#3-metrics)
4. [Correctness](#4-correctness-fnn_verify)
5. [Training and test accuracy](#5-training-and-test-accuracy)
6. [Real-time classification](#6-real-time-classification-fnn_infer)
7. [Incremental retraining](#7-incremental-retraining)
8. [Kernel and training-step benchmarks](#8-kernel-and-training-step-benchmarks-fnn_bench)
9. [Training time vs. accuracy: the settings study](#9-training-time-vs-accuracy-the-settings-study)
10. [Comparison with the original report](#10-comparison-with-the-original-report)
11. [Conclusions](#11-conclusions)
12. [Caveats](#12-caveats)
13. [How to reproduce](#13-how-to-reproduce)

---

## 1. Summary

| | Result |
|---|---|
| **Correctness** | **137 / 137** checks pass, including a numerical check of the backpropagation gradients |
| **Test accuracy** | **CIFAR-10 58.78 %**, **Fashion-MNIST 89.34 %**, **MNIST 98.06 %**. This matches the original report to within 0.05 points |
| **Training speed** | CIFAR-10: **15 400 images/s** (2.9 s per epoch, 88 s for 30 epochs). Fashion-MNIST and MNIST: **~97 000 images/s** |
| **Real-time classification** (CIFAR-10, one image) | **0.58 ms median, 0.61 ms at the 99th percentile** (GEMV kernel + CUDA graph + zero-copy). That is **2.7× faster** than the CPU's 1.54 ms median, with a 99th-percentile latency **5.4× lower** |
| **Batch classification** | **55 500 images/s** at batch size ≥ 512, **27×** the 6-core CPU's 2 050 images/s |
| **Incremental retraining** | Fine-tuning on only the new classes drops accuracy to **17.3 %** (the network forgets the old classes). Mixing in old images (replay) keeps **52.6 %**, at 1/8 of the cost of retraining from scratch (57.9 %) |
| **Fastest matrix multiply** | **680 GFLOPS** (128×128 register tile with `__launch_bounds__(256,2)`), against **432 GFLOPS** for the same kernel without it |
| **Speed compared with the original report** | Accuracy reproduces almost exactly, but timings are **~1.3× slower**, because this run did not lock the clocks with `jetson_clocks` ([section 10](#10-comparison-with-the-original-report)) |

---

## 2. Platform and how the run was done

| Item | Value |
|---|---|
| **Board** | NVIDIA Jetson Orin (`Orin (nvgpu)`), same board as Project 1. Power mode **25 W**. **`jetson_clocks` not used**, so clocks were dynamic |
| **GPU** | Ampere sm_87, 8 SMs, 1 020 MHz maximum, 2 MB L2 cache (as reported) |
| **Memory** | 7.5 GB LPDDR5 shared by CPU and GPU. **Only 1.8–2.4 GB was free** during the run |
| **CPU** | 6-core Arm Cortex-A78AE (OpenMP baselines) |
| **Software** | CUDA 13.2, driver 595.113. Built with `nvcc -O3 -std=c++17 -arch=sm_87 -Xcompiler -fopenmp` |
| **Data** | CIFAR-10 (binary version), Fashion-MNIST, MNIST, all from their official sources. 5 000 training images are held out for validation |

**Source code.** The code is exactly the `ESE566_P2/` code in this repo, compiled unchanged. Its `common.h` already handles the CUDA 13 `clockRate` removal.

**New script.** This commit adds `ESE566_P2/run_all.sh`, which builds the four programs and runs every experiment in order:

| Step | Command(s) | Time |
|---|---|---:|
| Correctness | `fnn_verify` | 1 s |
| Benchmarks | `fnn_bench` (default sizes, 5 repeats) | 149 s |
| Final training | `fnn_train` on CIFAR-10 (3072–1024–512–10, 30 epochs), Fashion-MNIST (784–512–256–10, 20 epochs), MNIST (784–512–256–10, 15 epochs). The trained models are saved | 92 + 12 + 10 s |
| Classification | `fnn_infer` with the CIFAR-10 and Fashion-MNIST models | 47 + 9 s |
| Incremental retraining | `fnn_train --incremental classes` and `--incremental data` (CIFAR-10) | 99 + 101 s |
| Settings study | 13 CIFAR-10 runs of 10 epochs, each changing one setting | 655 s |
| **Total** | | **≈ 20 min** |

**Training settings** (the same as the original report):
- batch 128
- learning rate 0.01 with cosine decay
- momentum 0.9, weight decay 5·10⁻⁴
- He initialisation
- per-channel normalisation computed from the training images only
- random left-right flips for CIFAR-10 and Fashion-MNIST (not MNIST)

**Defaults:** fused bias + activation, CUDA graph for the training step, all data kept on the GPU, validation done on the GPU after each epoch. All random seeds are fixed, so the accuracies are exactly repeatable.

---

## 3. Metrics

| Metric | Meaning |
|---|---|
| **Accuracy** | Fraction of images whose largest output is the true class. **Test accuracy** uses the official 10 000-image test set, which is only used at the end. **Validation** uses the 5 000 held-out training images and is checked every epoch |
| **Images/s** | Training: images processed per second of training-step time. Inference: images classified per second |
| **Train time** | Wall-clock time of the training epochs, not counting data loading (`train_ms` in `final.csv`) |
| **Latency p50 / p99 / max** | Time from "image bytes are in memory" until "predicted class is back on the CPU", over 2 000 single images (20 warm-up images excluded). p50 is the median and p99 the 99th percentile. **frames/s at p99** = 1000 / p99 in ms, the frame rate that is safe 99 % of the time |
| **GFLOPS** | Matrix multiply: 2·M·N·K per multiply. A training step counts about 6·B·n_in·n_out per layer (one forward and two backward multiplies) |
| **GB/s** | Effective bandwidth: bytes the algorithm must move ÷ time |
| **ms** (kernels) | Average of 5 runs after a warm-up, timed with CUDA events. Epochs and latencies use the CPU clock, because they include CPU work |
| **err** | Largest difference from a reference computed on the CPU in double precision. For inference rows, err = 1 − accuracy |

---

## 4. Correctness (`fnn_verify`)

**137 PASS, 0 FAIL**, the same count as the original report. The checks cover:

- **Every matrix-multiply kernel** (naive, tiled 16/32, register-blocked 64/128), in all three layouts training needs (A·B, Aᵀ·B and A·Bᵀ). They are tested on deliberately awkward sizes such as 37×53×29, in fp32 and fp64, including the fused bias/activation and the fused activation derivative f′.
- **The other building blocks, against the CPU:** the rectangular transpose; the softmax/cross-entropy variants; the bias-gradient (column-sum) variants; the SGD update; and building batches on the GPU, including the random flips.
- **Whole training steps** for every activation function and option, with and without CUDA graphs. The gradients match the CPU network, and so do the weights after 3 SGD steps.
- **Backpropagation against a numerical gradient,** (L(w+h) − L(w−h)) / 2h, in fp64.
- **The inference path:** the GEMV kernel in fp64, fp32 and fp16, the model file format, and a small learning test (accuracy rises from 9.5 % to 100 % in 5 epochs).

---

## 5. Training and test accuracy

![Training curves](report_figures/training_curves.png)

| Dataset | Network | Epochs | Train time | Images/s | Train acc. | Val. acc. | **Test acc.** |
|---|---|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | 3072–1024–512–10 (3.7 M weights) | 30 | 87.7 s | 15 370 | 95.7 % | 58.9 % | **58.78 %** |
| Fashion-MNIST | 784–512–256–10 | 20 | 11.3 s | 97 000 | 93.9 % | 90.1 % | **89.34 %** |
| MNIST | 784–512–256–10 | 15 | 8.6 s | 96 200 | 99.9 % | 97.9 % | **98.06 %** |

**What the numbers show:**

- **CIFAR-10 overfits.**
  - Training accuracy climbs steadily to 95.7 %.
  - Validation accuracy gains only 3.5 points after epoch 8 (55.4 % → 58.9 %), and only 1.7 points over the last 15 epochs (57.2 % → 58.9 %).
  - So the network is mostly memorising the training images, which is typical of a fully-connected network on natural images: it treats each pixel separately and has no notion of neighbouring pixels.
  - About 58–59 % is a normal ceiling for this kind of network on CIFAR-10. Convolutional networks reach much higher.
- **Fashion-MNIST and MNIST are much easier.**
  - Their validation accuracy is close to its final value within a few epochs.
  - MNIST reaches 97.9 % validation by epoch 8 and barely changes after that.
- **The validation set predicts test accuracy well:** they agree within **0.8 points** on all three datasets.
- **Per-class accuracy** (from `classacc.csv`):

  | Dataset | Best classes | Worst classes |
  |---|---|---|
  | CIFAR-10 | ship 72.6 %, automobile 67.2 %, airplane 66.4 % | **cat 41.7 %**, dog 47.4 %, bird 47.7 %, deer 49.7 % |
  | Fashion-MNIST | trouser and bag 97.3 % | **shirt 70.5 %**, confused with T-shirt, pullover and coat |
  | MNIST | 0 and 1, 99.1 % | 9, 96.9 % |

  The hard CIFAR-10 classes look alike at 32×32 pixels and often have similar backgrounds.
- **Throughput:**
  - CIFAR-10 trains at 15 400 images/s.
  - The two smaller networks train ~6× faster per image: their first layer has 784 instead of 3 072 inputs, and they have about 7× fewer weights (0.54 M vs 3.7 M).

---

## 6. Real-time classification (`fnn_infer`)

### 6.1 Single-image latency

![Latency](report_figures/latency_cifar10.png)

The four GPU versions build on each other, each adding one change to the previous one:
1. **GEMM:** runs the training kernels with batch size 1.
2. **GEMV:** switches to a matrix–vector kernel, one thread per output, with the input held in shared memory.
3. **+ CUDA graph:** the whole sequence (copy in → 3 layers → argmax → copy out) is recorded once and replayed with a single launch.
4. **+ zero-copy:** the image is written straight into memory the GPU reads, so there are no copies.

All versions agreed with the GEMM path on every one of the 2 000 images, so only the speed changes.

| Version | CIFAR-10 p50 | p99 | max | frames/s at p99 | Fashion-MNIST p50 | p99 |
|---|---:|---:|---:|---:|---:|---:|
| CPU (fp32, OpenMP) | 1 544 µs | 3 292 µs | 3 521 µs | 304 | 167 µs | 3 809 µs |
| GPU, GEMM kernels | 934 µs | 978 µs | 2 732 µs | 1 022 | 234 µs | 666 µs |
| GPU, GEMV kernel | 739 µs | 780 µs | 826 µs | 1 282 | 236 µs | 741 µs |
| + CUDA graph | 597 µs | 715 µs | 731 µs | 1 399 | 220 µs | 279 µs |
| **+ zero-copy** | **581 µs** | **611 µs** | 735 µs | **1 637** | **201 µs** | **241 µs** |
| same, fp16 weights | 630 µs | 668 µs | 745 µs | 1 498 | 108 µs | 1 085 µs |

**What the numbers show:**

- **Each change helps** for CIFAR-10. In total they cut the median from 0.93 ms to 0.58 ms (**1.6×**):

  | Change | Time saved |
  |---|---:|
  | GEMV instead of the batch-1 GEMM | 21 % |
  | + CUDA graph | 19 % |
  | + zero-copy | 3 % |

  - GEMV wins because a 1×K input wastes almost all of a 64×64 GEMM tile.
  - The graph saves the launch overhead of about 10 separate operations.
  - Zero-copy saves the two small `cudaMemcpy` calls.
- **The GPU latency is predictable: p99 is only 5 % above the median.**
  - The CPU's p99 is **2.1×** its median for CIFAR-10, and **23×** for Fashion-MNIST (3.8 ms against 0.17 ms). Its multi-threaded matrix–vector product is sometimes delayed by the operating-system scheduler.
  - For a camera pipeline, the p99 matters more than the median. The GPU version can safely run at ~1 600 frames/s, the CPU at ~300.
- **Fashion-MNIST: the GPU's main win is predictability.** Its network is 4× smaller, so the CPU's median (167 µs) is close to the GPU's (201 µs). But the GPU's p99 is **16× lower**.
- **fp16 weights did not help CIFAR-10 in this run** (630 vs 581 µs).
  - The original report found 490 µs with fp16, the fastest version there.
  - For the small Fashion-MNIST network, fp16 halved the median (108 µs) but had a much worse p99 (1.08 ms).
  - With dynamic clocks, single-image timings this short depend strongly on the GPU clock at that moment. That is the most likely reason for both effects ([section 12](#12-caveats)).
- **Unrolling the GEMV loop makes it slower:**

  | Unroll factor | 1 | 2 | 4 | 8 |
  |---|---:|---:|---:|---:|
  | GEMV time | **0.485 ms** | 0.516 ms | 0.561 ms | 0.833 ms |

  The kernel runs only ~8 blocks and is limited by how fast those few warps can stream the weights. More independent sums per thread only add register pressure.

### 6.2 Whole test set, batches and precision

![Throughput vs batch](report_figures/throughput_vs_batch.png)

| CIFAR-10, 10 000 test images | Time | Images/s | Accuracy |
|---|---:|---:|---:|
| GPU fp64 weights | 2 697 ms | 3 708 | 58.78 % |
| **GPU fp32** | **182 ms** | **55 024** | **58.78 %** |
| GPU fp16 weights, fp32 sums | 433 ms | 23 118 | 58.79 % |
| GPU fp16 weights, fp16 sums | 414 ms | 24 139 | 58.84 % |
| GPU fp32, 1 / 2 / 4 streams (250-image chunks, with copies) | 295 / 258 / 251 ms | 33 936 / 38 697 / 39 897 | 58.78 % |
| CPU, OpenMP, batches of 500 | 4 884 ms | 2 047 | 58.78 % |

**What the numbers show:**

- **Batching is what makes the GPU fast.**
  - Classification throughput grows from 755 images/s at batch 1 to **55 500 at batch 512–1 024**, 73× more.
  - Training throughput grows from 3 800 images/s (B = 16) to 26 500 (B = 2 048), levelling off from B ≈ 512.
  - Below about 512 rows, the matrix multiplies do not have enough blocks to keep all 8 SMs busy.
- **The GPU is 27× faster than the CPU** for batch classification.
- **Accuracy does not depend on precision.** All four precisions give 58.78–58.84 %, so a classifier needs neither fp64 nor fp32 sums.
- **fp16 is 2.3× slower for batches.**
  - The fp16 path converts each value to fp32 for the arithmetic, and does not use Tensor Cores.
  - The fp32 batch path uses the fast register-blocked GEMM.
- **fp64 is 15× slower** than fp32, because of the GPU's limited fp64 hardware.
- **Streams help when copies are involved.** Using 2 streams, so that the copy of one chunk overlaps the computation of the previous one, gives **+14 %**; 4 streams give +18 %.
  - The fp32 run without copies (182 ms) is still faster than any streamed run. On Jetson it is better to avoid the copies entirely.
- **Fashion-MNIST:** 285 000 images/s at batch 1 024, 12× the CPU's 23 300.

---

## 7. Incremental retraining

After the network is deployed, new labelled data arrives. A model trained on the first part of the data is updated in one of three ways:

| Strategy | What it does |
|---|---|
| Fine-tune on new data only | 5 epochs at 0.3× the learning rate |
| Fine-tune on new data + replay | 5 epochs on the new images mixed with an equal number of old ones |
| Retrain from scratch | 15 epochs on all the data |

The normalisation from the first training is kept fixed.

### 7.1 New classes arrive (CIFAR-10: ship and truck added later)

![Incremental](report_figures/incremental_classes.png)

| Strategy | Images used | Time | **All classes** | Old 8 classes | New 2 classes |
|---|---:|---:|---:|---:|---:|
| First model (8 classes only) | 36 040 | 35.4 s | 48.2 % | 60.3 % | 0.0 % |
| Fine-tune on new images only | 8 960 | **3.1 s** | **17.3 %** | **0.2 %** | 86.0 % |
| **Fine-tune + replay** | 17 920 | **5.9 s** | **52.6 %** | 46.5 % | 77.0 % |
| Retrain from scratch | 45 000 | 47.0 s | 57.9 % | 55.5 % | 67.6 % |

**What the numbers show:**

- **This is "catastrophic forgetting."** Fine-tuning only on ships and trucks teaches those two classes (86 %), but **wipes out the other eight (0.2 %)**. The output layer learns to always answer one of the two new classes.
- **Replay fixes most of it.**
  - Mixing in the same number of old images keeps the old classes at 46.5 % and the new ones at 77 %.
  - Overall that is **52.6 %, only 5.3 points below a full retrain, at 1/8 of the time** (5.9 s vs 47.0 s).
- **A full retrain is best, but slowest.** It is the only option that gets the old classes back near their original level.

### 7.2 More data of the same classes (CIFAR-10, half the training set first, the other half later)

| Strategy | Images | Time | Test accuracy |
|---|---:|---:|---:|
| First model (half the data) | 22 500 | 24.9 s | 54.8 % |
| Fine-tune on the new half only | 22 500 | 7.5 s | 56.0 % |
| Fine-tune + replay | 45 000 | 15.5 s | 56.8 % |
| Retrain from scratch | 45 000 | 45.2 s | 58.1 % |

When the new data contains the same classes, forgetting is not a problem. Fine-tuning on the new half alone still adds 1.2 points, and replay adds 0.8 more. A full retrain gains another 1.3 points for 3× the time of replay.

**Both tables reproduce the original report's accuracies exactly** (fixed seeds). The run times are ~1.3× longer.

---

## 8. Kernel and training-step benchmarks (`fnn_bench`)

### 8.1 Matrix multiply vs. size (square, fp32)

| Kernel | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---:|---:|---:|---:|---:|---:|
| CPU, OpenMP 6 cores | 12.5 | 27.2 | 19.3 | – | – | – |
| Naive (16×16 threads) | 47.0 | 62.7 | 146.3 | 148.5 | 148.4 | – |
| Tiled 16 | 55.8 | 172.3 | 172.0 | 172.0 | 172.1 | 171.2 |
| Register-blocked 64×64, 4×4 per thread | 138.9 | 369.1 | 296.5 | 306.9 | 305.7 | 289.7 |
| Register-blocked 128×128, 8×8 per thread | 102.0 | **449.9** | **428.9** | **432.2** | **429.4** | **397.2** |
| Register-blocked 64×64 fp64 | 9.4 | 28.0 | 28.1 | 28.2 | 28.3 | – |

**What the numbers show:**

- Once the matrix is large enough to fill the GPU (n ≥ 512), speed stays flat, so **time grows as n³**: 40 ms at 2048, 320 ms at 4096, 2.77 s at 8192.
- The 128×128 register-blocked kernel is **2.5× faster than tiled** and **2.9× faster than naive**.
- fp64 stays at **28 GFLOPS**, 15× slower than fp32, close to the GPU's fp64 hardware limit.

### 8.2 Launch configuration and register partitioning (n = 2048)

**Thread-block shape, naive GEMM:**

| Block shape | 8×8 | 16×16 | **32×8** | 32×16 | 32×32 | 64×4 | 128×2 | 256×1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **GFLOPS** | 92.8 | 148.4 | **188.4** | 180.5 | 112.9 | 158.5 | 135.8 | 89.1 |

- A block exactly one warp wide (32×8) lets each warp read 32 neighbouring values of B in a single transaction, which is why it is best.
- Narrow blocks (8×8) break those reads apart.
- Very wide blocks (256×1) lose reuse of A inside the block.

**Register blocking** (registers, shared memory and occupancy from the `[kernel]` lines in `bench.log`):

| Tile (BM×BN×BK), outputs per thread | Registers / thread | Blocks / SM | Occupancy | **GFLOPS** |
|---|---:|---:|---:|---:|
| 32×32×8, 2×2 | 64 | 4 | 67 % | 225.5 |
| 64×64×8, 4×4 | 72 | 3 | 50 % | 311.0 |
| 64×64×8, 4×4, `__launch_bounds__(256,4)` | 64 | 4 | 67 % | 407.3 |
| 64×64×16, 4×4 | 72 | 3 | 50 % | 520.3 |
| 128×64×8, 8×4 | 80 | 3 | 50 % | 521.2 |
| 128×128×8, 8×8 | **221** | 1 | **17 %** | 431.8 |
| **128×128×8, 8×8, `__launch_bounds__(256,2)`** | 128 (+96 B spill) | 2 | 33 % | **680.5** |

**What the numbers show:**

- **Higher occupancy does not mean higher speed.** The kernel with the most occupancy (32×32, 67 %) is the slowest. The fastest runs at only 33 %, because each thread keeps 64 results in registers and reuses every value it loads 8 times.
- **The key step is `__launch_bounds__(256,2)` on the 8×8 kernel: +58 %** (432 → 680 GFLOPS).
  - It squeezes the kernel from 221 to 128 registers, so 2 blocks fit per SM instead of 1.
  - That costs 96 bytes of register spill per thread, a small price for twice as many warps to switch between while waiting for memory.
  - The same trick on the 64×64 kernel gives +31 %.
- **A deeper K-tile** (BK 8 → 16) gives +67 % on the 64×64 kernel: fewer barriers and fewer tile loads per FMA.
- The original report found 809 GFLOPS for the `launch_bounds` kernel; here it reached 680 ([section 10](#10-comparison-with-the-original-report)).

### 8.3 Training-specific kernels

**Transposed operands and fusion.** Backpropagation needs Aᵀ·Δ and Δ·Wᵀ.

| Technique | Effect |
|---|---|
| Reading the operand transposed while loading the tile, instead of making a transposed copy first | Faster or equal in every case: **up to 1.13×** for the input gradient (tiled, B = 128: 4.63 vs 5.12 ms; register-blocked: 2.71 vs 3.05 ms) and 1.12× for the weight gradient (B = 512: 1.39 vs 1.55 ms) |
| Fusing bias + activation into the last step of the multiply | Saves **1–3 %** per layer (for example forward ReLU at B = 512: 1.95 vs 1.99 ms). The extra kernel only touches a B × n_out matrix that is still in L2 |

**Softmax + cross-entropy** (10 classes):

| Batch | One thread per row | Three separate kernels | One warp per row |
|---|---:|---:|---:|
| 8 192 rows | **271** Mrows/s | 87 Mrows/s | 43 Mrows/s |
| 65 536 rows | **339** Mrows/s | 101 Mrows/s | |

- With only 10 classes, one thread per row is enough, and fusing the three steps into one kernel is **3.4× faster** at large batches.
- A warp per row leaves 22 of its 32 threads idle.
- `__expf` (SFU) versus `expf` makes no measurable difference.

**SFU activations** (4096 × 1024 matrix, `--fast`):

| Activation | IEEE | SFU | Speed-up |
|---|---:|---:|---:|
| sigmoid | 0.572 ms | 0.558 ms | 1.03× |
| tanh | 0.592 ms | 0.542 ms | 1.09× |

The errors stay below 2.4e-7. The gain is small because these kernels are limited by memory, not arithmetic (the original report measured 1.38× for sigmoid).

**Bias gradient (column sum)**, time in µs:

| Version | 128×10 | 128×512 | 128×1 024 | 1 024×1 024 | 8 192×512 |
|---|---:|---:|---:|---:|---:|
| One atomic per element | 13.6 | 15.5 | 20.2 | 135.3 | 487.6 |
| Tree, divergent (`tid % 2s`) | 10.4 | 64.4 | 120.4 | 239.1 | 685.9 |
| Tree, sequential | 8.7 | 37.0 | 67.6 | 206.8 | 647.8 |
| One thread per column | 9.9 | 10.1 | 10.4 | 90.8 | 562.0 |
| **32×8 tiles + warp shuffle, 1 sync** | **7.8** | **8.7** | **9.5** | **76.1** | **277.8** |

- **Avoiding warp divergence matters.**
  - The interleaved tree (`tid % (2s)`), where neighbouring threads in a warp take different paths, is **1.7–1.8× slower** than the sequential tree at the CIFAR-10 sizes.
  - The final version (32 columns × 8 rows per block, one `__syncthreads`, then warp shuffles) is fastest at every size: **12.7× faster than the divergent tree at 128×1 024**.
- **ReLU backward written with an `if` or as a multiply by 0/1** runs at the same speed (61–108 GB/s). The compiler turns the short `if` into a predicated instruction, not a real branch.

**SGD update** (3.68 M parameters, momentum + weight decay):

| Threads per block | GB/s |
|---|---:|
| ≤ 256 (every unroll factor 1–8 and float4, most grid sizes) | 62–64 |
| **≥ 512** (float4) | **95.4–95.8**, about **94 % of the ~102 GB/s DRAM limit**, the fastest memory-bound kernel in either project |
| Too few threads (64 × 8 blocks) | 31.9 |

The cause of the jump at 512 threads was not investigated further. The kernel's default launch (256 threads) is the slower setting, so changing it would make each training step ~0.4 ms faster.

### 8.4 Whole training step

**Step time vs. hidden width** (network 3072–H–10, B = 128):

| H | GPU fp32 | GPU fp64 | CPU fp32 (OpenMP) | GPU vs CPU |
|---:|---:|---:|---:|---:|
| 256 | 4.4 ms (138 GFLOPS) | 17.3 ms | 18.7 ms | 4.3× |
| 1 024 | 8.1 ms (299 GFLOPS) | 60.5 ms | 96.0 ms | **11.8×** |
| 4 096 | 23.6 ms (411 GFLOPS) | 240.8 ms | – | |
| 16 384 | 91.8 ms (422 GFLOPS) | – | – | |

- Above H ≈ 2 048 the step time doubles each time H doubles, at a steady ~410–420 GFLOPS for the whole step.
- fp64 is **4–10× slower**.

**Batch size** (CIFAR-10 network, 3072–1024–512–10):

| Batch size B | Images/s | GFLOPS |
|---:|---:|---:|
| 16 | 3 784 | 83 |
| 128 | 15 347 | 338 |
| 512 | 25 354 | 559 |
| 2 048 | 26 505 | 584 |

Throughput flattens out above B ≈ 512, where every multiply has enough blocks for all 8 SMs.

**One change at a time** (CIFAR-10 step, B = 128; default 8.68 ms):

| Change | Time (ms) | vs default |
|---|---:|---:|
| No CUDA graph | 9.12 | +5 % |
| No graph, CPU waits after every batch | 8.86 | +2 % |
| All GEMMs naive / tiled 16 / tiled 32 | 18.32 / 13.21 / 15.46 | **+111 % / +52 % / +78 %** |
| All GEMMs register-blocked 64 / 128 | 9.19 / **6.90** | +6 % / **−21 %** |
| Bias + activation in separate kernels | 8.72 | +0.4 % |
| Transposed copies first | 8.44 | −3 % |
| Softmax thread-per-row / 3 kernels | 8.33 / 8.39 | −4 % / −3 % |
| Bias gradient atomics / divergent tree | 8.42 / 8.53 | −3 % / −2 % |
| SGD without unroll or float4 | 9.39 | +8 % |
| Sigmoid network, IEEE vs SFU | 9.72 vs 8.55 | SFU 12 % faster |

**What the numbers show:**

- **The matrix-multiply kernel is the choice that matters.**
  - The naive multiply makes the step 2.1× slower.
  - **Forcing the 128×128 register-blocked kernel for every multiply is 21 % faster than the default.** The default rule picks 64×64 tiles for matrices with fewer than 512 rows, and that turns out to be too cautious. With the larger tile, CIFAR-10 training would run at ~18 500 images/s instead of 15 400.
- **Most other changes are within ±5 %**, because the small kernels they affect are a small share of the step.
  - These ±5 % differences come from one run each and are close to the run-to-run noise ([section 12](#12-caveats)).
  - That is why some "un-optimised" variants appear slightly faster than the default.

**Data pipeline** (one epoch of 20 480 images):

| Pipeline | Time |
|---|---:|
| GPU builds the batches itself | 1 334 ms |
| CPU builds batches, overlapped with training | 1 346 ms |
| CPU builds batches, no overlap | 1 437 ms (+8 %) |

The CPU needs only 61 ms to build all 160 batches, so overlapping the two hardly matters. Keeping the dataset on the GPU, with no per-batch copies, is simplest and fastest.

---

## 9. Training time vs. accuracy: the settings study

![Settings](report_figures/settings_time_vs_accuracy.png)

13 CIFAR-10 training runs of 10 epochs each. Every run changes one thing from the default (3072–1024–512–10, B = 128, ReLU, fp32):

| Change | Setting | Training time | Test accuracy |
|---|---|---:|---:|
| Default | 1024–512, B = 128, ReLU, fp32 | 29.4 s | 57.61 % |
| **Precision** | **fp64** | **265.2 s (9.0×)** | 57.23 % |
| Network size | one layer of 256 | 9.6 s | 55.68 % |
| | one layer of 1 024 | 23.9 s | 56.97 % |
| | 2048–1024 | 65.0 s | 57.52 % |
| | 2048–1024–512 | 70.4 s | 58.40 % |
| | **4096–2048** | 163.3 s | **59.17 %** (best) |
| Batch size | B = 32 | 45.3 s | 57.83 % |
| | B = 512 | 17.6 s | 54.37 % |
| | B = 2 048 | 16.2 s | 48.80 % |
| Activation | sigmoid | 29.8 s | **43.43 %** |
| | tanh | 29.7 s | 52.65 % |
| | tanh with SFU intrinsics (`--fast`) | 29.3 s | 52.65 % |

**What the numbers show:**

- **fp32 is the right precision for training.** fp64 takes 9× longer and gives *lower* accuracy (57.2 vs 57.6 %; the difference is noise).
- **Bigger networks are more accurate, but with quickly diminishing returns.** Going from 256 to 4096–2048 units costs **17×** the time and buys only **3.5 points**. The default 1024–512 network gets most of the accuracy at 18 % of the largest network's cost.
- **The batch size is a speed-for-accuracy trade.**
  - B = 2 048 trains 1.8× faster than B = 128, but loses 8.8 points.
  - With the same learning rate and number of epochs, large batches take far fewer SGD steps (220 instead of 3 520), so the network learns less in 10 epochs.
  - Small batches (B = 32) are slightly more accurate, but 1.5× slower, because each multiply is too small to fill the GPU.
- **ReLU is clearly the best activation.**
  - tanh loses 5 points, and sigmoid 14 points: sigmoid's small derivative (at most 0.25) shrinks the gradients at every layer.
  - SFU intrinsics speed up tanh training by only ~1 % and do not change the result at all; the final loss is identical to the IEEE run.
- **The time per run** depends on the network's multiply work, not on the activation: all ReLU, tanh and sigmoid runs take ~29–30 s.

---

## 10. Comparison with the original report

| Quantity | Original report (Nov 2026) | This run | Match |
|---|---:|---:|---|
| Correctness checks | 137 / 137 | 137 / 137 | ✓ |
| Test accuracy CIFAR-10 / Fashion / MNIST | 58.8 / 89.3 / 98.1 % | 58.78 / 89.34 / 98.06 % | ✓ (within 0.05) |
| Incremental retraining (all 8 accuracies) | 48.2 / 17.3 / 52.6 / 57.9, 54.8 / 56.0 / 56.8 / 58.1 % | identical | ✓ exactly |
| Settings study accuracies (11 of 12 rows) | 57.6, 57.2, 55.7, 57.0, 57.5, 58.4, 59.2, 57.8, 54.4, 48.8, 52.7 % | 57.61, 57.23, 55.68, 56.97, 57.52, 58.40, 59.17, 57.83, 54.37, 48.80, 52.65 % | ✓ |
| Sigmoid, 10 epochs | 51.1 % | **43.43 %** | ✗ |
| CIFAR-10 training time (30 epochs) | 68.6 s, 19 700 images/s | 87.7 s, 15 370 images/s | 1.28× slower |
| Training-step speed-up over the CPU at H = 1 024 | 12.7× | 11.8× | ≈ |
| Single-image latency, best version | 0.49 ms (fp16) | 0.58 ms (fp32) | 1.2× slower |
| Best matrix multiply | 809 GFLOPS | 680 GFLOPS | 1.19× slower |
| fp64 training slowdown | 10.3× | 9.0× | ≈ |

**Accuracy reproduces almost exactly.** The code uses fixed random seeds and the same data, so the networks learn the same weights. All accuracies match to within rounding, except one.

**The exception is the sigmoid run** (43.4 % here, 51.1 % in the original report). The tanh run, which uses the same code path apart from the activation function, matches exactly (52.65 %). So the sigmoid run in the original report was probably made with different settings, or with an earlier version of the code. It is worth re-checking before quoting either number.

**Speed is consistently 1.2–1.3× slower.** The original report locked the GPU and memory clocks at their maximum with `sudo jetson_clocks`; this run used the default dynamic clocks of the 25 W mode (the GPU idles at 306 MHz). Short or bursty work suffers most, because the clock has to ramp up first: training steps, single-image latency and the bursts of a matrix-multiply benchmark. To reproduce the original timings, run `sudo jetson_clocks` first.

---

## 11. Conclusions

1. **The whole pipeline runs correctly on CUDA 13.2.** It builds unchanged and passes all 137 checks. Training, inference and retraining give the accuracies of the original report to within 0.05 points (one exception, sigmoid).
2. **The matrix multiply decides training speed.**
   - Register blocking with `__launch_bounds__` gives 680 GFLOPS, 1.6× the same kernel without it, and 3.6× naive at the same size.
   - Using the large tile in every layer would make CIFAR-10 training 21 % faster.
3. **Keep the GPU full.** Batches of ≥ 512 give 26 500 training images/s and 55 500 classified images/s. Batch 1 gives 755 classified images/s.
4. **For real time, remove overheads.** A matrix–vector kernel, a CUDA graph and zero-copy cut the CIFAR-10 latency from 0.93 to 0.58 ms. Just as important, the p99 is only 5 % above the median, against 2–23× on the CPU.
5. **Replay old data when retraining.** Fine-tuning on new classes alone forgets the old ones (17.3 %). Replay keeps 52.6 % at 1/8 of the cost of a full retrain.
6. **fp32 for training, ReLU for activation.**
   - fp64 costs 9× for no gain.
   - Sigmoid and tanh lose 5–14 points.
   - Wider networks and smaller batches gain only 1–3 points, at large cost.
7. **Memory-bound kernels can approach the DRAM limit:** the float4 SGD update with ≥ 512 threads per block reaches 95.8 GB/s, ~94 % of the paper bandwidth.

---

## 12. Caveats

- **Dynamic clocks.** `jetson_clocks` was not set, which accounts for the ~1.3× slower timings ([section 10](#10-comparison-with-the-original-report)). The relative comparisons within this run remain valid.
- **One run per configuration.**
  - Kernel benchmarks average 5 repeats.
  - Training runs, latencies (2 000 images) and step variants come from one run each.
  - Differences under ~5 % in the step-variant table, and the fp16 latency results, should be treated as noise.
- **Memory.** Only 1.8–2.4 GB of the shared 7.5 GB was free. The `--max` probe (the largest network that fits) was not run, so the original report's Table 9 was not reproduced.
- **Fashion-MNIST incremental retraining** (reported in the original Table 7) was not re-run. Only the CIFAR-10 scenarios were.
- **The GB/s and GFLOPS figures are worked out from formulas**, not hardware counters ([section 3](#3-metrics)).

---

## 13. How to reproduce

```bash
cd ESE566_P2
# datasets (not stored in the repo):
#   data/cifar-10-batches-bin/   from https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz
#   data/fashion/  data/mnist/   the four *-ubyte files each (gunzipped)
sudo jetson_clocks                     # optional: lock clocks to reproduce the original timings
./run_all.sh                           # everything (~20 min)
ONLY="train infer" ./run_all.sh        # only some steps
QUICK=1 ./run_all.sh                   # quick check: small sizes, 2 epochs
```

`run_all.sh` writes everything to `results/<timestamp>/`. The trained models go to `models/`. The charts in `report_figures/` were made from `results/20261211_165704/` with matplotlib.
