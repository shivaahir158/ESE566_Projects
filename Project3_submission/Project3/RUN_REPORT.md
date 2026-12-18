# ESE566 Project 3: Detailed Results Report (17 Dec 2026)

This report explains Huijun Han's Project 3, which decides **which layers of a small neural network should run on the CPU and which on the GPU** of a Jetson Orin Nano. It covers how the project works, what was measured, what the numbers mean, and where they should be read with care. The author's own report is [`Project3.pdf`](Project3.pdf).

**This is not a new board run.** The P1 and P2 run reports in this repo describe fresh runs on the Jetson. This one analyses the Jetson measurements that Huijun Han submitted, and adds two checks made on an x86 laptop ([section 4](#4-correctness-and-reproducibility)). Every timing below comes from the author's files:

| File | Contents |
|---|---|
| [`board_results/board.csv`](board_results/board.csv) | The 171 searches: chosen plan, predicted cost, accuracy, and measured times |
| [`board_results/rounds.csv`](board_results/rounds.csv) | The 2 052 individual timing rounds (p50 and p95) |
| [`board_results/profiles.csv`](board_results/profiles.csv) | 1 416 profiles: time of each layer and copy, registers, resident blocks |
| [`board_results/mapping_winners.csv`](board_results/mapping_winners.csv) | Predicted and measured best mapping for 15 sizes |
| [`board_results/gemm_repeat.csv`](board_results/gemm_repeat.csv) | Seven repeat rounds of one noisy case |
| [`results/`](results/) | Archived Project 2 measurements and an x86 CPU reference |

## Contents

1. [Summary](#1-summary)
2. [Platform and method](#2-platform-and-method)
3. [Metrics](#3-metrics)
4. [Correctness and reproducibility](#4-correctness-and-reproducibility)
5. [What each piece costs](#5-what-each-piece-costs)
6. [Which mapping wins](#6-which-mapping-wins)
7. [Selected plan against the baselines](#7-selected-plan-against-the-baselines)
8. [How good is the cost model?](#8-how-good-is-the-cost-model)
9. [GPU launch settings](#9-gpu-launch-settings)
10. [Accuracy floors](#10-accuracy-floors)
11. [Sensitivity to ±25 % changes](#11-sensitivity-to-25--changes)
12. [Square matrix kernels](#12-square-matrix-kernels)
13. [Comparison with the original report](#13-comparison-with-the-original-report)
14. [Conclusions](#14-conclusions)
15. [Caveats](#15-caveats)
16. [How to reproduce](#16-how-to-reproduce)

---

## 1. Summary

| | Result |
|---|---|
| **Question** | Where should each of the two layers run, and with which model and GPU settings, to be fastest while meeting an accuracy floor? |
| **Best mapping** (256-unit model `long`) | 1 image: **both layers on the CPU**. 8 images: **layer 1 on the GPU**. 24 images: **both on the GPU** |
| **Speed-up over the CPU** (median times) | **2.6–5.5×** at 8 images, **4.4–9.6×** at 24 images, none at 1 image |
| **Speed-up over the best Project 2 kernel** (median times) | **2.2–3.1×** at 8 images, **1.5–2.2×** at 24 images. At 1 image with `long`, the Project 2 warp kernel is **1.3× faster** than the selected plan |
| **Search quality** | Annealing found the best candidate in **171 / 171** searches. An offline replay gives the same 171 plans |
| **Cost model** | Overestimates GPU plans by **~20 %** (median). It picks the fastest mapping in **9 of 15** direct tests |
| **Accuracy** | `h64`: 85.68 % test. `long`: 87.13 % test, which **misses the 87.5 % floor** it met on validation data |
| **Worst GPU setting** | Copying the input into shared memory with the L1 cache preferred: up to **4.4× slower** for `h256`, because only one block fits per SM |
| **New in this report** | The only plan change in the sensitivity study traces to **one bad timing**, not to a real effect ([section 11](#11-sensitivity-to-25--changes)) |

---

## 2. Platform and method

| Item | Value |
|---|---|
| **Board** | NVIDIA Jetson Orin Nano, **MAXN_SUPER** power mode |
| **GPU** | Ampere, compute capability 8.7, 8 SMs, 2 MB L2 cache, 65 536 registers and 164 KB shared memory per SM |
| **Memory** | Shared by CPU and GPU (integrated GPU) |
| **System** | Linux 5.15.185-tegra. Built with `nvcc -O3 -std=c++14 -arch=sm_87`. The CUDA version was not recorded |
| **CPU code** | One thread, plain C++ loops compiled with `-O3` |
| **Data** | Fashion-MNIST: 6 000 validation images and 10 000 test images, evenly split over 10 classes |

### The network

| Step | Work | Size |
|---|---|---|
| **Layer 1** | Scale pixels to 0–1, multiply by weights, add bias, ReLU | 784 → H |
| **Layer 2** | Multiply by weights, add bias | H → 10 |
| **Argmax** | Pick the largest score (always on the CPU) | 10 → 1 |

Four trained models from the author's own Project 2 are used unchanged ("Project 2" in this report means that project, not `ESE566_P2/`): `h64`, `h128`, `h256` (H = 64, 128, 256) and `long` (H = 256, trained for 12 more epochs).

### The four mappings

The first letter is layer 1, the second is layer 2. **C** = CPU, **G** = GPU.

| Mapping | What must be copied |
|---|---|
| **CC** | Nothing |
| **GC** | Pixels in (784·B bytes), hidden values out (4·B·H bytes) |
| **CG** | Hidden values in (4·B·H bytes), scores out (40·B bytes) |
| **GG** | Pixels in (784·B bytes), scores out (40·B bytes) |

For GC and CG the batch can also be split in two halves, so that the CPU and GPU work at the same time.

### How a plan is chosen

1. **Profile.** Time each layer on the CPU and on the GPU, and each copy, on its own. Take the median of 13 repeats after 4 warm-ups.
2. **Predict.** Cost = layer times + copy times, all in µs. There are no weights to tune.
3. **Filter.** Keep only models whose validation accuracy **and** macro precision both meet the floor (85, 87 or 87.5 %).
4. **Search.** Simulated annealing over model, mapping, split and GPU settings: 1 100 steps, three random seeds, best result kept. At B = 8 and 24 there are 884 candidates; at B = 1 there are 532.
5. **Measure.** Time the chosen plan from pixels to labels, next to three baselines, in shuffled order.

**The baselines** use the same model and images as the chosen plan:

| Baseline | What it is |
|---|---|
| **CPU** | Both layers on one CPU thread (the same code as CC) |
| **P2 GEMM** | Project 2's register-blocked matrix multiply, whole batch at once |
| **P2 warp** | Project 2's one-warp-per-neuron kernel. It handles **one image per launch**, so a batch of 24 needs 48 launches |

---

## 3. Metrics

| Metric | Meaning |
|---|---|
| **Time per batch** | From "pixels are in CPU memory" until "labels are in CPU memory", copies included |
| **p50 / p95** | Median and 95th percentile of 128 timed batches, after 12 warm-ups |
| **Reported p95** | Median of the p95 values of three rounds. This is the figure used in the PDF |
| **Floor** | Minimum validation accuracy and macro precision |
| **Macro precision** | Precision of each class, averaged over the 10 classes |
| **SA gap** | Predicted cost of the annealed plan minus the true minimum over all candidates |
| **Resident blocks** | How many thread blocks fit on one SM at once, from the CUDA occupancy function |

**Why this report mostly uses p50.** The p95 values contain occasional large spikes. Of the 513 rounds per path, the p95 is more than twice the p50 in 76 (GEMM), 60 (warp), 20 (selected) and 1 (CPU). The medians are steadier, so they give a fairer picture of typical speed.

---

## 4. Correctness and reproducibility

Three checks were made for this report on an x86 laptop, without a Jetson:

| Check | Result |
|---|---|
| **Predictions.** Classify the 10 000 test images with the project's CPU code and compare a hash of the labels with the one stored for every Jetson row | **171 / 171 match.** Every selected plan on the board, CPU or GPU, gave exactly the labels that x86 gives |
| **Search.** Rebuild the costs from `profiles.csv` and run the annealing again | **171 / 171** identical plans and costs |
| **Archive analysis.** Run `replay.py` on the Project 2 data | Both output files identical to the submitted ones |

The first two are in [`replay_board.py`](replay_board.py), added with this report.

**What was not checked:** the timings themselves, which need the board. The project's own `smoke` test compares the scores of every mapping with the CPU on all validation images, but its output was not saved in the submission.

---

## 5. What each piece costs

![Layer time on CPU and GPU](report_figures/layer_time_cpu_vs_gpu.png)

**Model `h256`, default GPU settings, µs per batch:**

| B | Layer 1 CPU | Layer 1 GPU | Layer 2 CPU | Layer 2 GPU | Pixels in | Hidden out | Scores out |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 44.6 | 37.8 | 1.5 | 17.1 | 16.4 | 15.9 | 16.0 |
| 4 | 178.1 | 36.8 | 6.0 | 16.2 | 17.3 | 15.6 | 15.6 |
| 8 | 355.4 | 43.6 | 12.0 | 16.4 | 18.5 | 15.5 | 15.6 |
| 12 | 533.1 | 63.8 | 17.9 | 16.4 | 19.1 | 15.6 | 15.6 |
| 24 | 1065.1 | 105.1 | 35.7 | 16.4 | 22.8 | 15.6 | 15.6 |

**What the numbers show:**

- **Touching the GPU costs about 16 µs each time.** A one-byte copy takes 15.6–15.8 µs. This is launch and waiting time, not data transfer. It exists even though the CPU and GPU share the same memory.
- **The amount of data hardly matters.** Sending 24 images (18.8 KB) takes only about 7 µs more than sending one byte.
- **CPU time grows in step with the batch; GPU time does not.** From 1 to 24 images, layer 1 takes 24× longer on the CPU but only 2.8× longer on the GPU.
- **Layer 2 is too small for the GPU until B ≈ 12.** Its GPU time is a flat ~16.4 µs, which is nearly all overhead.

---

## 6. Which mapping wins

![Predicted cost of the four mappings](report_figures/mapping_cost_vs_batch.png)

**Predicted and measured best mapping.** The measured winner is the fastest of four unsplit mappings over seven rounds:

| H | B | CC | GC | CG | GG | Predicted best | Measured best | Measured p95 (µs) |
|---:|---:|---:|---:|---:|---:|---|---|---:|
| 64 | 1 | **12.1** | 48.1 | 59.1 | 64.0 | CC | CC | 12.5 |
| 64 | 4 | **47.8** | 49.4 | 93.6 | 64.1 | CC | GC ✗ | 35.2 |
| 64 | 8 | 95.6 | **57.8** | 140.0 | 71.0 | GC | GC | 37.8 |
| 64 | 12 | 143.6 | **59.4** | 186.4 | 71.0 | GC | GC | 40.5 |
| 64 | 24 | 286.7 | **77.8** | 325.2 | 84.8 | GC | GG ✗ | 60.6 |
| 128 | 1 | **22.8** | 48.5 | 69.2 | 63.8 | CC | CC | 22.8 |
| 128 | 4 | 90.3 | **57.5** | 134.6 | 70.6 | GC | GC | 36.3 |
| 128 | 8 | 180.7 | **67.3** | 221.8 | 77.4 | GC | GG ✗ | 44.5 |
| 128 | 12 | 271.3 | **77.4** | 309.0 | 84.5 | GC | GC | 50.1 |
| 128 | 24 | 540.5 | 100.4 | 570.3 | **98.8** | GG | GG | 73.9 |
| 256 | 1 | **46.2** | 56.3 | 92.2 | 71.0 | CC | GC ✗ | 34.4 |
| 256 | 4 | 184.2 | **67.3** | 225.3 | 77.5 | GC | GG ✗ | 43.7 |
| 256 | 8 | 367.4 | **87.0** | 403.3 | 91.3 | GC | GG ✗ | 58.5 |
| 256 | 12 | 551.0 | 100.4 | 580.6 | **98.9** | GG | GG | 72.6 |
| 256 | 24 | 1100.9 | 164.2 | 1114.2 | **144.9** | GG | GG | 116.4 |

(CC to GG are predicted costs in µs.)

**What the numbers show:**

- **As the work grows, layers move to the GPU one at a time:** CC, then GC, then GG.
- **CG is never best.** It pays for two copies in order to speed up the small layer.
- **GC and GG are often close.** Their predicted costs differ by less than 10 µs in 5 of the 15 rows, so small errors in the model can change the choice.
- **All six wrong predictions err the same way:** the measured winner uses the GPU for one more layer than predicted. [Section 8](#8-how-good-is-the-cost-model) explains why.

---

## 7. Selected plan against the baselines

![Selected plan and baselines](report_figures/baselines_vs_batch.png)

**Median time per batch (µs), median of three rounds:**

| B | Floor | Model | Mapping | CPU | P2 GEMM | P2 warp | **Selected** | vs CPU | vs best P2 | Images/s |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 85 % | h64 | CC | 12.5 | 146.1 | 37.2 | **12.1** | 1.03× | 3.07× | 82 000 |
| 1 | 87 % | long | CC | 45.7 | 160.3 | **35.7** | 45.7 | 1.00× | **0.78×** | 22 000 |
| 1 | 87.5 % | long | CC | 46.0 | 160.4 | **36.0** | 46.0 | 1.00× | **0.78×** | 22 000 |
| 8 | 85 % | h64 | GC | 95.9 | 149.3 | 112.6 | **36.3** | 2.64× | 3.11× | 221 000 |
| 8 | 87 % | long | GC | 362.2 | 161.3 | 143.3 | **66.3** | 5.47× | 2.16× | 121 000 |
| 8 | 87.5 % | long | GC | 362.6 | 163.0 | 143.8 | **65.8** | 5.51× | 2.19× | 122 000 |
| 24 | 85 % | h64 | GC | 289.8 | 145.7 | 292.4 | **65.4** | 4.43× | 2.23× | 367 000 |
| 24 | 87 % | long | GG | 1088.6 | 170.9 | 357.0 | **113.5** | 9.59× | 1.51× | 212 000 |
| 24 | 87.5 % | long | GG | 1086.9 | 171.8 | 355.6 | **113.3** | 9.59× | 1.52× | 212 000 |

**What the numbers show:**

- **Batching is what makes the GPU pay off.** For `long`, the cost per image falls from 45.7 µs at B = 1 to 4.7 µs at B = 24.
- **At B = 24 the fair rival is P2 GEMM, not P2 warp.** The warp kernel works through the images one by one, so its time grows with the batch. GEMM stays almost flat at 146–172 µs. Against GEMM the gain is 1.5–2.2×; against warp it is 3.1–4.5×.
- **One image with `long` is the weak spot.** The search keeps everything on the CPU (45.7 µs), but two options are faster:
  - P2 warp, at 35.7 µs. It was not one of the search's candidates.
  - GC, at 34.4 µs (p95), in the separate test of [section 6](#6-which-mapping-wins). It *was* a candidate, but the model overestimated its cost.
- **Across all 171 searches** (by p95), the selected plan lost to the fastest baseline 45 times. Of these, 42 are single-image cases. In 35 of them P2 warp was faster. In the other 7 only the CPU baseline was, and since it runs the same code, that difference is noise.

### How the p95 spikes change the picture

| Case | Warp p50 → p95 (µs) | Speed-up by p95 (PDF) | Speed-up by p50 |
|---|---:|---:|---:|
| B = 24, 85 % floor | 292 → 575 | **8.53×** | **4.47×** |
| B = 8, 87 % floor | 143 → 147 | 2.16× | 2.16× |
| B = 24, 87 % floor | 357 → 366 | 3.02× | 3.15× |

The PDF's largest gain over warp, 8.5×, comes mostly from slow outliers in the warp rounds. In typical use the gain is about 4.5×.

The author found a similar problem in the GEMM baseline at B = 8 and the 87.5 % floor, where the three p95 values were 539, 1 185 and 1 158 µs. Seven repeat rounds gave a median of **169 µs**.

---

## 8. How good is the cost model?

| Plans | Rows | Median error | Range |
|---|---:|---:|---:|
| CPU only (CC) | 57 | **+0.8 %** | −0.8 to +25.7 % |
| With a GPU layer | 114 | **−20.2 %** | −38.4 to +300.9 % |

Error = measured p95 ÷ predicted − 1. A negative value means the plan ran faster than predicted. The large positive values are p95 spikes.

**Why GPU plans are overestimated.** Each piece is timed on its own, and each of those timings includes waiting for the GPU to finish. A real plan queues all its GPU steps and **waits once**. Adding the pieces therefore counts the wait several times.

**The error is closer to a fixed amount than to a percentage.** Comparing prediction with measurement for the winners in [section 6](#6-which-mapping-wins):

| Mapping | GPU steps | Overestimate, median (range) |
|---|---:|---:|
| GC | 3 (copy, layer, copy) | **20.6 µs** (14.2–27.3), 6 cases |
| GG | 4 (copy, layer, layer, copy) | **28.5 µs** (24.2–33.8), 7 cases |

**A possible fix.** Subtracting these two constants (using the GC value for CG as well) raises the correct picks from **9 to 12 of 15**, and corrects the single-image `h256` case. The three remaining misses are all near-ties between GC and GG, less than 2.5 µs apart. The constants were fitted on the same 15 cases, so this shows what might be gained and is not a validated result. Profiling whole queued sequences instead of single steps would be the proper solution.

**Split batches were never chosen.** At B = 8 and 24, splitting GC raises its predicted cost (for `long` at B = 8, from 87 to 129 µs), because both halves pay the fixed GPU overhead. CG gains almost nothing from splitting.

---

## 9. GPU launch settings

**How much do the settings matter?** Predicted cost of the selected model and mapping under its 44 GPU settings:

| Case | Best | Default settings | Worst |
|---|---:|---:|---:|
| B = 8, h64, GC | 57.8 | 61.6 (+7 %) | 113.5 (2.0×) |
| B = 8, long, GC | 87.1 | 89.8 (+3 %) | 218.0 (2.5×) |
| B = 24, h64, GC | 77.8 | 83.8 (+8 %) | 217.9 (2.8×) |
| B = 24, long, GG | 145.7 | 164.1 (+13 %) | 510.9 (3.5×) |

(Default: 128 threads per block, at most 8 blocks per row, no unrolling, no staging, L1 preferred.)

Tuning gains 3–13 % over sensible defaults. Avoiding a bad setting matters far more.

### The setting to avoid: staging with the L1 cache preferred

**Staging** copies the input row into shared memory before computing.

![Staging and cache preference](report_figures/staging_and_cache.png)

| Setting (H = 256, B = 24, 128 threads, 16 blocks) | Shared memory per block | Resident blocks per SM | Layer 1 (µs) |
|---|---:|---:|---:|
| No staging, prefer L1 | 1.0 KB | 4 | 105.1 |
| No staging, prefer shared | 1.0 KB | 12 | 107.6 |
| **Staging, prefer L1** | **4.1 KB** | **1** | **462.3** |
| Staging, prefer shared | 4.1 KB | 12 | 106.1 |

(The "no staging" line in the chart is hidden behind "staging, prefer shared".)

- **The slowdown comes from occupancy.** With L1 preferred, little shared memory is set aside, so only one 4.1 KB block fits on each SM and most of the GPU sits idle. Preferring shared memory lets 12 blocks fit, and the penalty disappears.
- **Staging brings no real gain here,** even when it fits. Each block reads its input row only a few times, so there is little to save.
- **Going from 4 to 12 resident blocks changes nothing** without staging. Four blocks appear to keep each SM busy enough.

### The other settings

Median effect on layer 1 time over 64 matched pairs per batch size:

| Change | B = 1 | B = 8 | B = 24 |
|---|---:|---:|---:|
| 128 → 256 threads per block | **−22 %** | 0 % | −1 % |
| At most 8 → 16 blocks per row | −1 % | 0 % | 0 % |
| Unroll 1 → 4 | 0 % | 0 % | 0 % |

- **Threads matter only for a single image,** where too few blocks are launched to fill the GPU.
- **The register cap (48, 64 or 80) has no effect,** because the kernels use only 25–33 registers per thread. No profile shows any register spilling.

---

## 10. Accuracy floors

| Model | Validation acc. | Validation prec. | Test acc. | Test prec. | Meets (validation) |
|---|---:|---:|---:|---:|---|
| h64 | 86.80 % | 86.71 % | 85.68 % | 85.49 % | 85 % |
| h128 | 86.57 % | 86.46 % | 85.54 % | 85.34 % | 85 % |
| h256 | 87.03 % | 86.94 % | 85.84 % | 85.65 % | 85 % (precision misses 87 %) |
| **long** | **87.98 %** | **87.99 %** | **87.13 %** | **87.08 %** | 85, 87 and 87.5 % |

**What the numbers show:**

- **In effect there are only two choices.** `h64` is smaller *and* more accurate than `h128`. `long` is the same size as `h256` and more accurate. The 87 and 87.5 % floors both lead to `long`, so they are two runs of the same case.
- **Extra training helped more than extra width.** Going from 64 to 256 units adds 0.16 points of test accuracy. Twelve more epochs add 1.29.
- **Higher accuracy costs time.** Moving from `h64` to `long` gains 1.45 points and costs 3.8× at B = 1, 1.8× at B = 8 and 1.7× at B = 24 (p50).
- **The 87.5 % promise does not hold on new data.** `long` scores 87.13 % on the test set. The floor is applied to validation data, where all four models score 0.8–1.2 points higher. A safety margin of about one point would be sensible.

---

## 11. Sensitivity to ±25 % changes

Each setting was changed by −25 % and +25 % at three batch sizes and three floors: 162 cases. After each change, the model, mapping and split were chosen again; the GPU settings were not searched again.

| What changed | −25 %: median ratio | +25 %: median ratio | Plan changes |
|---|---:|---:|---:|
| Threads per block | 1.003 | 1.027 | 0 / 18 |
| Blocks per row | 1.025 | 1.010 | 0 / 18 |
| Register cap | 1.000 | 0.994 | 0 / 18 |
| Shared memory | 1.009 | 0.992 | 0 / 18 |
| Copy cost per byte (model only) | 1.007 | 1.000 | 0 / 18 |
| Fixed copy cost (model only) | 0.999 | 0.997 | 0 / 18 |
| All six together | 1.023 | 1.065 | 0 / 18 |
| L2 cache pressure | 1.033 | 1.104 | 0 / 18 |
| Batch size | 0.970 | 1.060 | 1 / 18 |

Ratio = time after the change ÷ time before (p95).

### The one plan change is a measurement error

With the batch reduced from 24 to 18 at the 85 % floor, the search switched from `h64` to `h128`. That is surprising, since `h128` is larger and less accurate. The profiles explain it:

| Profile at B = 18, 256 threads, 16 blocks, unroll 4 | GPU layer 1 (µs) |
|---|---:|
| `h64`, L1 preferred | 30.3 |
| **`h64`, shared preferred (the setting used)** | **465.5** |
| `h128`, L1 preferred | 43.4 |
| `h128`, shared preferred | 49.9 |

The `h64` reading of 465.5 µs is about 15× too high. With a normal value near 30 µs, `h64` would cost about 74 µs against 101 µs for `h128`, and the plan would not have changed. **So the real number of plan changes is most likely 0 of 162.**

The same error affects the B = 18 row in the PDF's batch sweep ("Measured Times Across Batch Sizes"), where `h128` at 94.0 µs is slower than `h64` is at B = 24 (67.5 µs).

### Other points

- **The large ratios are spikes.** The PDF lists four maximum ratios above 2.5 (up to 5.81). In all four, the p50 of every round is normal (72.9–73.8 µs in the worst case) and only the p95 jumps.
- **One third of the cases cannot react much.** At B = 1 the plan is CPU-only, so GPU settings have no effect on its speed.
- **Stability is partly built in.** CC, GC and GG are far apart at B = 1, but at B = 8 GC and GG are predicted only 4 µs apart for `long`. The plan stayed the same there too, although the direct test in section 6 found GG faster.

---

## 12. Square matrix kernels

The project also searches the archived Project 2 timings for the best square matrix multiply. Each kernel has five runs: the first three choose the winner, the last two check it.

| N | Chosen kernel | Check (ms) | Naive (ms) | Speed-up over naive |
|---:|---|---:|---:|---:|
| 127 | Register-blocked | 0.025 | 0.042 | 1.7× |
| 128 | Register-blocked, double-buffered | 0.024 | 0.085 | 3.5× |
| 256 | Register-blocked | 0.184 | 0.551 | 3.0× |
| 512 | Register-blocked | 0.965 | 5.296 | 5.5× |
| 1024 | Register-blocked | 3.770 | 14.460 | 3.8× |
| 2048 | Register-blocked | 32.424 | 162.913 | 5.0× |

- **Register blocking wins at every size,** as it does in `ESE566_P1` and `ESE566_P2`.
- **N = 2048 is less certain than it looks.** The double-buffered version lost on the three selection runs (34.6 against 32.7 ms) but was faster on the two check runs (28.8 against 32.4 ms). Its times fell steadily from 37.5 to 28.0 ms over the five runs, so more runs are needed to name a winner.

---

## 13. Comparison with the original report

| Claim in `Project3.pdf` | Recomputed here | Match |
|---|---|---|
| Annealing equals the true minimum in all 171 cases | 171 / 171, also when replayed | ✓ |
| 2.5–9.2× faster than the CPU at B = 8 and 24 (p95) | 2.49–9.21×. By p50: 2.64–9.59× | ✓ |
| 1.9–8.5× faster than P2 warp at B = 8 and 24 (p95) | 1.91–8.53×. **By p50: 2.16–4.47×** | ✓, but outliers inflate the top end |
| GPU plans run a median 20.2 % faster than predicted (114 rows) | −20.2 % | ✓ |
| The model picks the fastest mapping in 9 of 15 cases | 9 / 15 | ✓ |
| Selected plan loses to the fastest baseline in 45 of 171 cases | 45 | ✓ |
| Plan changed in 1 of 162 perturbed cases | 1, **caused by one bad profile** | ✓, but not a real effect |
| Test accuracy of `long` 87.13 %, below the 87.5 % floor | 87.13 % | ✓ |
| Register-blocked kernel wins five of six sizes | Five of six. **N = 2048 is uncertain** | ✓ |

The PDF's numbers are consistent with the submitted data. Its author already points out the single-image weakness, the overestimate, the noisy GEMM rounds and the missed accuracy floor.

---

## 14. Conclusions

1. **Batch size decides where the work should run.** One image belongs on the CPU for small models. From about 4–8 images, layer 1 belongs on the GPU. Layer 2 follows when both the batch and the model are large.
2. **The fixed cost of using the GPU is the key number.** It is about 16 µs per step and hardly depends on the amount of data. Reducing the number of separate steps and waits matters more than sending fewer bytes.
3. **Measure the whole sequence, not just the parts.** Adding separately timed steps overestimates GPU plans by about 20 µs (GC) to 29 µs (GG). That is enough to pick the wrong mapping in 6 of 15 cases.
4. **Include the best existing solution among the candidates.** The search lost at B = 1 partly because the Project 2 warp kernel was not an option.
5. **Compare against the strongest baseline.** At B = 24 that is P2 GEMM, and the gain over it is 1.5–2.2×.
6. **Check occupancy before using shared memory.** One poor combination of settings made layer 1 4.4× slower.
7. **Look at outliers before explaining them.** Single bad timings produced the largest speed-up over warp and the only plan change in the study.
8. **Annealing is not really tested here.** With at most 884 candidates, checking all of them is just as easy. A network with more layers would be a better test.

---

## 15. Caveats

- **No new board measurements.** All timings are the author's. The CUDA version, the run date and whether `jetson_clocks` was used are not recorded.
- **The CPU baseline uses one thread.** The CPU baselines in this repo's `ESE566_P1` and `ESE566_P2` use all 6 cores. A multi-threaded CPU version would reduce the speed-ups over the CPU and could move the switch to the GPU to larger batches.
- **Timings contain spikes,** mostly in the GPU paths. Three rounds are too few to average them out, and their cause is unknown.
- **The raw rounds of the 15-case mapping test are missing.** Only the winners are in the submission, so the margin between first and second place cannot be checked.
- **The fixed-offset correction in section 8** was fitted and tested on the same data.
- **Resident blocks** come from CUDA's occupancy function. They are an upper limit, not a measurement.
- **Only inference is studied,** on one small network and one dataset.

---

## 16. How to reproduce

**Without a Jetson** (needs `make`, `g++` and Python 3):

```bash
cd Project3_submission/Project3
make host
python3 replay_board.py        # replays the 171 searches and checks the predicted labels
python3 replay.py              # repeats the analysis of the Project 2 archive (rewrites results/)
```

**On the Jetson** (needs `nvcc`; use MAXN_SUPER mode and keep the board idle):

```bash
python3 experiment.py smoke                  # checks every mapping against the CPU
python3 experiment.py board --out new_run    # full run, without overwriting board_results/
python3 compare_mappings.py                  # the 15-case test of section 6
```

The charts in `report_figures/` were made from `board_results/` with matplotlib.
