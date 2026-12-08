# Feedforward neural network in CUDA C on the Jetson Orin Nano Super

ESE 566 Project 2. A multilayer perceptron for image classification, trained with
backpropagation (mini-batch SGD with momentum) entirely with the matrix kernels
from Project 1. Target: Jetson Orin Nano Super, `sm_87`, CUDA 12.6, MAXN_SUPER.

```
image (D = 3072 for CIFAR-10) -> [Linear -> ReLU] x hidden layers -> Linear -> softmax (10 classes)
```

## Files

| File | Contents |
|---|---|
| `fnn.cu` | Network, training loop, validation/test, checkpoints, incremental retraining, INT8 post-training quantization, latency and memory modes, self-tests |
| `ops_gpu.cuh` | CUDA kernels: three GEMMs (naive, shared-memory tiled, register-tiled) with transposed operands and fused bias+activation; softmax + cross-entropy (warp or thread per row); bias gradient; SGD update; batch gather; Tensor Core GEMM (WMMA, FP16); INT8 GEMM (`__dp4a`) |
| `ops_cpu.h` | The same operations on the CPU (OpenMP): CPU baseline and reference for the self-test |
| `data.h` | CIFAR-10 binary and (Fashion-)MNIST idx loaders, per-channel normalization |
| `common.h` | Types, run-time configuration, timer, random numbers |
| `Makefile` | `fnn` (GPU), `fnn_double` (GPU, float64), `fnn_cpu` (CPU) and variants |
| `get_data.sh` | Downloads CIFAR-10 and Fashion-MNIST into `data/` |
| `run_fnn.sh` | All experiment stages (see below) |
| `summarize.py` | Builds `summary.md`, `summary.csv` and `epochs.csv` (learning curves) from logs |

## Math

For a batch X (B x D), layers l = 1..L:

```
forward    Z_l = A_{l-1} W_l + b_l          A_l = act(Z_l)          P = softmax(Z_L)
loss       L = -(1/B) sum_i log P[i, y_i]
backward   dZ_L = (P - Y) / B
           dW_l = A_{l-1}^T dZ_l            db_l = column sums of dZ_l
           dA_{l-1} = dZ_l W_l^T            dZ_{l-1} = dA_{l-1} * act'(A_{l-1})
update     V = mu V + dW + wd W             W = W - lr V
```

All matrix products are one of three GEMM forms, handled by the same kernels
without transposing memory: `A B` (forward), `A^T B` (weight gradient), `A B^T`
(input gradient).

## Build and quick start

```bash
bash get_data.sh                       # data/cifar10, data/fashion
make                                   # ./fnn  (also: make fnn_double fnn_cpu)
./fnn --mode selftest                  # every GPU kernel against the CPU reference
./fnn --mode gradcheck                 # backpropagation against finite differences
./fnn --dataset cifar10 --data-dir data/cifar10 --hidden 1024,1024 --epochs 30 --save cifar.ckpt
./fnn --mode eval --dataset cifar10 --data-dir data/cifar10 --load cifar.ckpt --infer fp32,fp16,int8
./fnn --mode latency --dataset cifar10 --data-dir data/cifar10 --load cifar.ckpt --graph 1 --batches 1,32
```

## Options (all `--key value`)

| Option | Default | Meaning |
|---|---|---|
| `--mode` | train | train, eval, latency, memory, selftest, gradcheck |
| `--dataset`, `--data-dir` | cifar10, data/DATASET | cifar10, fashion, mnist, synthetic |
| `--hidden` | 1024,1024 | hidden layer widths |
| `--batch`, `--epochs` | 128, 20 | mini-batch size (last partial batch dropped), epochs |
| `--lr`, `--momentum`, `--wd` | 0.01, 0.9, 5e-4 | SGD settings |
| `--lr-decay`, `--decay-every` | 0.5, 10 | learning rate x0.5 every 10 epochs |
| `--val` | 5000 | last N training images used for validation |
| `--save`, `--load` | | checkpoint (weights + momentum) |
| `--train-range a:b`, `--classes 3,5` | all | train on part of the pool / some classes (incremental data) |
| `--replay-range a:b`, `--replay-count k` | | add k random old images every epoch (replay) |
| `--precision` | fp32 | fp32 or mixed (FP16 Tensor Core GEMMs, FP32 master weights, loss scaling) |
| `--loss-scale` | 1024 | mixed precision loss scale |
| `--infer` | fp32 | eval/latency: any of fp32, fp16, int8 |
| `--gemm` | reg | naive, tiled (TILE from make), reg (64x64 register tiles) |
| `--fused` | 1 | bias + activation inside the GEMM epilogue |
| `--threads`, `--blocks` | 256, 0 | launch configuration of elementwise kernels (0 = one element per thread) |
| `--fast-math` | 1 | SFU intrinsics (`__expf`, `__logf`, `__fdividef`) |
| `--act` | relu | relu, sigmoid, tanh |
| `--softmax` | warp | warp or thread per row |
| `--data` | gpu | gpu (resident), host (copy per batch), async (double-buffered), zerocopy |
| `--sync-every-step` | 0 | read the loss back after every step (host synchronization) |
| `--profile` | 0 | time breakdown per phase (adds synchronizations) |
| `--graph` | 0 | latency mode: replay the inference as a CUDA Graph |
| `--max-steps` | 0 | limit steps per epoch (timing runs) |

Every measurement is printed as `RESULT config... | measurements...`; training
also prints one `EPOCH` line per epoch and a `CONFUSION` row per class.

## Experiments

```bash
export ARCH=sm_87
export RUN_DIR="$PWD/results_fnn_$(date +%Y%m%d_%H%M%S)"
bash run_fnn.sh setup       "$RUN_DIR"   # build, self-test, gradient checks             ~3 min
bash run_fnn.sh baseline    "$RUN_DIR"   # CIFAR-10 + Fashion-MNIST, profile, fp32/fp16/int8   ~5 min
bash run_fnn.sh incremental "$RUN_DIR"   # new data: fine-tune / replay / from scratch    ~5 min
bash run_fnn.sh latency     "$RUN_DIR"   # real-time latency, CUDA Graphs                 ~3 min
bash run_fnn.sh sizes       "$RUN_DIR"   # width, batch, depth; time vs accuracy           ~10 min
bash run_fnn.sh maxsize     "$RUN_DIR"   # largest width and batch that fit                ~5 min
bash run_fnn.sh params      "$RUN_DIR"   # threads, blocks, tiles, registers, unroll, fusion, divergence, syncs ~10 min
bash run_fnn.sh cpugpu      "$RUN_DIR"   # data pipeline modes, CPU baseline               ~3 min
bash run_fnn.sh sfu         "$RUN_DIR"   # SFU intrinsics vs precise math                  ~8 min
bash run_fnn.sh precision   "$RUN_DIR"   # fp32 / mixed / fp64 training; int8 / fp16 inference ~10 min
# or: bash run_fnn.sh all "$RUN_DIR"
```

`latency` uses the checkpoint from `baseline`. Times are estimates. Each stage
directory contains raw logs, `summary.md`, `summary.csv`, `epochs.csv`,
register usage, the power mode and tegrastats.

## Correctness

- `selftest`: each GPU kernel (all GEMM variants and transpose cases, odd sizes,
  epilogues, activations, softmax variants, reductions, update, gather, Tensor
  Core GEMM, INT8 quantize/GEMM) against `ops_cpu.h`.
- `gradcheck`: analytic gradients against central differences for tanh, sigmoid
  and ReLU networks (float64 build: absolute error ~1e-10).
- Training reports validation accuracy every epoch and test accuracy once at the
  end, with a per-class confusion matrix.
