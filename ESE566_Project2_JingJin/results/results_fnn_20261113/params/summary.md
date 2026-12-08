### alignment

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=1, lr=0.01

| hidden | batch | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|
| 1000x1000 | 128 | 1.572 | 5.241 | 2.442e+04 | 0.4674 | 0.4674 | 1.49 | 0.4706 | 163.5 |
| 1024x1024 | 128 | 1.589 | 5.298 | 2.416e+04 | 0.472 | 0.472 | 1.495 | 0.4755 | 162.8 |
| 1040x1040 | 128 | 1.753 | 5.843 | 2.19e+04 | 0.4756 | 0.4756 | 1.486 | 0.4818 | 199.4 |

### blocks

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, build=gpu, epochs=1, lr=0.01

| hidden | batch | blocks | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 0 | 1.581 | 5.27 | 2.429e+04 | 0.472 | 0.472 | 1.495 | 0.4755 | 162.7 |
| 1024x1024 | 128 | 128 | 1.583 | 5.276 | 2.426e+04 | 0.472 | 0.472 | 1.495 | 0.4755 | 161.8 |
| 1024x1024 | 128 | 16 | 1.703 | 5.676 | 2.255e+04 | 0.472 | 0.472 | 1.495 | 0.4755 | 174.4 |
| 1024x1024 | 128 | 256 | 1.583 | 5.277 | 2.425e+04 | 0.472 | 0.472 | 1.495 | 0.4755 | 162 |
| 1024x1024 | 128 | 32 | 1.59 | 5.299 | 2.415e+04 | 0.472 | 0.472 | 1.495 | 0.4755 | 164.8 |
| 1024x1024 | 128 | 64 | 1.61 | 5.367 | 2.385e+04 | 0.472 | 0.472 | 1.495 | 0.4755 | 162.8 |
| 1024x1024 | 128 | 8 | 1.975 | 6.584 | 1.944e+04 | 0.472 | 0.472 | 1.495 | 0.4755 | 183.7 |

### fusion

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=1, lr=0.01

| hidden | batch | fused | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 0 | 1.923 | 6.409 | 1.997e+04 | 0.472 | 0.472 | 1.495 | 0.4755 | 192.1 |
| 1024x1024 | 128 | 1 | 1.765 | 5.884 | 2.176e+04 | 0.472 | 0.472 | 1.495 | 0.4755 | 178.5 |

### profile

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fast_math=1, act=relu, data=gpu, threads=256, blocks=0, build=gpu

| hidden | batch | fused | softmax | phase | ms_per_step | share | repeats |
|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 0 | warp | data | 0.1477 | 0.02 |  |
| 1024x1024 | 128 | 0 | warp | fwd_gemm | 3.099 | 0.419 |  |
| 1024x1024 | 128 | 0 | warp | fwd_elementwise | 0.2664 | 0.036 |  |
| 1024x1024 | 128 | 0 | warp | softmax_loss | 0.0634 | 0.009 |  |
| 1024x1024 | 128 | 0 | warp | bwd_gemm | 2.432 | 0.329 |  |
| 1024x1024 | 128 | 0 | warp | bwd_elementwise | 0.3367 | 0.046 |  |
| 1024x1024 | 128 | 0 | warp | update | 1.051 | 0.142 |  |
| 1024x1024 | 128 | 1 | warp | data | 0.1295 | 0.019 | 2 |
| 1024x1024 | 128 | 1 | warp | fwd_gemm | 2.977 | 0.4415 | 2 |
| 1024x1024 | 128 | 1 | warp | fwd_elementwise | 0 | 0 | 2 |
| 1024x1024 | 128 | 1 | warp | softmax_loss | 0.04625 | 0.0065 | 2 |
| 1024x1024 | 128 | 1 | warp | bwd_gemm | 2.347 | 0.348 | 2 |
| 1024x1024 | 128 | 1 | warp | bwd_elementwise | 0.2372 | 0.035 | 2 |
| 1024x1024 | 128 | 1 | warp | update | 1.007 | 0.1495 | 2 |
| 1024x1024 | 128 | 1 | thread | data | 0.1783 | 0.023 |  |
| 1024x1024 | 128 | 1 | thread | fwd_gemm | 3.221 | 0.412 |  |
| 1024x1024 | 128 | 1 | thread | fwd_elementwise | 0 | 0 |  |
| 1024x1024 | 128 | 1 | thread | softmax_loss | 0.1068 | 0.014 |  |
| 1024x1024 | 128 | 1 | thread | bwd_gemm | 2.646 | 0.339 |  |
| 1024x1024 | 128 | 1 | thread | bwd_elementwise | 0.5089 | 0.065 |  |
| 1024x1024 | 128 | 1 | thread | update | 1.154 | 0.148 |  |

### gemm

Common: dataset=cifar10, precision=fp32, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=1, lr=0.01

| hidden | batch | gemm | tile | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | naive | 16 | 7.717 | 25.72 | 4976 | 0.472 | 0.472 | 1.495 | 0.4755 | 605.9 |
| 1024x1024 | 128 | reg | 16 | 1.586 | 5.286 | 2.421e+04 | 0.472 | 0.472 | 1.495 | 0.4755 | 163 |
| 1024x1024 | 128 | tiled | 16 | 5.488 | 18.29 | 6998 | 0.472 | 0.472 | 1.495 | 0.4755 | 605 |
| 1024x1024 | 128 | tiled | 32 | 5.999 | 20 | 6401 | 0.472 | 0.472 | 1.495 | 0.4755 | 690.8 |
| 1024x1024 | 128 | tiled | 8 | 9.887 | 32.96 | 3884 | 0.472 | 0.472 | 1.495 | 0.4755 | 985.1 |

### gemm_unroll

Common: dataset=cifar10, precision=fp32, gemm=tiled, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=1, lr=0.01

| hidden | batch | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 4.787 | 15.96 | 8021 | 0.472 | 0.472 | 1.495 | 0.4755 | 509.6 |

### registers

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=1, lr=0.01

| hidden | batch | repeats | train_s | step_ms | step_ms_min | step_ms_max | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms | test_eval_ms_min | test_eval_ms_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 3 | 1.54 | 5.135 | 5.111 | 5.261 | 2.493e+04 | 0.472 | 0.472 | 1.495 | 0.4755 | 155.2 | 154.6 | 168.1 |

### softmax

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, data=gpu, threads=256, blocks=0, build=gpu, epochs=1, lr=0.01

| hidden | batch | softmax | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | thread | 2.086 | 6.953 | 1.841e+04 | 0.4734 | 0.4734 | 1.494 | 0.4744 | 204.1 |
| 1024x1024 | 128 | warp | 1.804 | 6.012 | 2.129e+04 | 0.472 | 0.472 | 1.495 | 0.4755 | 177.5 |

### sync

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=1, lr=0.01

| hidden | batch | repeats | train_s | step_ms | step_ms_min | step_ms_max | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms | test_eval_ms_min | test_eval_ms_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 2 | 1.603 | 5.342 | 5.304 | 5.38 | 2.396e+04 | 0.472 | 0.472 | 1.495 | 0.4755 | 162.4 | 162.4 | 162.4 |

### threads

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, blocks=0, build=gpu, epochs=1, lr=0.01

| hidden | batch | threads | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 1024 | 1.745 | 5.816 | 2.201e+04 | 0.472 | 0.472 | 1.495 | 0.4755 | 166.2 |
| 1024x1024 | 128 | 128 | 1.606 | 5.352 | 2.392e+04 | 0.472 | 0.472 | 1.495 | 0.4755 | 167.9 |
| 1024x1024 | 128 | 256 | 1.607 | 5.358 | 2.389e+04 | 0.472 | 0.472 | 1.495 | 0.4755 | 173.6 |
| 1024x1024 | 128 | 32 | 1.868 | 6.227 | 2.056e+04 | 0.472 | 0.472 | 1.495 | 0.4755 | 178.7 |
| 1024x1024 | 128 | 512 | 1.603 | 5.342 | 2.396e+04 | 0.472 | 0.472 | 1.495 | 0.4755 | 167.7 |
| 1024x1024 | 128 | 64 | 1.694 | 5.646 | 2.267e+04 | 0.472 | 0.472 | 1.495 | 0.4755 | 167.2 |

