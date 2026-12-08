### infer_precision

Common: dataset=cifar10, precision=eval, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu

| hidden | batch | infer | repeats | test_acc | test_loss | eval_ms | eval_ms_min | eval_ms_max | images_per_s |
|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 256 | fp32 | 2 | 0.5619 | 1.85 | 154.4 | 150.8 | 157.9 | 6.482e+04 |
| 1024x1024 | 256 | fp16 | 2 | 0.5618 | 1.85 | 93.6 | 93.19 | 94.01 | 106840 |
| 1024x1024 | 256 | int8 | 2 | 0.5619 | 1.852 | 136.9 | 135.1 | 138.6 | 7.309e+04 |

### precision_fp64

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=5, lr=0.01

| hidden | batch | fast_math | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 1 | 9.138 | 5.207 | 2.458e+04 | 0.5334 | 0.5334 | 1.409 | 0.5291 | 167.7 |
| 1024x1024 | 128 | 0 | 158.2 | 90.17 | 1420 | 0.5248 | 0.5248 | 1.406 | 0.5265 | 3159 |

### precision

Common: dataset=cifar10, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=30, lr=0.01

| hidden | batch | precision | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | fp32 | 55.19 | 5.241 | 2.442e+04 | 0.568 | 0.569 | 1.856 | 0.5638 | 166.2 |
| 1024x1024 | 128 | mixed | 36.73 | 3.488 | 3.67e+04 | 0.5704 | 0.5724 | 1.845 | 0.5601 | 163.1 |

### precision_profile

Common: dataset=cifar10, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=1, lr=0.01

| hidden | batch | precision | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | fp32 | 1.177 | 5.885 | 2.175e+04 | 0.4448 | 0.4448 | 1.558 | 0.443 | 184.9 |
| 1024x1024 | 128 | mixed | 1.043 | 5.214 | 2.455e+04 | 0.4452 | 0.4452 | 1.557 | 0.4475 | 183.8 |

### profile

Common: dataset=cifar10, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu

| hidden | batch | precision | phase | ms_per_step | share |
|---|---|---|---|---|---|
| 1024x1024 | 128 | fp32 | data | 0.1292 | 0.018 |
| 1024x1024 | 128 | fp32 | fwd_gemm | 3.409 | 0.478 |
| 1024x1024 | 128 | fp32 | fwd_elementwise | 0 | 0 |
| 1024x1024 | 128 | fp32 | softmax_loss | 0.0423 | 0.006 |
| 1024x1024 | 128 | fp32 | bwd_gemm | 2.315 | 0.325 |
| 1024x1024 | 128 | fp32 | bwd_elementwise | 0.2154 | 0.03 |
| 1024x1024 | 128 | fp32 | update | 1.017 | 0.143 |
| 1024x1024 | 128 | mixed | data | 0.1583 | 0.025 |
| 1024x1024 | 128 | mixed | fwd_gemm | 2.405 | 0.373 |
| 1024x1024 | 128 | mixed | fwd_elementwise | 0.2921 | 0.045 |
| 1024x1024 | 128 | mixed | softmax_loss | 0.0774 | 0.012 |
| 1024x1024 | 128 | mixed | bwd_gemm | 1.395 | 0.216 |
| 1024x1024 | 128 | mixed | bwd_elementwise | 0.4168 | 0.065 |
| 1024x1024 | 128 | mixed | update | 1.702 | 0.264 |

### precision_noscale

Common: dataset=cifar10, precision=mixed, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=30, lr=0.01

| hidden | batch | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 36.72 | 3.487 | 3.671e+04 | 0.5776 | 0.5782 | 1.828 | 0.5681 | 168 |

