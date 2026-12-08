### infer

Common: dataset=cifar10, precision=eval, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu

| hidden | batch | infer | test_acc | test_loss | eval_ms | images_per_s |
|---|---|---|---|---|---|---|
| 1024x1024 | 256 | fp32 | 0.5638 | 1.856 | 155.6 | 6.426e+04 |
| 1024x1024 | 256 | fp16 | 0.5639 | 1.856 | 91.16 | 109699 |
| 1024x1024 | 256 | int8 | 0.5638 | 1.858 | 135.4 | 7.387e+04 |

### main

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=30, lr=0.01

| hidden | batch | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 54.3 | 5.156 | 2.482e+04 | 0.568 | 0.569 | 1.856 | 0.5638 | 169.2 |

### profile

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu

| hidden | batch | epochs | lr | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms | phase | ms_per_step | share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 1 | 0.01 | 2.069 | 5.895 | 2.171e+04 | 0.4684 | 0.4684 | 1.489 | 0.4673 | 178.7 |  |  |  |
| 1024x1024 | 128 |  |  |  |  |  |  |  |  |  |  | data | 0.1289 | 0.02 |
| 1024x1024 | 128 |  |  |  |  |  |  |  |  |  |  | fwd_gemm | 2.852 | 0.433 |
| 1024x1024 | 128 |  |  |  |  |  |  |  |  |  |  | fwd_elementwise | 0 | 0 |
| 1024x1024 | 128 |  |  |  |  |  |  |  |  |  |  | softmax_loss | 0.0458 | 0.007 |
| 1024x1024 | 128 |  |  |  |  |  |  |  |  |  |  | bwd_gemm | 2.323 | 0.352 |
| 1024x1024 | 128 |  |  |  |  |  |  |  |  |  |  | bwd_elementwise | 0.2381 | 0.036 |
| 1024x1024 | 128 |  |  |  |  |  |  |  |  |  |  | update | 1.005 | 0.152 |

### infer_fashion

Common: dataset=fashion, precision=eval, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu

| hidden | batch | infer | test_acc | test_loss | eval_ms | images_per_s |
|---|---|---|---|---|---|---|
| 1024x1024 | 256 | fp32 | 0.89 | 0.3148 | 78.44 | 127484 |
| 1024x1024 | 256 | fp16 | 0.89 | 0.3148 | 47.79 | 209270 |
| 1024x1024 | 256 | int8 | 0.8908 | 0.3147 | 60.06 | 166489 |

### main_fashion

Common: dataset=fashion, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=15, lr=0.01

| hidden | batch | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 17.86 | 2.775 | 4.612e+04 | 0.8936 | 0.895 | 0.3148 | 0.89 | 88.3 |

