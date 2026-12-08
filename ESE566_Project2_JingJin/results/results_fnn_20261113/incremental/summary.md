### inc_base

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=20, lr=0.01

| hidden | batch | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 28.38 | 5.198 | 2.462e+04 | 0.5468 | 0.5498 | 1.916 | 0.5452 | 169 |

### inc_finetune_new

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=5, lr=0.002

| hidden | batch | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 2.083 | 5.341 | 2.397e+04 | 0.5392 | 0.5392 | 1.634 | 0.529 | 172.7 |

### inc_finetune_replay

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=5, lr=0.002

| hidden | batch | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 4.101 | 5.258 | 2.434e+04 | 0.5456 | 0.5468 | 1.637 | 0.5365 | 173 |

### inc_scratch

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=20, lr=0.01

| hidden | batch | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 36.48 | 5.197 | 2.463e+04 | 0.5688 | 0.5688 | 1.842 | 0.5669 | 173.3 |

### inc_skew_new

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=5, lr=0.002

| hidden | batch | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 0.481 | 6.417 | 1.995e+04 | 0.1546 | 0.1942 | 12.11 | 0.144 | 184.7 |

### inc_skew_replay

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=5, lr=0.002

| hidden | batch | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 1.489 | 5.514 | 2.321e+04 | 0.5342 | 0.5346 | 1.99 | 0.5213 | 195.4 |

