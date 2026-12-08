### cpu_baseline

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, epochs=1, lr=0.01

| hidden | batch | build | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | cpu | 4.938 | 164.6 | 778 | 0.3384 | 0.3384 | 1.964 | 0.3518 | 5798 |
| 1024x1024 | 128 | gpu | 0.187 | 6.229 | 2.055e+04 | 0.3382 | 0.3382 | 1.961 | 0.3523 | 170.6 |

### data_mode

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, threads=256, blocks=0, build=gpu, epochs=2, lr=0.01

| hidden | batch | data | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | async | 3.588 | 5.112 | 2.504e+04 | 0.4846 | 0.4846 | 1.474 | 0.4825 | 167.2 |
| 1024x1024 | 128 | gpu | 3.683 | 5.246 | 2.44e+04 | 0.4846 | 0.4846 | 1.474 | 0.4825 | 162.6 |
| 1024x1024 | 128 | host | 3.754 | 5.347 | 2.394e+04 | 0.4846 | 0.4846 | 1.474 | 0.4825 | 167.7 |
| 1024x1024 | 128 | zerocopy | 3.654 | 5.205 | 2.459e+04 | 0.4846 | 0.4846 | 1.474 | 0.4825 | 162.7 |

