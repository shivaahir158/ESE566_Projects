### depth_accuracy

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=15, lr=0.01

| hidden | batch | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|
| 1024 | 128 | 19.11 | 3.63 | 3.527e+04 | 0.553 | 0.5656 | 1.489 | 0.5433 | 132.4 |
| 1024x1024x1024 | 128 | 35.66 | 6.773 | 1.89e+04 | 0.5574 | 0.5574 | 1.856 | 0.5575 | 203.9 |
| 1024x1024x1024x1024 | 128 | 43.93 | 8.343 | 1.534e+04 | 0.5546 | 0.5606 | 2.188 | 0.5593 | 239 |

### size_batch

Common: dataset=synthetic, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu

| hidden | batch | params | param_mib | device_mib | measured_mib | step_ms | gflops | loss_finite |
|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 1024 | 4206602 | 16 | 84.3 | 12 | 31.94 | 808.9 | 1 |
| 1024x1024 | 128 | 4206602 | 16 | 52.7 | 15 | 6.016 | 536.7 | 1 |
| 1024x1024 | 16 | 4206602 | 16 | 48.7 | 12 | 4.119 | 98 | 1 |
| 1024x1024 | 2048 | 4206602 | 16 | 120.4 | 21 | 62.31 | 829.2 | 1 |
| 1024x1024 | 256 | 4206602 | 16 | 57.2 | 0 | 10.05 | 642.4 | 1 |
| 1024x1024 | 32 | 4206602 | 16 | 49.3 | 15 | 4.087 | 197.5 | 1 |
| 1024x1024 | 4096 | 4206602 | 16 | 192.6 | 33 | 122.4 | 844.2 | 1 |
| 1024x1024 | 512 | 4206602 | 16 | 66.2 | 3 | 17.27 | 748.1 | 1 |
| 1024x1024 | 64 | 4206602 | 16 | 50.4 | 5 | 5.111 | 315.9 | 1 |

### size_hidden

Common: dataset=synthetic, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu

| hidden | batch | params | param_mib | device_mib | measured_mib | step_ms | gflops | loss_finite |
|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 4206602 | 16 | 52.7 | 8 | 6.458 | 500 | 1 |
| 128x128 | 128 | 411146 | 1.6 | 6.6 | 0 | 2.222 | 142 | 1 |
| 2048x2048 | 128 | 10510346 | 40.1 | 127.8 | 2 | 13.89 | 581 | 1 |
| 256x256 | 128 | 855050 | 3.3 | 12.1 | 2 | 2.984 | 219.9 | 1 |
| 4096x4096 | 128 | 29409290 | 112.2 | 350.1 | 0 | 40.93 | 551.7 | 1 |
| 512x512 | 128 | 1841162 | 7 | 24.1 | 7 | 3.645 | 387.7 | 1 |
| 8192x8192 | 128 | 92373002 | 352.4 | 1083 | 329 | 121.3 | 584.9 | 1 |

### width_accuracy

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=15, lr=0.01

| hidden | batch | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 27.35 | 5.195 | 2.464e+04 | 0.5632 | 0.5664 | 1.626 | 0.558 | 167.8 |
| 128x128 | 128 | 7.194 | 1.367 | 9.367e+04 | 0.5272 | 0.5272 | 1.498 | 0.5174 | 73.2 |
| 2048x2048 | 128 | 66.56 | 12.64 | 1.012e+04 | 0.5714 | 0.5716 | 1.574 | 0.5705 | 370.8 |
| 256x256 | 128 | 9.254 | 1.758 | 7.282e+04 | 0.5356 | 0.5398 | 1.55 | 0.5374 | 80.8 |
| 4096x4096 | 128 | 195.7 | 37.17 | 3444 | 0.5822 | 0.5824 | 1.554 | 0.5751 | 961.7 |
| 512x512 | 128 | 12.84 | 2.438 | 5.25e+04 | 0.5448 | 0.5496 | 1.619 | 0.5434 | 88.5 |

