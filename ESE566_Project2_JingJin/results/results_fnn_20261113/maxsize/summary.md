### maxsize_batch

Common: dataset=synthetic, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu

| hidden | batch | params | param_mib | device_mib | measured_mib | step_ms | gflops | loss_finite |
|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 131072 | 4206602 | 16 | 4672 | 5135 | 4266 | 775.2 | 1 |
| 1024x1024 | 16384 | 4206602 | 16 | 626.1 | 433 | 477.8 | 865 | 1 |
| 1024x1024 | 32768 | 4206602 | 16 | 1204 | 947 | 1021 | 809.8 | 1 |
| 1024x1024 | 4096 | 4206602 | 16 | 192.6 | 239 | 122.3 | 844.8 | 1 |
| 1024x1024 | 65536 | 4206602 | 16 | 2360 | 2309 | 2157 | 766.4 | 1 |
| 1024x1024 | 8192 | 4206602 | 16 | 337.1 | 230 | 243.4 | 849.1 | 1 |

### maxsize_fp32

Common: dataset=synthetic, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu

| hidden | batch | params | param_mib | device_mib | measured_mib | step_ms | gflops | loss_finite |
|---|---|---|---|---|---|---|---|---|
| 12288x12288 | 128 | 188891146 | 720.6 | 2199 | 1406 | 254.1 | 570.9 | 1 |
| 16384x16384 | 128 | 318963722 | 1217 | 3700 | 2127 | 474.8 | 515.9 | 1 |
| 18432x18432 | 128 | 396582922 | 1513 | 4594 | 2730 | 591.2 | 515.1 | 1 |
| 18944x18944 | 128 | 417298442 | 1592 | 4833 | 4797 | 622.8 | 514.5 | 1 |
| 4096x4096 | 128 | 29409290 | 112.2 | 350.1 | 3 | 40.61 | 556 | 1 |
| 8192x8192 | 128 | 92373002 | 352.4 | 1083 | 285 | 132.9 | 533.6 | 1 |

### maxsize_mixed

Common: dataset=synthetic, precision=mixed, gemm=reg, tile=16, fused=1, fast_math=1, act=relu, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu

| hidden | batch | params | param_mib | device_mib | measured_mib | step_ms | gflops | loss_finite |
|---|---|---|---|---|---|---|---|---|
| 12288x12288 | 128 | 188891146 | 720.6 | 2572 | 1603 | 185.8 | 780.8 | 1 |
| 16384x16384 | 128 | 318963722 | 1217 | 4325 | 3448 | 446.4 | 548.7 | 1 |
| 17408x17408 | 128 | 356724746 | 1361 | 4833 | 4988 | 767.2 | 357 | 1 |
| 17920x17920 | 128 | 376391690 | 1436 | 5098 | 3973 | 627.9 | 460.4 | 1 |
| 4096x4096 | 128 | 29409290 | 112.2 | 410.9 | 499 | 28.99 | 778.9 | 1 |
| 8192x8192 | 128 | 92373002 | 352.4 | 1268 | 885 | 90.93 | 780 | 1 |

