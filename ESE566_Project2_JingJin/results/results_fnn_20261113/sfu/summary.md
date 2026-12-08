### sfu

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=15, lr=0.01

| hidden | batch | fast_math | act | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | 0 | relu | 27.15 | 5.156 | 2.483e+04 | 0.5658 | 0.5668 | 1.633 | 0.557 | 162.4 |
| 1024x1024 | 128 | 1 | relu | 27.14 | 5.155 | 2.483e+04 | 0.5632 | 0.5664 | 1.626 | 0.558 | 162.6 |
| 1024x1024 | 128 | 0 | sigmoid | 27.18 | 5.162 | 2.48e+04 | 0.4496 | 0.4512 | 1.568 | 0.4556 | 163.4 |
| 1024x1024 | 128 | 1 | sigmoid | 27.18 | 5.163 | 2.479e+04 | 0.4496 | 0.4512 | 1.568 | 0.4556 | 163.2 |
| 1024x1024 | 128 | 0 | tanh | 27.18 | 5.162 | 2.48e+04 | 0.4916 | 0.5 | 1.842 | 0.479 | 163.1 |
| 1024x1024 | 128 | 1 | tanh | 27.18 | 5.163 | 2.479e+04 | 0.4916 | 0.5 | 1.842 | 0.479 | 163.4 |

### sfu_profile

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu, epochs=1, lr=0.01

| hidden | batch | act | train_s | step_ms | images_per_s | val_acc | best_val_acc | test_loss | test_acc | test_eval_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 128 | relu | 1.195 | 5.974 | 2.143e+04 | 0.4448 | 0.4448 | 1.558 | 0.443 | 182.3 |
| 1024x1024 | 128 | sigmoid | 1.199 | 5.993 | 2.136e+04 | 0.266 | 0.266 | 1.956 | 0.2759 | 182.6 |
| 1024x1024 | 128 | tanh | 1.362 | 6.808 | 1.88e+04 | 0.4116 | 0.4116 | 1.711 | 0.413 | 182 |

### profile

Common: dataset=cifar10, precision=fp32, gemm=reg, tile=16, fused=1, fast_math=1, softmax=warp, data=gpu, threads=256, blocks=0, build=gpu

| hidden | batch | act | phase | ms_per_step | share |
|---|---|---|---|---|---|
| 1024x1024 | 128 | relu | data | 0.1343 | 0.019 |
| 1024x1024 | 128 | relu | fwd_gemm | 3.421 | 0.475 |
| 1024x1024 | 128 | relu | fwd_elementwise | 0 | 0 |
| 1024x1024 | 128 | relu | softmax_loss | 0.0457 | 0.006 |
| 1024x1024 | 128 | relu | bwd_gemm | 2.356 | 0.327 |
| 1024x1024 | 128 | relu | bwd_elementwise | 0.23 | 0.032 |
| 1024x1024 | 128 | relu | update | 1.02 | 0.142 |
| 1024x1024 | 128 | sigmoid | data | 0.1306 | 0.018 |
| 1024x1024 | 128 | sigmoid | fwd_gemm | 3.432 | 0.475 |
| 1024x1024 | 128 | sigmoid | fwd_elementwise | 0 | 0 |
| 1024x1024 | 128 | sigmoid | softmax_loss | 0.0467 | 0.006 |
| 1024x1024 | 128 | sigmoid | bwd_gemm | 2.363 | 0.327 |
| 1024x1024 | 128 | sigmoid | bwd_elementwise | 0.2371 | 0.033 |
| 1024x1024 | 128 | sigmoid | update | 1.018 | 0.141 |
| 1024x1024 | 128 | tanh | data | 0.1795 | 0.022 |
| 1024x1024 | 128 | tanh | fwd_gemm | 3.56 | 0.443 |
| 1024x1024 | 128 | tanh | fwd_elementwise | 0 | 0 |
| 1024x1024 | 128 | tanh | softmax_loss | 0.083 | 0.01 |
| 1024x1024 | 128 | tanh | bwd_gemm | 2.597 | 0.323 |
| 1024x1024 | 128 | tanh | bwd_elementwise | 0.4756 | 0.059 |
| 1024x1024 | 128 | tanh | update | 1.142 | 0.142 |

