## ./sfu
| Kernel | Instruction counts in SASS |
|---|---|
| `void accuracy_f32<6, false>(float const*, float*, int)` | MUFU.RSQ x2 |
| `void accuracy_f32<6, true>(float const*, float*, int)` | MUFU.RSQ x1 |
| `void accuracy_f32<5, false>(float const*, float*, int)` | MUFU.RCP x5 |
| `void accuracy_f32<5, true>(float const*, float*, int)` | MUFU.RCP x1 |
| `void accuracy_f32<4, false>(float const*, float*, int)` | MUFU.RCP x5, MUFU.RSQ x2 |
| `void accuracy_f32<4, true>(float const*, float*, int)` | MUFU.RSQ x1 |
| `void accuracy_f32<3, false>(float const*, float*, int)` | none |
| `void accuracy_f32<3, true>(float const*, float*, int)` | MUFU.LG2 x1 |
| `void accuracy_f32<2, false>(float const*, float*, int)` | MUFU.EX2 x1 |
| `void accuracy_f32<2, true>(float const*, float*, int)` | MUFU.EX2 x1 |
| `void accuracy_f32<1, false>(float const*, float*, int)` | FP64 (DFMA/DADD/DMUL) x1 |
| `void accuracy_f32<1, true>(float const*, float*, int)` | MUFU.COS x1 |
| `void accuracy_f32<0, false>(float const*, float*, int)` | FP64 (DFMA/DADD/DMUL) x1 |
| `void accuracy_f32<0, true>(float const*, float*, int)` | MUFU.SIN x1 |
| `void throughput_f64<6>(double*, double)` | FP64 (DFMA/DADD/DMUL) x307, MUFU.RSQ64H x33 |
| `void throughput_f32<6, true>(float*, float)` | MUFU.RSQ x32 |
| `void throughput_f32<6, false>(float*, float)` | MUFU.RSQ x33 |
| `void throughput_f64<5>(double*, double)` | FP64 (DFMA/DADD/DMUL) x215, MUFU.RCP64H x34 |
| `void throughput_f32<5, true>(float*, float)` | MUFU.RCP x32 |
| `void throughput_f32<5, false>(float*, float)` | MUFU.RCP x36 |
| `void throughput_f64<4>(double*, double)` | FP64 (DFMA/DADD/DMUL) x207, MUFU.RSQ64H x33 |
| `void throughput_f32<4, true>(float*, float)` | MUFU.RSQ x32 |
| `void throughput_f32<4, false>(float*, float)` | MUFU.RCP x36, MUFU.RSQ x33 |
| `void throughput_f64<3>(double*, double)` | FP64 (DFMA/DADD/DMUL) x999, MUFU.RCP64H x32 |
| `void throughput_f32<3, true>(float*, float)` | MUFU.LG2 x32 |
| `void throughput_f32<3, false>(float*, float)` | none |
| `void throughput_f64<2>(double*, double)` | FP64 (DFMA/DADD/DMUL) x597 |
| `void throughput_f32<2, true>(float*, float)` | MUFU.EX2 x32 |
| `void throughput_f32<2, false>(float*, float)` | MUFU.EX2 x32 |
| `void throughput_f64<1>(double*, double)` | FP64 (DFMA/DADD/DMUL) x519 |
| `void throughput_f32<1, true>(float*, float)` | MUFU.COS x32 |
| `void throughput_f32<1, false>(float*, float)` | FP64 (DFMA/DADD/DMUL) x32 |
| `void throughput_f64<0>(double*, double)` | FP64 (DFMA/DADD/DMUL) x519 |
| `void throughput_f32<0, true>(float*, float)` | MUFU.SIN x32 |
| `void throughput_f32<0, false>(float*, float)` | FP64 (DFMA/DADD/DMUL) x32 |
| `void softmax_rows_f32<true>(float const*, float*, int)` | MUFU.EX2 x1, MUFU.RCP x1 |
| `void softmax_rows_f32<false>(float const*, float*, int)` | MUFU.EX2 x1, MUFU.RCP x5 |
| `softmax_rows_f64(double const*, double*, int)` | FP64 (DFMA/DADD/DMUL) x42, MUFU.RCP64H x3 |

## ./matmul_half
| Kernel | Instruction counts in SASS |
|---|---|
| `mm_wmma(__half const*, __half const*, float*, int)` | HMMA (tensor core) x40 |
| `mm_fp16_acc16(__half const*, __half const*, __half*, int)` | HFMA2 x16 |
| `mm_fp16_acc32(__half const*, __half const*, float*, int)` | none |
| `mm_fp32(float const*, float const*, float*, int)` | none |

## ./eigen
| Kernel | Instruction counts in SASS |
|---|---|
| `rotate_rows_cuda(float const*, float*, float const*, float const*, int, int, int)` | MUFU.RCP x3 |
| `rotate_columns_cuda(float const*, float*, float const*, float const*, int, int, int)` | MUFU.RCP x3 |
| `rotation_cuda(float const*, float*, float*, int, int, int)` | MUFU.RCP x15, MUFU.RSQ x8 |

## ./eigen_fast
| Kernel | Instruction counts in SASS |
|---|---|
| `rotate_rows_cuda(float const*, float*, float const*, float const*, int, int, int)` | MUFU.RCP x3 |
| `rotate_columns_cuda(float const*, float*, float const*, float const*, int, int, int)` | MUFU.RCP x3 |
| `rotation_cuda(float const*, float*, float*, int, int, int)` | MUFU.RCP x7, MUFU.RSQ x3, MUFU.SQRT x3 |

## ./inverse
| Kernel | Instruction counts in SASS |
|---|---|
| `eliminate_cuda(float*, float*, float const*, int, int)` | MUFU.RCP x2 |
| `save_factors_cuda(float const*, float*, int, int)` | MUFU.RCP x1 |
| `normalize_row_cuda(float*, float*, int, int, float const*)` | MUFU.RCP x12, MUFU.RSQ x1 |
| `swap_rows_cuda(float*, float*, int, int, int const*)` | MUFU.RCP x1 |
| `find_pivot_cuda(float const*, int, int, int*, float*, int*, float)` | none |
| `identity_cuda(float*, int)` | MUFU.RCP x2 |

## ./inverse_fast
| Kernel | Instruction counts in SASS |
|---|---|
| `eliminate_cuda(float*, float*, float const*, int, int)` | MUFU.RCP x2 |
| `save_factors_cuda(float const*, float*, int, int)` | MUFU.RCP x1 |
| `normalize_row_cuda(float*, float*, int, int, float const*)` | MUFU.RCP x4 |
| `swap_rows_cuda(float*, float*, int, int, int const*)` | MUFU.RCP x1 |
| `find_pivot_cuda(float const*, int, int, int*, float*, int*, float)` | none |
| `identity_cuda(float*, int)` | MUFU.RCP x2 |

