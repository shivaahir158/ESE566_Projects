### gradcheck

Common: params=107

| act | precision | repeats | max_rel_err | max_abs_err | rel_tol | abs_tol | pass |
|---|---|---|---|---|---|---|---|
| tanh | float32 | 2 | 0.001722 | 1.117e-05 | 0.02 | 0.0001 | 1 |
| sigmoid | float32 | 2 | 0.005206 | 6.516e-06 | 0.02 | 0.0001 | 1 |
| relu | float32 | 2 | 0.003606 | 7.309e-06 | 0.02 | 0.0001 | 1 |
| tanh | float64 |  | 3.804e-06 | 2.313e-10 | 1e-06 | 1e-08 | 1 |
| sigmoid | float64 |  | 7.326e-06 | 2.291e-10 | 1e-06 | 1e-08 | 1 |
| relu | float64 |  | 1.718e-07 | 2.112e-10 | 1e-06 | 1e-08 | 1 |

### selftest

Common: precision=float32

| passed | failed |
|---|---|
| 254 | 0 |

