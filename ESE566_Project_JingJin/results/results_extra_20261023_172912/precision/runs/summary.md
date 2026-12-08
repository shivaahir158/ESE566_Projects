| Operation | N | Input | Variant | Status | Median ms | Max abs err | Rel err | Residual max | Smallest-eig rel err | Note |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---|
| add | 4096 | random | float32 | OK | 6.756 | 2.98e-08 | 2.76e-08 |  |  |  |
| add | 4096 | random | float64 | OK | 12.965 | 0.00e+00 | 0.00e+00 |  |  |  |
| add | 4096 | random | fast32 | OK | 6.755 | 2.98e-08 | 2.76e-08 |  |  |  |
| trace | 4096 | random | float32 | OK | 0.062 | 1.71e-06 | 2.96e-07 |  |  |  |
| trace | 4096 | random | float64 | OK | 0.093 | 0.00e+00 | 0.00e+00 |  |  |  |
| trace | 4096 | random | fast32 | OK | 0.063 | 1.71e-06 | 2.96e-07 |  |  |  |
| matmul | 1024 | random | float32 | OK | 18.992 | 1.81e-05 | 5.73e-07 |  |  |  |
| matmul | 1024 | random | float64 | OK | 70.945 | 3.38e-14 | 7.98e-16 |  |  |  |
| matmul | 1024 | random | fast32 | OK | 22.025 | 1.81e-05 | 5.73e-07 |  |  |  |
| matmul | 2048 | random | float32 | OK | 109.665 | 4.60e-05 | 8.09e-07 |  |  |  |
| matmul | 2048 | random | float64 | OK | 546.412 | 7.82e-14 | 1.22e-15 |  |  |  |
| matmul | 2048 | random | fast32 | OK | 114.446 | 4.60e-05 | 8.09e-07 |  |  |  |
| inverse | 128 | diagdom (cond=1.60e+00) | float32 | OK | 8.037 | 4.13e-08 | 2.75e-07 | 9.78e-07 |  |  |
| inverse | 128 | diagdom (cond=1.60e+00) | float64 | OK | 8.574 | 6.94e-17 | 5.38e-16 | 2.33e-15 |  |  |
| inverse | 128 | diagdom (cond=1.60e+00) | fast32 | OK | 8.664 | 4.13e-08 | 2.75e-07 | 9.78e-07 |  |  |
| inverse | 128 | kappa1e2 (cond=1.00e+02) | float32 | OK | 9.116 | 4.81e-05 | 1.41e-06 | 2.84e-06 |  |  |
| inverse | 128 | kappa1e2 (cond=1.00e+02) | float64 | OK | 9.225 | 9.95e-14 | 3.03e-15 | 6.88e-15 |  |  |
| inverse | 128 | kappa1e2 (cond=1.00e+02) | fast32 | OK | 8.057 | 4.05e-05 | 1.36e-06 | 2.28e-06 |  |  |
| inverse | 128 | kappa1e4 (cond=1.00e+04) | float32 | OK | 8.710 | 5.60e-02 | 5.36e-05 | 8.60e-05 |  |  |
| inverse | 128 | kappa1e4 (cond=1.00e+04) | float64 | OK | 10.637 | 1.58e-10 | 1.28e-13 | 1.85e-13 |  |  |
| inverse | 128 | kappa1e4 (cond=1.00e+04) | fast32 | OK | 8.628 | 5.72e-02 | 5.07e-05 | 9.30e-05 |  |  |
| inverse | 128 | kappa1e6 (cond=9.99e+05) | float32 | OK | 9.459 | 3.28e+02 | 2.84e-03 | 1.10e-02 |  |  |
| inverse | 128 | kappa1e6 (cond=9.99e+05) | float64 | OK | 12.137 | 1.07e-06 | 1.12e-11 | 2.54e-11 |  |  |
| inverse | 128 | kappa1e6 (cond=9.99e+05) | fast32 | OK | 8.737 | 2.62e+02 | 3.16e-03 | 1.05e-02 |  |  |
| inverse | 256 | diagdom (cond=1.41e+00) | float32 | OK | 22.972 | 2.61e-08 | 4.01e-07 | 1.04e-06 |  |  |
| inverse | 256 | diagdom (cond=1.41e+00) | float64 | OK | 34.459 | 6.94e-17 | 7.28e-16 | 2.66e-15 |  |  |
| inverse | 256 | diagdom (cond=1.41e+00) | fast32 | OK | 18.101 | 2.61e-08 | 3.99e-07 | 1.04e-06 |  |  |
| inverse | 256 | kappa1e2 (cond=1.00e+02) | float32 | OK | 24.493 | 5.42e-05 | 2.04e-06 | 3.57e-06 |  |  |
| inverse | 256 | kappa1e2 (cond=1.00e+02) | float64 | OK | 32.242 | 1.21e-13 | 4.25e-15 | 8.66e-15 |  |  |
| inverse | 256 | kappa1e2 (cond=1.00e+02) | fast32 | OK | 23.517 | 6.75e-05 | 1.99e-06 | 3.83e-06 |  |  |
| inverse | 256 | kappa1e4 (cond=1.00e+04) | float32 | OK | 23.393 | 7.66e-02 | 7.74e-05 | 1.10e-04 |  |  |
| inverse | 256 | kappa1e4 (cond=1.00e+04) | float64 | OK | 32.600 | 1.63e-10 | 1.99e-13 | 3.27e-13 |  |  |
| inverse | 256 | kappa1e4 (cond=1.00e+04) | fast32 | OK | 23.536 | 1.11e-01 | 7.64e-05 | 8.86e-05 |  |  |
| inverse | 256 | kappa1e6 (cond=1.00e+06) | float32 | OK | 27.720 | 4.85e+02 | 4.11e-03 | 6.73e-03 |  |  |
| inverse | 256 | kappa1e6 (cond=1.00e+06) | float64 | OK | 30.341 | 1.06e-06 | 1.45e-11 | 1.82e-11 |  |  |
| inverse | 256 | kappa1e6 (cond=1.00e+06) | fast32 | OK | 23.473 | 5.04e+02 | 4.08e-03 | 7.33e-03 |  |  |
| eigen | 64 | diagdom (cond=1.83e+00) | float32 | OK | 10.100 | 1.34e-04 | 8.88e-06 |  | 5.42e-06 |  |
| eigen | 64 | diagdom (cond=1.83e+00) | float64 | OK | 14.698 | 1.72e-13 | 1.15e-14 |  | 5.83e-15 |  |
| eigen | 64 | diagdom (cond=1.83e+00) | fast32 | OK | 11.992 | 2.95e-04 | 1.96e-05 |  | 1.77e-05 |  |
| eigen | 64 | kappa1e2 (cond=1.00e+02) | float32 | OK | 14.117 | 8.38e-06 | 8.38e-06 |  | 1.32e-05 |  |
| eigen | 64 | kappa1e2 (cond=1.00e+02) | float64 | OK | 21.194 | 1.34e-14 | 1.34e-14 |  | 1.58e-14 |  |
| eigen | 64 | kappa1e2 (cond=1.00e+02) | fast32 | OK | 14.558 | 1.94e-05 | 1.94e-05 |  | 2.30e-05 |  |
| eigen | 64 | kappa1e4 (cond=1.00e+04) | float32 | OK | 17.489 | 7.88e-06 | 7.88e-06 |  | 1.55e-05 |  |
| eigen | 64 | kappa1e4 (cond=1.00e+04) | float64 | OK | 23.856 | 1.40e-14 | 1.40e-14 |  | 7.36e-14 |  |
| eigen | 64 | kappa1e4 (cond=1.00e+04) | fast32 | OK | 20.592 | 1.77e-05 | 1.77e-05 |  | 1.81e-04 |  |
| eigen | 64 | kappa1e6 (cond=1.00e+06) | float32 | OK | 15.693 | 9.89e-06 | 9.89e-06 |  | 2.09e-02 |  |
| eigen | 64 | kappa1e6 (cond=1.00e+06) | float64 | OK | 21.034 | 1.49e-14 | 1.49e-14 |  | 9.69e-12 |  |
| eigen | 64 | kappa1e6 (cond=1.00e+06) | fast32 | OK | 14.402 | 1.91e-05 | 1.91e-05 |  | 3.52e-03 |  |
| eigen | 128 | diagdom (cond=1.60e+00) | float32 | OK | 25.226 | 6.37e-04 | 2.28e-05 |  | 2.16e-05 |  |
| eigen | 128 | diagdom (cond=1.60e+00) | float64 | OK | 27.792 | 7.85e-13 | 2.81e-14 |  | 1.81e-14 |  |
| eigen | 128 | diagdom (cond=1.60e+00) | fast32 | OK | 24.892 | 1.37e-03 | 4.92e-05 |  | 4.21e-05 |  |
| eigen | 128 | kappa1e2 (cond=1.00e+02) | float32 | OK | 28.688 | 2.15e-05 | 2.15e-05 |  | 2.37e-05 |  |
| eigen | 128 | kappa1e2 (cond=1.00e+02) | float64 | OK | 38.893 | 2.61e-14 | 2.61e-14 |  | 2.86e-14 |  |
| eigen | 128 | kappa1e2 (cond=1.00e+02) | fast32 | OK | 29.149 | 4.95e-05 | 4.95e-05 |  | 5.60e-05 |  |
| eigen | 128 | kappa1e4 (cond=1.00e+04) | float32 | OK | 36.227 | 1.68e-05 | 1.68e-05 |  | 2.80e-04 |  |
| eigen | 128 | kappa1e4 (cond=1.00e+04) | float64 | OK | 52.402 | 3.00e-14 | 3.00e-14 |  | 3.45e-13 |  |
| eigen | 128 | kappa1e4 (cond=1.00e+04) | fast32 | OK | 26.434 | 3.95e-05 | 3.95e-05 |  | 1.83e-04 |  |
| eigen | 128 | kappa1e6 (cond=9.99e+05) | float32 | OK | 32.557 | 1.80e-05 | 1.80e-05 |  | 1.92e-02 |  |
| eigen | 128 | kappa1e6 (cond=9.99e+05) | float64 | OK | 62.393 | 2.61e-14 | 2.61e-14 |  | 2.67e-11 |  |
| eigen | 128 | kappa1e6 (cond=9.99e+05) | fast32 | OK | 26.518 | 3.98e-05 | 3.98e-05 |  | 1.85e-01 |  |
