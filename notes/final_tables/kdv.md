# Final experiments, block kdv (experiments/final_eval.py; TOL 0.1)

decision: accepted vectors as correct/false (distance to the true span); loop = final model of the chain

| source | arm | sig | layout | N | k | true | cand | acc (ok/false) | rhs_err base / loop / oracle | nu_err % base / loop / oracle | g_err base / loop / oracle | h |
|---|---|---|---|---|---|---|---|---|---|---|
| kdv_const | poly0 | 1 | scattered | 1000 | 0 | Galilean, scaling_const | 10 | 2 (2/0) | 0.0571 / 0.00159 / 0.00158 | 0.15 / 0.16 / 0.18 | 0.0439 / 0.000574 / 0.000193 | 24 |
| kdv_const | poly0 | 1 | scattered | 1000 | 1 | Galilean, scaling_const | 10 | 2 (2/0) | 0.0144 / 0.000818 / 0.000343 | 0.25 / 0.074 / 0.017 | 0.0129 / 0.000444 / 0.000279 | 23 |
| kdv_const | poly0 | 1 | scattered | 1000 | 2 | Galilean, scaling_const | 7 | 2 (2/0) | 0.0301 / 0.000828 / 0.000176 | 0.012 / 0.15 / 0.033 | 0.0191 / 0.000137 / 2.26e-05 | 15 |
| kdv_cubic | poly | 1 | scattered | 1000 | 0 | - | 9 | 1 (0/1) | 0.0236 / 0.0335 / 0.0236 | 0.13 / 0.038 / 0.13 | 0.00755 / 0.0108 / 0.00755 | 19 |
| kdv_cubic | poly | 1 | scattered | 1000 | 1 | - | 2 | 0 (0/0) | 0.0136 / 0.0136 / 0.0136 | 0.47 / 0.47 / 0.47 | 0.00378 / 0.00378 / 0.00378 | 3.4 |
| kdv_cubic | poly | 1 | scattered | 1000 | 2 | - | 2 | 0 (0/0) | 0.0151 / 0.0151 / 0.0151 | 1.3 / 1.3 / 1.3 | 0.00111 / 0.00111 / 0.00111 | 3.5 |
| kdv_g0 | poly | 1 | scattered | 1000 | 0 | Galilean, scaling | 10 | 2 (2/0) | 0.0179 / 0.00375 / 0.000757 | 0.0091 / 0.095 / 0.051 | 0.00806 / 0.00153 / 3.81e-05 | 23 |
| kdv_g0 | poly | 1 | scattered | 1000 | 1 | Galilean, scaling | 2 | 0 (0/0) | 0.0159 / 0.0159 / 0.00794 | 0.33 / 0.33 / 0.41 | 0.00617 / 0.00617 / 0.000299 | 4.1 |
| kdv_g0 | poly | 1 | scattered | 1000 | 2 | Galilean, scaling | 9 | 2 (2/0) | 0.0148 / 0.0103 / 0.00935 | 0.43 / 0.9 / 0.81 | 0.00399 / 0.000169 / 1.17e-05 | 21 |

Summary per source (median over noise levels and k):

| source | chains | with a true symmetry found | with a false one accepted | median rhs_err base / loop / oracle | loop better than base |
|---|---|---|---|---|---|
| kdv_const | 3 | 3 | 0 | 0.0301 / 0.000828 / 0.000343 | 3/3 |
| kdv_cubic | 3 | 0 | 1 | 0.0151 / 0.0151 / 0.0151 | 0/3 |
| kdv_g0 | 3 | 2 | 0 | 0.0159 / 0.0103 / 0.00794 | 2/3 |
