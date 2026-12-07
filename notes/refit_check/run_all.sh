R=/Users/mohamedaminechafii/research/symmetry-pinn/results
o=all.jsonl
py() { python3 -W ignore refit_check.py "$@" --iters 2000 --out $o; }
py sensors loop_cubic_N1000_s1_k0_poly_0b61b392 1.1 1.2 1.3
py sensors_s10 loop_cubic_N1000_s10_k0_poly_48d92de3 1.1 1.2 1.3 2.1
py sensors_s10 loop_cubic_N1000_s10_k1_poly_a37856e8 1.1 1.3 1.5 1.4
py sensors_s10 loop_cubic_N1000_s10_k2_poly_a6bb7b2c 1.1 1.2 2.1 1.3
py sensors_s10_random loop_cubic_N1000_s10_k0_poly_e8cecc33 1.1 1.2
py sensors_s10_random loop_cubic_N1000_s10_k1_poly_6e2796d3 1.1 1.2
py sensors_s10_random loop_cubic_N1000_s10_k2_poly_3fa69dd6 1.1 1.2 2.1
py pilot9 loop_rd_cubic_N1000_s1_k0_poly_0c13ee32 1.1 1.2
py pilot9 loop_rd_cubic_e01_N1000_s1_k0_poly_907375dd 1.1 1.2
py pilot9 loop_rd_u5_N1000_s1_k0_poly_88854154 1.1 1.2
py kdv_pilot loop_kdv_cubic_N1000_s1_k0_poly_b1178af1 1.1 1.3 1.4 1.2
py kdv_pilot loop_kdv_g0_N1000_s1_k0_poly_0dd18e22 1.1 1.2 2.5 2.1
py kdv_pilot loop_kdv_const_N1000_s1_k0_poly0_7b9e56f4 1.1 1.2 2.1
echo done
