# Numerical preflight (synthetic only)
30 December 2026 UTC. Environment torch2.16.0+cpu; Python3.12.16; NumPy2.3.5. Executed with system python, PYTHONPATH to pinned CPU dependency installation, OMP/MKL/BLAS threads1, taskset CPU2. All 12 tests PASS, no retries or changed optimizer guards:
- r9/arch/test_paper_sphere_scaled.py: 3/3 (1.928s): meta parameter counts, exact legacy init and forward parity, scaled common tensors and causal shape.
- r9/language/tinystories/test_r21_mp2s.py: 3/3 (24.879s): shape/optimizer state counts/depth schedule; structured and random rank-one normalized covariance inverse-root FP32 residual and FP64 reference oracle at 120/272/304/312; all four arms exact deterministic 5+5 serialized resume vs uninterrupted ten updates on random synthetic bytes.
- r9/arch/test_mp2s_variable.py: 6/6 (6.859s): inherited variable-depth covariance normalization, fixed3 exact old/new, clipping and gradient parity, roots/zero/capture/resume.
No public-corpus fit, no GPU.
