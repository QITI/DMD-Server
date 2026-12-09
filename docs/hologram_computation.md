# Hologram computation: PyTorch migration, speed-up study and results

This document records the move of the hologram engine (pySLM2) from TensorFlow to PyTorch and the
study that followed to make hologram computation faster. All numbers below were measured on the
Bloodstone GPU PC in simulation (DMD disconnected), so upload time to the ALP board is not included.

Repositories:
- Hologram engine: [QITI/pySLM2-pytorch](https://github.com/QITI/pySLM2-pytorch) (fork of [QITI/pySLM2](https://github.com/QITI/pySLM2))
  - `master` (used by the server): fused IFTA iteration and batched API ("PyTorch optimized" below), commit `df28d13`
  - commit `e29f3f9`: first PyTorch port without optimizations ("PyTorch baseline" below)
  - commit `44103f1` (`master`): new hologram method `method="gradient"` (Section 5)
- Server: this repository (`dmd_server.py`)

## 1. Summary

| | TensorFlow 2.21 (WSL2 GPU) | PyTorch baseline (Windows GPU) | PyTorch optimized (Windows GPU) |
|---|---|---|---|
| IFTA, 2000 iterations, 1 frame | 7.9 s | 5.0 s | **1.7 s** |
| IFTA, 200 iterations, 1 frame | 0.77 s | 0.51 s | **0.18 s** |
| "random" method, 1 frame (1 / 10 ions) | 0.05 / 0.23 s | 0.011 / 0.018 s | 0.011 / 0.020 s |
| Runs on native Windows with the GPU | no (WSL2 only) | yes | yes |
| Hologram quality | reference | same | same |

- **IFTA is 4.7x faster than TensorFlow and 3.0x faster than the PyTorch baseline**, with the same quality
  (Section 4). The speed-up comes from fusing the element-wise steps of each iteration into one GPU kernel.
- **Iteration count:** fidelity and crosstalk keep improving up to N = 2000 for 1 and 5 ions (10 ions: up to
  N ~ 1000). N = 500 gives most of the gain in fidelity, but the worst-case crosstalk is still 1.4-3x higher
  than at N = 2000 (Section 4.2).
  With the optimized code, N = 2000 takes 1.7 s, so the server default (N = 2000) is kept.
- **Batching several frames** into one GPU call gives identical frames but takes 14-17% *longer* on this GPU (Section 4.4).
- **Frame compression:** `compute_hologram` now returns frames packed 8 mirrors per byte: 0.008 s instead of
  9.9 s per frame over RPC (Section 4.6).
- **Cache:** holograms are cached **in memory only** (not on disk). A cache-key bug was fixed (Section 4.5).
- **Better algorithm:** the new `method="gradient"` in pySLM2 (Section 5) reaches the quality of IFTA-2000 in
  N = 150 steps (0.17 s, 9.5x faster) for 5 and 10 ions and N = 500 (0.51 s, 3.2x faster) for 1 ion. At N = 500
  it has 6-13x lower worst-case crosstalk (IX max) and 21-25% more power in the signal window than IFTA-2000.
  The server accepts it as `method="gradient"`; IFTA keeps its defaults.
- **IFTA target scale:** IFTA itself gets better with its `s` parameter at 1.3 instead of 1 (same run time): for
  5 ions at N = 2000, IX max 9.6e-5 instead of 1.8e-4 and 16% more power in the window (Section 5).

## 2. PyTorch migration

### Why
- The server must run on **native Windows** because the Vialux ALP-4.3 library (`alp4395.dll`) is a Windows DLL.
- **TensorFlow has no GPU support on native Windows after version 2.10.** TensorFlow >= 2.11 runs on the CPU only
  on Windows; GPU use needs WSL2, which cannot load the ALP DLL. Hologram computation and DMD control would have
  to run in two separate environments.
- **TensorFlow 2.10 does not support the RTX 5060 Ti well.** It is built for CUDA 11.2 and has no kernels for
  Blackwell GPUs (compute capability 12.0). Kernels are compiled from PTX on first use: the first run took
  ~220 s, later runs 7 s for an FFT test that takes 0.1 s once compiled, and even after compilation that test
  was ~1.6x slower than with TF 2.21 in WSL2. TF 2.10 also needs Python <= 3.10 and numpy < 2 and no longer receives updates.

### Advantages of PyTorch
- **Native GPU support on Windows and Linux** with current CUDA (this PC: torch 2.15.0+cu132 with native
  `sm_120` kernels, no compile step). One Windows process does hologram computation and DMD control.
- **Faster**: the unchanged algorithm ran 1.6x faster than TensorFlow on the same GPU (5.0 s vs 7.9 s for
  IFTA-2000), and the PyTorch-level optimizations in this study brought it to 1.7 s.
- **Easier optimization**: custom fused GPU kernels (`torch.cuda.jiterator`) and in-place updates are available
  directly; TensorFlow graph mode made both hard.
- **Automatic differentiation** with eager execution: gradient-based hologram optimization can be prototyped in a
  few lines (Section 5).
- **Maintenance**: PyTorch is widely used and actively developed; new GPUs get support quickly.

### What changed
- pySLM2's public API (classes, methods, package name `pySLM2`) is unchanged; `dmd_server.py` needed no code change.
- `pySLM2.BACKEND.device` selects `cuda`/`cpu` (default: CUDA when available). `BACKEND.dtype` still selects 32/64 bit.
- The DMD-Server installs `pySLM2 @ git+https://github.com/QITI/pySLM2-pytorch@master` and `torch` from the CUDA 13.2
  index (`requirements.txt`).
- pySLM2's own test suite passes (31 passed, 10 skipped, same skips as the original) in 32-bit, 64-bit and CPU-only mode.

## 3. Test setup

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti, 8 GB, driver 621.01 |
| TensorFlow reference | TF 2.21.0 (CUDA 12.5 build) in WSL2, Python 3.12.3, original pySLM2 `master` |
| PyTorch | torch 2.15.0+cu132 on native Windows, Python 3.13.5 (server `.venv`), numpy 2.5.4 |
| DMD model | DLP9000 (2560 x 1600, 7.56 um), 369 nm, f = 250 mm, periodicity 4, theta = -pi/4, negative first order |
| Targets | 1, 5 and 10 Gaussian spots, waist 15 um, 50 um apart, rotated by -pi/4 (as in `compute_hologram`) |
| IFTA signal window | 2000 um x 500 um centred on the first order (as in `compute_hologram`) |
| Input profile | fixed smooth aberration phase map (defocus + astigmatism + coma-like terms), unit amplitude |
| Timing | wall time of `calculate_dmd_state` incl. copy to the CPU, GPU synchronized, best of 2, after warm-up |

All three implementations ran the same cases. Every result was scored by the same float64 numpy code
(`benchmarks/ifta_study.py report`), independent of the backend that produced it.

**Quality metrics** (image-plane field `g` of the binary hologram, ideal field `P` of the grey-scale grating,
both computed in float64; inside the signal window):
- *eff in window*: fraction of the total image-plane power inside the signal window.
- *fidelity*: overlap `|<P, g>|^2 / (<P,P> <g,g>)`; 1 = exact shape.
- *IX max / IX mean*: intensity of the error `|g - cP|^2` (c = best complex scale factor) relative to the peak
  intensity, maximum / mean over the window. This is a simulated relative-intensity-crosstalk figure.
- *spot non-uniformity*: (max - min) / mean of the spot intensities, each normalised by the same spot of the ideal
  field (multi-ion only).

## 4. Results

### 4.1 Speed

IFTA run time in seconds for 1 ion. PyTorch times are the same for 1, 5 and 10 ions to within 1%; TensorFlow's
grow with the number of ions (N = 200: 0.77 / 0.93 / 1.01 s for 1 / 5 / 10 ions).

| Iterations N | TF 2.21 (WSL) | PyTorch baseline | PyTorch optimized | speed-up vs TF | vs baseline |
|---|---|---|---|---|---|
| 50 | 0.231 | 0.138 | 0.057 | 4.1x | 2.4x |
| 100 | 0.417 | 0.262 | 0.099 | 4.2x | 2.6x |
| 200 | 0.769 | 0.512 | 0.181 | 4.2x | 2.8x |
| 500 | 1.921 | 1.259 | 0.429 | 4.5x | 2.9x |
| 1000 | 3.978 | 2.508 | 0.846 | 4.7x | 3.0x |
| 2000 | 7.902 | 4.998 | 1.676 | 4.7x | 3.0x |

TensorFlow's time per frame grows with the number of ions ("random": 0.05 s -> 0.23 s from 1 to 10 ions). The
likely reason is that building the target profile traces one TensorFlow function per Gaussian (TensorFlow printed
retracing warnings for these functions); not profiled further.

### 4.2 Quality vs. number of iterations (1, 5 and 10 ions)

PyTorch optimized (full tables for all three implementations: `pySLM2-pytorch/benchmarks/results/ifta_study_report.md`):

| N | time [s] | fidelity 1 / 5 / 10 ions | IX max 1 / 5 / 10 ions | IX mean 1 / 5 / 10 ions | non-uniformity 5 / 10 ions |
|---|---|---|---|---|---|
| random | 0.011-0.020 | 0.9878 / 0.9681 / 0.9558 | 2.4e-4 / 2.2e-3 / 9.3e-3 | 4.7e-6 / 6.1e-5 / 1.7e-4 | 0.017 / 0.033 |
| 50 | 0.06 | 0.9749 / 0.9722 / 0.9685 | 1.5e-3 / 1.4e-2 / 3.4e-2 | 9.7e-6 / 5.2e-5 / 1.2e-4 | 0.202 / 0.330 |
| 100 | 0.10 | 0.9872 / 0.9868 / 0.9850 | 4.4e-4 / 6.4e-3 / 1.2e-2 | 4.9e-6 / 2.5e-5 / 5.5e-5 | 0.127 / 0.188 |
| 200 | 0.18 | 0.9938 / 0.9936 / 0.9924 | 1.9e-4 / 2.0e-3 / 3.6e-3 | 2.4e-6 / 1.2e-5 / 2.8e-5 | 0.072 / 0.110 |
| 500 | 0.43 | 0.9975 / 0.9964 / 0.9951 | 7.5e-5 / 5.5e-4 / 1.7e-3 | 9.6e-7 / 6.7e-6 / 1.8e-5 | 0.040 / 0.082 |
| 1000 | 0.85 | 0.9986 / 0.9974 / 0.9960 | 3.7e-5 / 2.5e-4 / 1.2e-3 | 5.5e-7 / 4.9e-6 / 1.4e-5 | 0.028 / 0.075 |
| 2000 | 1.68 | 0.9989 / 0.9979 / 0.9964 | 3.4e-5 / 1.8e-4 / 1.2e-3 | 4.3e-7 / 3.8e-6 / 1.3e-5 | 0.023 / 0.076 |

Findings:
- Fidelity, IX and spot uniformity improve up to N = 2000 for 1 and 5 ions. For 10 ions, IX max and
  non-uniformity stop improving after N ~ 1000. The power in the window decreases slightly with N
  (1 ion: 0.124 at N = 50 to 0.119 at N = 2000).
- Short runs (N <= 100) have a higher worst-case crosstalk (IX max) than the "random" method: the IFTA threshold
  ramps from 0 to 0.5 over the N iterations, so small N binarizes abruptly. From N = 200 IFTA is better than
  "random" in IX max and IX mean for 1, 5 and 10 ions.
- The "random" method gives the most uniform spots (non-uniformity 0.017 / 0.033 for 5 / 10 ions), better than
  IFTA even at N = 2000 (0.023 / 0.076).
- Multi-ion holograms are harder: at N = 2000, IX max is 3.4e-5 (1 ion), 1.8e-4 (5 ions), 1.2e-3 (10 ions).
- **Early stopping does not apply** to this IFTA: the binarization threshold depends on N, and the hologram is only
  fully binary at the last iteration. A smaller N is a different schedule, not an early stop.
- Recommendation: keep N = 2000 (1.7 s per frame now). N = 500-1000 is a reasonable choice for quick tests.
- The three implementations agree for every case: fidelity within 0.0013, power in the window within 0.001,
  IX mean within 15%. IX max (a single worst pixel) differs by up to 1.8x between implementations
  (e.g. 5 ions, N = 2000: 1.0e-4 to 1.8e-4) because of float32 rounding differences (see 4.3); differences in
  IX max below ~2x should not be read as real.

### 4.3 Fused IFTA iteration (point 3a)

Each iteration does: binarize -> multiply by input profile -> inverse FFT -> replace the field in the signal
window -> FFT -> divide by the input profile. Measured per iteration on 2560 x 1600 complex64:

| Step | baseline [ms] | optimized [ms] |
|---|---|---|
| binarize (2x `where`) | 0.37 | fused: 0.25 |
| multiply by input profile | 0.38 | (fused) |
| divide by input profile, take real part, mask | 0.40 | (fused) |
| inverse FFT (incl. 1/n scaling pass) | 0.37 | ~0.3 (unnormalized, scaling folded into the fused kernel; not measured separately) |
| window correction `(P - u) W + u` | 0.75 | 0.02 (copy of the ~27k window pixels only) |
| FFT | 0.29 | 0.29 |
| **total** | **2.52** | **0.84** (= 1.676 s / 2000 iterations) |

Changes (`pySLM2/_lib.py`, pySLM2-pytorch `master`):
- One fused GPU kernel (`torch.cuda.jiterator`, compiled once at first use) computes
  `Re(F / A)` -> binarize -> `A * g` in a single pass. A CPU / 64-bit fallback does the same math with normal
  PyTorch operations. `torch.compile` was tried first but needs Triton, which is not installed on Windows.
- For a binary (0/1) signal window, the correction only copies the window pixels instead of doing three
  full-array operations.
- The inverse FFT is left unnormalized and the 1/n factor is folded into the fused kernel.

Correctness:
- In 64-bit mode, optimized and baseline produce **identical** holograms (0 differing pixels, 5 ions, N = 200).
- In 32-bit mode they differ in 0.01-0.7% of the pixels. This comes from float32 rounding, not from the change:
  32-bit vs 64-bit of the *same* implementation differs by the same amount (8,763 pixels baseline, 8,693 optimized),
  and so do TensorFlow vs PyTorch baseline. The quality metrics are the same (4.2).
- pySLM2 test suite: 31 passed, 10 skipped (GPU 32-bit, GPU 64-bit, CPU-only).

### 4.4 Batching several frames (point 3b)

New method `DMD.calculate_dmd_states(input_profile, target_profiles, method, **kwargs)` computes several
holograms in one call (stacked FFTs and kernels). 8 different single-ion frames:

| N | mode | total [s] | per frame [s] | vs loop | pixels != loop | peak GPU memory |
|---|---|---|---|---|---|---|
| 500 | loop of `calculate_dmd_state` | 3.44 | 0.430 | 1.00 | - | - |
| 500 | batch of 2 / 4 / 8 | 3.98 / 3.96 / 3.98 | 0.497 | 0.87x | 0 | 2794 / 3361 / 4393 MiB |
| 2000 | loop of `calculate_dmd_state` | 13.39 | 1.674 | 1.00 | - | - |
| 2000 | batch of 2 / 4 / 8 | 15.56 / 15.63 / 15.67 | 1.95 | 0.86x | 0 | 3518 / 4081 / 5113 MiB |

Batching gives identical frames but takes 14-17% longer. The FFTs get slower per frame in a batch
(inverse FFT 0.38 -> 0.53 ms, FFT 0.30 -> 0.36 ms per frame); the fused kernel stays at 0.25 ms per frame.
The cause was not investigated further; GPU cache behaviour with one 33 MB frame vs. several is a possible
explanation. The server keeps
computing frames one at a time. The batched API is kept (correct, tested) for GPUs where it may pay off.

### 4.5 Hologram cache (point 2)

- `HologramCache` in `dmd_server.py` is an **in-memory dictionary**; holograms are **not saved to disk** and are
  lost when the server restarts (including the restarts done by the auto-start task).
- **Bug fixed:** the cache key did not include the method parameters. A hologram computed with `N=200` was
  returned for a later request with `N=2000` (same for `r` and `double_pass`). The key now includes `N` for
  "ifta", `r` for "random" and `double_pass`.

### 4.6 Frame compression over RPC (point 4)

`compute_hologram` used to return the frame as a nested list of ~4 million booleans. It now returns
`{"shape": [1600, 2560], "bits": uint8 array}` (8 mirrors per byte, `numpy.packbits`); sipyco sends numpy arrays
as base64, so a frame is ~0.68 MB on the wire. `packed=False` returns the old list format.
`display_static`, `upload_single` and `upload_sequence` accept packed frames (and still accept arrays/lists),
which also keeps uploads of custom frames below sipyco's 4 MB request limit.

| Measured over sipyco on the same PC (frame from the cache, no computation) | time |
|---|---|
| `compute_hologram(..., packed=False)` (old format) | 9.93 s |
| `compute_hologram(...)` packed + client-side unpack | 0.008 s |
| `upload_sequence` of 3 packed frames (simulation) | 0.031 s |

Inside the server, `prepare_ion_sequence` no longer converts every frame to a list and back
(5 frames: "random" 0.73 -> 0.40 s, IFTA-200 3.23 -> 2.90 s, baseline pySLM2).

Decoding on the client:
```python
f = dmd.compute_hologram(positions)
state = np.unpackbits(f["bits"], count=f["shape"][0] * f["shape"][1]).reshape(f["shape"]).astype(bool)
```

## 5. Better algorithms (point 5)

### Literature
- **IFTA of Shih et al.** ([npj Quantum Information 7, 57 (2021)](https://www.nature.com/articles/s41534-021-00396-0);
  [thesis](https://uwspace.uwaterloo.ca/bitstream/handle/10012/15176/Shih_Chung-You..pdf?isAllowed=y&sequence=4)) is the
  algorithm used here; it reported more than an order of magnitude better accuracy than earlier algorithms and
  crosstalk of ~1e-4.
- **Double-pass DMD** ([Mahato & Islam, arXiv:2512.13882](https://arxiv.org/html/2512.13882), same group): keeps
  IFTA but adds secondary gratings that interfere destructively with the residual light at chosen neighbour sites and
  an image-plane aperture on a second region of the DMD, reaching ~1e-5 crosstalk. The server already has the
  matching `configure_secondary_grating` / `configure_double_pass_pupil` methods; optimizing the secondary-grating
  amplitude and phase in simulation is a hologram-side improvement that targets the crosstalk directly.
- **Direct binary search / simulated annealing** (flip single pixels and keep improvements; e.g.
  [direct binary search for beam shaping](https://www.osti.gov/servlets/purl/1477187),
  [simulated-annealing binary search](https://www.mdpi.com/2304-6732/9/8/581)): lower error than one-shot methods,
  but each step changes one pixel; with 4.1 million pixels this is far slower than IFTA unless restricted to a small region.
- **Gradient-based binary optimization** (e.g. [binary CGH optimization, Sci. Rep. 2022](https://doi.org/10.1038/s41598-022-06405-2)):
  relax the binary pattern to a continuous one, optimize a loss by gradient descent, and binarize. Natural with
  PyTorch autograd, and the loss can be the crosstalk at the ion sites directly.

### Prototype: gradient descent (`pySLM2-pytorch/benchmarks/gradient_prototype.py`)

Loss = `|| W (ifft2(A h) - P) ||^2 / || W P ||^2` inside the signal window (the same target IFTA enforces).
- *anneal*: `h = sigmoid(theta / T)`, T lowered from 1.0 to 0.02, Adam (lr 0.05), started from the ideal grating,
  thresholded at 0.5 at the end.
- *STE*: straight-through estimator, started from the IFTA-200 result.

| ions | method | time [s] | window loss | eff in window | fidelity | IX max | IX mean | non-uniformity |
|---|---|---|---|---|---|---|---|---|
| 1 | IFTA N=2000 | 1.67 | 1.15e-3 | 0.1191 | 0.99885 | 3.4e-5 | 4.3e-7 | - |
| 1 | anneal, 500 steps | 1.93 | 7.74e-4 | 0.1180 | 0.99923 | 1.4e-4 | 2.9e-7 | - |
| 1 | anneal, 2000 steps | 7.45 | 6.40e-4 | 0.1183 | 0.99936 | 3.1e-5 | 2.4e-7 | - |
| 1 | IFTA-200 + STE 200 | 1.08 | 1.92e-2 | 0.1127 | 0.98114 | 6.7e-5 | 7.2e-6 | - |
| 5 | IFTA N=2000 | 1.85 | 2.08e-3 | 0.0802 | 0.99793 | 1.8e-4 | 3.8e-6 | 0.023 |
| 5 | anneal, 500 steps | 1.79 | 2.02e-3 | 0.0789 | 0.99799 | 1.7e-4 | 3.7e-6 | 0.021 |
| 5 | anneal, 2000 steps | 7.43 | 2.03e-3 | 0.0781 | 0.99797 | 1.5e-4 | 3.7e-6 | 0.018 |
| 5 | IFTA-200 + STE 200 | 0.96 | 7.54e-2 | 0.0746 | 0.93022 | 1.8e-3 | 1.4e-4 | 0.060 |

Findings:
- The annealed gradient method **matches IFTA-2000 for 5 ions** in the same time (500 steps, 1.8 s): fidelity,
  IX and spot uniformity agree within the differences seen between implementations in 4.2; the power in the
  window is 1.6% lower.
- For 1 ion it gives **lower window loss, higher fidelity and lower mean crosstalk** (IX mean 2.9e-7 vs 4.3e-7),
  but the worst pixel (IX max) is 4x higher at 500 steps. At 2000 steps (7.5 s) IX max equals IFTA's.
- It loses ~1-3% of the power in the window (eff 0.1180 vs 0.1191; 0.0789 vs 0.0802).
- One gradient step costs 3.6-3.9 ms (forward + backward FFTs, not optimized) vs 0.84 ms per fused IFTA iteration.
- The straight-through refinement of an IFTA result made it worse with these settings (learning rate too large
  for a binary start); not pursued.

### Gradient method in pySLM2 (`method="gradient"`)

A self-contained explanation of the algorithm (DMD and holography background, derivation, implementation,
results): [`docs/gradient_hologram_algorithm.pdf`](gradient_hologram_algorithm.pdf) (LaTeX source next to it).

The prototype was developed into a library method. Full write-up with every measured variant:
[`pySLM2-pytorch/benchmarks/results/gradient_method.md`](https://github.com/QITI/pySLM2-pytorch/blob/master/benchmarks/results/gradient_method.md);
all tables: `gradient_study_report.md` in the same folder.

```python
dmd.calculate_dmd_state(input_profile, target, method="gradient", signal_window=window, N=500)  # s=1.3 default
```

What changed compared with the prototype:
- **Faster steps (3.7 -> 0.99 ms).** The loss depends on the hologram only through the field in the signal window,
  so its gradient is computed analytically on that small array and mapped back with one adjoint transform (no
  autograd). The window covers 65 of 1600 rows, so both transforms are one GEMM with the needed rows of the DFT matrix
  plus a 1D FFT of 65 rows. The Adam update and the next modulated profile are one fused GPU kernel, and the
  small window-loss kernels run as one CUDA graph. IFTA needs 0.84 ms per iteration.
- **Target scale s = 1.3.** The optimizer aims at 1.3 times the field of the grey-scale grating. A binary grating
  sends more light into the first order than a sinusoidal one, so this raises the efficiency and the fidelity.
  The best value grows with the number of spots (1 ion: 1.3, 5 ions: 1.45, 10 ions: 1.6); 1.3 is safe for all
  tested cases.
- **Worst-pixel term.** A 4th-order norm of the crosstalk (error after the best complex scale, as in the IX metric)
  is added to the squared error with weight 0.1. It lowers IX max by ~10x at a small cost in mean error.
- **Schedule.** Temperature 1 -> 0.003 and learning rate 0.15 -> 0.05 (geometric). The prototype's final temperature
  (0.02) left the pattern not binary enough; thresholding then increased the error 5x.

Results (best of 3 runs, wall time of `calculate_dmd_state`):

| ions | method | time [s] | eff in window | fidelity | IX max | IX mean | non-uniformity |
|---|---|---|---|---|---|---|---|
| 1 | IFTA N=2000 (TensorFlow) | 8.15 | 0.1192 | 0.99890 | 4.2e-5 | 4.2e-7 | - |
| 1 | IFTA N=2000 | 1.67 | 0.1191 | 0.99885 | 3.4e-5 | 4.3e-7 | - |
| 1 | IFTA N=2000, s=1.3 | 1.67 | 0.1241 | 0.99933 | 1.4e-5 | 2.5e-7 | - |
| 1 | gradient N=200 | 0.22 | 0.1472 | 0.99742 | 1.6e-5 | 9.7e-7 | - |
| 1 | gradient N=500 | 0.51 | 0.1447 | 0.99910 | 5.4e-6 | 3.4e-7 | - |
| 1 | gradient N=1000 | 1.01 | 0.1441 | 0.99934 | 2.7e-6 | 2.5e-7 | - |
| 5 | IFTA N=2000 (TensorFlow) | 8.18 | 0.0799 | 0.99796 | 1.4e-4 | 3.8e-6 | 0.014 |
| 5 | IFTA N=2000 | 1.67 | 0.0802 | 0.99793 | 1.8e-4 | 3.8e-6 | 0.023 |
| 5 | IFTA N=2000, s=1.3 | 1.66 | 0.0929 | 0.99868 | 9.6e-5 | 2.4e-6 | 0.014 |
| 5 | gradient N=200 | 0.22 | 0.1005 | 0.99862 | 4.1e-5 | 2.5e-6 | 0.010 |
| 5 | gradient N=500 | 0.52 | 0.1000 | 0.99891 | 1.9e-5 | 2.0e-6 | 0.011 |
| 10 | IFTA N=2000 (TensorFlow) | 8.26 | 0.0737 | 0.99639 | 1.3e-3 | 1.3e-5 | 0.080 |
| 10 | IFTA N=2000 | 1.68 | 0.0738 | 0.99638 | 1.2e-3 | 1.3e-5 | 0.076 |
| 10 | IFTA N=2000, s=1.3 | 1.67 | 0.0828 | 0.99766 | 5.3e-4 | 8.4e-6 | 0.045 |
| 10 | gradient N=200 | 0.23 | 0.0907 | 0.99704 | 1.1e-4 | 1.1e-5 | 0.033 |
| 10 | gradient N=500 | 0.52 | 0.0911 | 0.99773 | 8.8e-5 | 8.2e-6 | 0.024 |

Fewest gradient steps at which every metric (eff, fidelity, IX max, IX mean, non-uniformity) is at least as good as
IFTA-2000, and stays so for all larger tested N (100, 150, 200, 300, 500, 1000):

| ions | vs IFTA-2000, s = 1 (1.67 s) | vs IFTA-2000, s = 1.3 (1.67 s) | vs TensorFlow IFTA-2000 (8.2 s) |
|---|---|---|---|
| 1 | N = 500, 0.51 s (3.2x faster) | N = 1000, 1.01 s (1.7x) | N = 500 (16x) |
| 5 | N = 150, 0.17 s (9.6x) | N = 300, 0.33 s (5.1x) | N = 150 (47x) |
| 10 | N = 150, 0.18 s (9.5x) | N = 300, 0.33 s (5.1x) | N = 150 (47x) |

Caveats:
- The method is sensitive to float32 rounding: a 0.7% change of the learning rate moved the 1-ion, 200-step
  fidelity between 0.9951 and 0.9963. Against IFTA with s = 1.3, the 1-ion margins at N = 1000 in fidelity and IX
  mean are within that noise; IX max (5x lower) and efficiency (+16%) are clear gains.
- More than 500 steps does not help for 5 and 10 ions.
- It needs 436 MiB of extra GPU memory per frame (IFTA: 372 MiB). `calculate_dmd_states` computes the frames one
  after the other.
- Tried without benefit: Lion optimizer, Adam without momentum, a power penalty, a scaled starting grating,
  TF32/bf16 in the forward transform (kept float32).

## 6. Future plans
1. **Overlap computation and upload** (point 3c, not done yet): compute frame k+1 on the GPU while frame k is
   uploaded to the ALP board over USB. Needs the upload time measured on the real board first.
2. **Gradient method on the real setup**: the server accepts `method="gradient"` (N = 500, s = 1.3 by default;
   IFTA stays the default hologram method with N = 2000, s = 1). Next: measure the crosstalk of both methods on the
   ions/camera, and try `s = 1.3` for IFTA, which is a free improvement in simulation. An automatic choice of s from
   the number of spots would add 6-13% efficiency for 5-10 ions (Section 5).
3. **Secondary-grating optimization in simulation** (double-pass scheme of arXiv:2512.13882) using the same
   PyTorch tools.
4. **Disk cache** of holograms keyed by positions, waist, method parameters and aberration hash, so a server
   restart does not recompute (packed frames are 0.5 MB each).
5. Measure the full `prepare_ion_sequence` time split (compute / pack / upload) on the real DMD.

## 7. How to reproduce

On the GPU PC (Windows, server `.venv`), and the TensorFlow reference in WSL2 (`/home/qiti/.venvs/dmd-gpu`,
`LD_LIBRARY_PATH` must include the venv's `nvidia/*/lib` folders for TensorFlow to find the GPU):
```bash
# in pySLM2-pytorch/benchmarks
python ifta_study.py run --pyslm2-path <pySLM2 TF master>        --label "TF 2.21 (WSL)"     --out tf.npz
python ifta_study.py run --pyslm2-path <pySLM2-pytorch at e29f3f9> --label "PyTorch baseline"  --out torch_base.npz
python ifta_study.py run --pyslm2-path <pySLM2-pytorch master>     --label "PyTorch optimized" --out torch_opt.npz --batch
python ifta_study.py report tf.npz torch_base.npz torch_opt.npz > ifta_study_report.md
python gradient_prototype.py --pyslm2-path <pySLM2-pytorch master> --out grad.npz
python gradient_study.py run --pyslm2-path <pySLM2-pytorch master> --out grad_study.npz      # gradient vs IFTA
python gradient_study.py report grad_study.npz --tf tf.npz > gradient_study_report.md
python grad_sweep.py <repo> out.jsonl '[{"ions": 5, "steps": 200, "solver": "float", "scale": 1.3}]'  # variants
python compare_with_tensorflow.py ...   # earlier TF vs PyTorch comparison
```
Server-side checks: `test_dmd_server.py` against `dmd_server.py --simulation` (all tests pass).
