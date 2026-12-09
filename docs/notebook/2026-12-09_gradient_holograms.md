**202612 DMD server operation and optimization: gradient holograms**
*Bloodstone Lab Notebook 2026 → section 202612 (update of 2026-12-09)*
*This work was done with the help of Claude, an AI assistant.*

**In one sentence**
We built a second way to compute DMD holograms, the "gradient" method. In simulation it makes cleaner spots than
our IFTA default (up to 13× less stray light at the worst pixel, 21–25% more light in the target area) in a third
to a tenth of the time. The server can now use it, but IFTA stays the method we use by default.

---

**1. The wins, in numbers**

One hologram, 2560 × 1600 mirrors, RTX 5060 Ti, our standard test (15 µm spots, 50 µm apart). All numbers come
from the simulation.

| | IFTA, 2000 rounds (what we use) | Gradient, 500 steps (new) | Better by |
|---|---|---|---|
| Time | 1.7 s | 0.5 s | 3.2× faster |
| Worst stray-light pixel (IX max), 1 ion | 3.4e-5 | 5.4e-6 | 6× lower |
| Worst stray-light pixel, 5 ions | 1.8e-4 | 1.9e-5 | 9× lower |
| Worst stray-light pixel, 10 ions | 1.2e-3 | 8.8e-5 | 13× lower |
| Light landing in the target area, 1 / 5 / 10 ions | 11.9 / 8.0 / 7.4% | 14.5 / 10.0 / 9.1% | +21 / +25 / +23% |
| Beam-shape match (fidelity), 1 / 5 / 10 ions | 0.99885 / 0.99793 / 0.99638 | 0.99910 / 0.99891 / 0.99773 | better for all |
| Spot brightness unevenness, 5 / 10 ions | 2.3 / 7.6% | 1.1 / 2.4% | 2–3× more even |

**How fast it reaches today's quality.** We looked for the fewest gradient steps that are at least as good as IFTA
with 2000 rounds in every number above:

| Ions | Gradient steps needed | Time | vs IFTA (1.7 s) | vs the old TensorFlow IFTA (8.2 s) |
|---|---|---|---|---|
| 1 | 500 | 0.51 s | 3.2× faster | 16× faster |
| 5 | 150 | 0.17 s | 9.6× faster | 47× faster |
| 10 | 150 | 0.18 s | 9.5× faster | 47× faster |

**A free improvement for IFTA too.** While testing, we found that IFTA also gets better when it aims for 1.3× more
light than the grey-scale pattern gives (its `s` setting, normally 1). For 5 ions the worst pixel halves (1.8e-4 →
9.6e-5) and the target area gets 16% more light, at the same run time. The server can now pass `s` to IFTA as well.

---

**2. Trade-offs: which method to use when**

| Situation | Use | Why |
|---|---|---|
| Normal running, known-good results | **IFTA, N = 2000** (default) | Tested on the real setup; the reference |
| Lowest crosstalk at the neighbouring ions, more light | **Gradient, N = 500** | 6–13× lower worst pixel, ~20% more light (simulation) |
| Many new frames, time matters (e.g. long sequences, re-computing after an aberration update) | **Gradient, N = 150–300** | Same quality as IFTA-2000 for 5–10 ions in 0.17–0.33 s |
| A quick look, quality not important | "random" | 0.01–0.02 s |
| 10 or more ions | Gradient with `s = 1.5–1.6` | The best `s` grows with the number of spots |

What you give up with the gradient method:
- **Not yet checked on ions or the camera.** Everything above is simulation. IFTA has a track record (Shih et al.,
  and our own setup).
- **The 1-ion case needs more steps.** It needs 500 steps (0.5 s) to beat IFTA-2000, against 150 for 5 or 10 ions. If
  IFTA also uses `s = 1.3`, the gradient method needs 1000 steps (1.0 s) for 1 ion, and its fidelity and mean
  crosstalk are then only equal to IFTA's, within noise. It still has 5× lower worst-pixel crosstalk and 16% more
  light.
- **More steps don't help past 500** for 5 and 10 ions.
- **Sensitive to tiny rounding differences.** Changing the learning rate by 0.7% moved the 1-ion fidelity between
  0.9951 and 0.9963 (at 200 steps). IFTA is also affected, but less. Don't read too much into differences in the 4th
  digit.
- **The `s` setting matters.** If it is too high, quality drops sharply (1 ion: past ~1.4; 5 ions: past ~1.5). The
  default of 1.3 was safe in every case we tested.
- **Slightly more GPU memory:** 436 MB per frame, against 372 MB for IFTA. This doesn't matter on our 8 GB card.
- **One step costs a bit more than one IFTA round:** 0.99 ms against 0.84 ms. The method wins because it needs far
  fewer steps.

---

**3. What we changed**

- **pySLM2-pytorch:** new `method="gradient"` with tests. They pass on the GPU and CPU, in 32-bit and 64-bit. IFTA
  is unchanged.
- **DMD server:** `compute_hologram`, `prepare_ion_sequence` and `prepare_flut_sequence` accept
  `method="gradient"` (500 steps and `s = 1.3` by default) and an `s` value for IFTA. The cache now remembers `N`
  and `s`, so frames made with different settings are never mixed up. A misspelled method name now gives an error
  instead of quietly falling back to "random".
- Both repos are pushed, and the running server has the new version.

Example (ARTIQ side):
```python
self.dmd.prepare_flut_sequence(ion_positions_list=..., playback_order=..., method="gradient")          # N=500, s=1.3
self.dmd.prepare_flut_sequence(ion_positions_list=..., playback_order=..., method="ifta", N=2000)      # unchanged
self.dmd.prepare_flut_sequence(ion_positions_list=..., playback_order=..., method="ifta", s=1.3)      # IFTA, more light
```

---

**4. How the algorithms work**

**4.1 The problem both methods solve**
- The DMD's mirrors are either on or off. To shape a laser spot, we write a fine stripe pattern (a "grating") on the
  mirrors. The light that bends off the stripes (the "first order") goes to the ions. Shifting the stripes sets the
  phase of that light, and making them thinner or thicker sets its brightness.
- The perfect pattern would need grey mirrors (values between 0 and 1). Rounding it to on/off adds errors: stray
  light near the ions, which is crosstalk.
- Both methods look for an on/off pattern whose light in a "signal window" around the ions (2000 × 500 µm) matches
  the perfect grey pattern's light as closely as possible. Light outside the window is not controlled.
- How we score a pattern (all inside the window):
  - **Fidelity:** how well the beam shape matches (1 = perfect).
  - **IX max / IX mean:** stray-light intensity relative to the spot peak, at the worst pixel and on average.
  - **Light in window:** the share of the light that lands in the target area.
  - **Spot unevenness:** for several ions, how much the spot brightnesses differ.

**4.2 IFTA (what we use)**
- It's a guess-and-fix loop, repeated N times:
  1. Round the current pattern towards on/off. The rounding gets a little stricter each round, so by the last round
     every mirror is fully on or off.
  2. Compute the light it makes at the ions (one FFT).
  3. Inside the window, replace that light with the perfect light; outside, keep it.
  4. Go back to the mirrors (one FFT) and use the result as the next pattern.
- It never measures how wrong it is. It just keeps pulling the pattern towards the target. The strictness schedule
  is spread over all N rounds, so it can't be stopped early, and quality keeps improving up to about 2000 rounds.

**4.3 The gradient method (new)**
- **Make the problem smooth.** Each mirror gets a dial, theta. The mirror's "softness" is sigmoid(theta / T), a
  number between 0 and 1. When the temperature T is high, mirrors can be grey. As T falls, every mirror is pushed to
  fully on or fully off.
- **Write down exactly what "wrong" means** (the loss):
  - The squared difference between the light in the window and 1.3 times the perfect light (the target scale `s`).
  - Plus a "worst-pixel" term: an average of the stray light raised to the 4th power. Big errors count much more
    than small ones, so the method fights the worst pixel directly. That pixel is what sets the crosstalk at a
    neighbouring ion.
- **Step downhill.** The gradient tells every mirror's dial which way to turn to reduce the loss. We use the Adam
  optimizer. It remembers recent directions (momentum) and gives each mirror its own step size.
- **Cool down.** T falls from 1 to 0.003, and the step size from 0.15 to 0.05, over the N steps. At the end, mirrors
  with theta > 0 are on.
- **Start** from the perfect grey pattern.

**Why aim for 1.3× more light?** An on/off stripe pattern can send more light into the first order than a smooth
grey one (by up to 4/π ≈ 1.27× in amplitude). Asking for 1.3× lets the pattern use that headroom: more light at the
ions, and the fit also gets more accurate. If you ask for too much, the pattern can't deliver and quality drops.
The limit is higher for more spots: the best value is 1.3 for 1 ion, 1.45 for 5 and 1.6 for 10.

**Why is the worst-pixel term measured after a best overall brightness fit?** If we compare the light to the target
directly, the biggest "errors" are simply that the whole spot is a few percent too bright or too dim. Pushing on
those made things worse. Comparing after the best overall brightness and phase fit (the same way we measure
crosstalk) targets the real stray light. That lowered the worst pixel about 10×.

**4.4 Making it fast**
The first version (yesterday) used PyTorch's automatic gradients and took 3.7 ms per step. It's now 0.99 ms:
- **We worked the gradient out by hand.** The loss only depends on the light inside the window. Its gradient there is
  a short formula on a small array. One back-transform carries it to all 4 million mirrors. PyTorch's general
  machinery isn't needed.
- **We only compute the part of the picture we need.** The window covers 65 of the 1600 rows. Instead of a full 2D
  FFT, we compute just those 65 rows with one matrix multiplication, then a short FFT along each row. The
  back-transform does the same in reverse.
- **One custom GPU kernel per step.** The gradient for each mirror, the Adam update and the next pattern are
  computed in one pass over memory ("one trip to the fridge", as for IFTA yesterday).
- **The ~20 tiny calculations on the window array are replayed as one recorded GPU program** (a "CUDA graph"). Before
  this, the computer spent more time sending instructions to the GPU than the GPU spent working.
- **Lower-precision (TF32) maths for the back-transform only.** It only sets the direction of the step. The light
  itself is always computed at full precision.

| Version | ms per step |
|---|---|
| Prototype (automatic gradients, full FFTs) | 3.7 |
| Hand-written gradient, window-only transforms, one kernel | 1.38 |
| + TF32 back-transform | 1.23 |
| + no wasted bytes in the kernel | 1.17 |
| + recorded GPU program for the small part | **0.99** |
| IFTA round, for comparison | 0.84 |

Where the time goes now: the update kernel 0.49 ms (limited by memory speed, so it can't go much faster), the
forward transform 0.27 ms, the back-transform 0.15 ms, and everything else 0.06 ms.

**4.5 What we tried that didn't help**
- A lighter optimizer (Lion) and Adam without momentum: both were clearly worse.
- A penalty on the total light: no change in light in the window, and up to 3× worse worst pixel.
- Starting from a brighter pattern: less light in the window.
- Lower precision for the forward transform: 10% faster but no quality gain, so we kept full precision.
- Refining a finished IFTA pattern (yesterday): made it worse.

---

**5. Next steps**
- Compare IFTA and gradient holograms on the camera and on the ions (crosstalk at the neighbour sites).
- Try IFTA with `s = 1.3` on the real setup. It costs nothing.
- Choose `s` automatically from the number of spots (6–13% more light for 5–10 ions).
- Still open from yesterday: a disk cache, overlapping computation with upload, and timing a full upload.

**6. Where to find details**
- Results write-up: DMD-Server repo, `docs/hologram_computation.md`, Section 5
- Every test we ran, with numbers: pySLM2-pytorch repo, `benchmarks/results/gradient_method.md`, plus the raw logs in
  `benchmarks/results/grad_log/`
- All comparison tables: `benchmarks/results/gradient_study_report.md`
- Code: `pySLM2/_lib.py` (`_calculate_dmd_grating_gradient`) and `dmd_server.py`
- Printable version with diagrams: `docs/notebook/2026-12-09_gradient_holograms.tex`
