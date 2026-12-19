# DMD NDSP Server

An ARTIQ-compatible Network Device Support Protocol (NDSP) server for the Vialux DLP9000XUV Digital Micromirror Device. Designed for the Bloodstone trapped-ion quantum processor at the QITI lab, University of Waterloo.

This server runs on a Windows PC with GPU and USB access to the Vialux ALP 4.3 controller board. It exposes RPC methods for hologram computation, frame memory management, triggered sequence control, aberration calibration, and beam characterization — all accessible from ARTIQ experiments via the standard sipyco protocol.

---

## System Overview

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                                                                                     │
│   ┌───────────────────────────────────────────────────────────────────────────┐     │
│   │                         ARTIQ Host PC                                     │     │
│   │                                                                           │     │
│   │   ┌────────────────────────────────┐    ┌───────────────────────────┐     │     │
│   │   │       Experiment .py           │    │      device_db.py         │     │     │
│   │   │                                │    │                           │     │     │
│   │   │  def prepare(self):            │    │  device_db["dmd"] = {     │     │     │
│   │   │    self.dmd.prepare_flut_...() │    │    "type":"controller",   │     │     │
│   │   │                                │    │    "host":"192.168.1.X",  │     │     │
│   │   │  @kernel                       │    │    "port": 12345          │     │     │
│   │   │  def run(self):                │    │  }                        │     │     │
│   │   │    self.dmd_advance()          │    │                           │     │     │
│   │   └──────────┬─────────────────────┘    └───────────────────────────┘     │     │
│   │              │                                                            │     │
│   └──────────────┼────────────────────────────────────────────────────────────┘     │
│                  │                                                                  │
│        ┌─────────▼─────────────────────────────────────────────────┐                │
│        │                   Kasli FPGA (Zynq SoC)                   │                │
│        │                                                           │                │
│        │   @kernel dmd_advance():                                  │                │
│        │       self.DMD_TTL.pulse(1*us)  ──────────────────────┐   │                │
│        │       delay(180*us)  # 2xPictureTime + settle         │   │                │
│        │                                                       │   │                │
│        │   Optional: DMD_SYNCH input ◄────────────────────┐    │   │                │
│        └──────────────────────────────────────────────────┼────┼───┘                │
│                                                           │    │                    │
└───────────────────────────────────────────────────────────┼────┼────────────────────┘
                                                            │    │
                        BNC (Synch OUT)                     │    │  BNC (Trigger IN)
                                                            │    │
┌───────────────────────────────────────────────────────────┼────┼────────────────────┐
│                                                           │    │                    │
│   ┌───────────────────────────────────────────────────────┴────▼──────────────┐     │
│   │                     Vialux ALP 4.3 Board                                  │     │
│   │                                                                           │     │
│   │   Trigger IN ──► FPGA ──► DDR RAM ──► DLPC910 ──► DLP9000XUV              │     │
│   │                   │                                  (DMD chip)           │     │
│   │                   │         16,000+                   2560×1600           │     │
│   │                   │         binary                    micromirrors        │     │
│   │                   │         frames                    7.56 μm pitch       │     │
│   │                   │                                                       │     │
│   │   Synch OUT ◄─────┘   FLUT (reorder table, 4096 entries)                  │     │
│   │                                                                           │     │
│   └────────────────────────────────────────────────┬──────────────────────────┘     │
│                                                    │ USB 3.0                        │
│                                                    │                                │
│   ┌────────────────────────────────────────────────▼──────────────────────────┐     │
│   │                     GPU PC (Windows)                                      │     │
│   │                                                                           │     │
│   │   dmd_server.py                                                           │     │
│   │   ├── sipyco RPC (port 12345)                                             │     │
│   │   ├── pySLM2 (hologram engine)                                            │     │
│   │   ├── ALP4lib (hardware driver)                                           │     │
│   │   ├── PyTorch CUDA GPU (IFTA acceleration)                                │     │
│   │   └── HologramCache (avoid recomputation)                                 │     │
│   │                                                                           │     │
│   └───────────────────────────────────────────────────────────────────────────┘     │
│                                                                                     │
│   GPU PC also has: TCP/IP network ◄──── sipyco RPC ────► ARTIQ Host                 │
│                                                                                     │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Capability Map

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                          DMD Server Capabilities                                │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│  ┌─────────────────────┐  ┌─────────────────────┐  ┌─────────────────────────┐  │
│  │   ION ADDRESSING    │  │  CALIBRATION        │  │  CROSSTALK SUPPRESSION  │  │
│  │   (Primary)         │  │                     │  │                         │  │
│  │                     │  │  • Aberration maps  │  │  • Secondary grating    │  │
│  │  • IFTA holograms   │  │    (Φ₀, Φ₁, Φ₂)     │  │    (phase/amp scan)     │  │
│  │  • Random method    │  │  • Focal length cal │  │  • Double-pass pupil    │  │
│  │  • Multi-ion        │  │  • HDR imaging      │  │    (IP1 region control) │  │
│  │  • Beam waist ctrl  │  │  • Camera coord     │  │  • Scan sequences       │  │
│  │                     │  │                     │  │                         │  │
│  └─────────────────────┘  └─────────────────────┘  └─────────────────────────┘  │
│                                                                                 │
│  ┌─────────────────────┐  ┌─────────────────────┐  ┌─────────────────────────┐  │
│  │   SEQUENCE CONTROL  │  │  MEMORY & CACHE     │  │  DIAGNOSTICS            │  │
│  │                     │  │                     │  │                         │  │
│  │  • Upload sequence  │  │  • DDR: 16k frames  │  │  • Board temperature    │  │
│  │  • FLUT reordering  │  │  • Hologram cache   │  │  • Frame counter        │  │
│  │  • Slave mode arm   │  │    (hash-keyed)     │  │  • Memory status        │  │
│  │  • Synch OUT config │  │  • Auto-invalidate  │  │  • Mode reporting       │  │
│  │  • TTL triggering   │  │    on aberr change  │  │  • Device info          │  │
│  │                     │  │                     │  │                         │  │
│  └─────────────────────┘  └─────────────────────┘  └─────────────────────────┘  │
│                                                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## Physics and Theory

> **Primary reference:** S. Mahato and R. Islam, *"Achieving 10⁻⁵ level relative intensity
> crosstalk in optical holographic qubit addressing via a double-pass digital micromirror
> device,"* arXiv:2512.13882v1 (2025). Crosstalk figures and parameters below follow this
> paper. See `theory.md` for the full derivations.
>
> **Foundational reference:** C.-Y. Shih et al., *"Reprogrammable and high-precision
> holographic optical addressing of trapped ions for scalable quantum control,"* npj Quantum
> Information **7**, 57 (2021). This is the origin of the DMD Fourier-holography addressing
> method used here: the high-precision IFTA (>1 order of magnitude accuracy gain over prior
> algorithms), the ~10⁻⁴ (−40 dB) baseline crosstalk, *in-situ* aberration characterization
> using the trapped ions themselves as the wavefront sensor, and the DMD+AOM scheme for
> multi-frequency addressing. Everything below builds on that work.

### Why a DMD? — Fourier Holography for Individual Ion Addressing

A lens performs an optical Fourier transform between its front focal plane (Fourier Plane, FP) and back focal plane (Image Plane, IP). The DMD sits at the FP. The ions live at a plane conjugate to the IP.

```
                        FP (DMD)                        IP (ions)
                   ┌──────────────┐               ┌──────────────┐
  Collimated       │              │   Fourier     │              │
  369 nm beam  ──► │  Binary      │ ──lens────►   │  Focused     │
                   │  hologram    │   (f=250mm)   │  addressing  │
                   │              │               │  beam        |
                   └──────────────┘               └──────────────┘

  Spatial frequency pattern                    Spatial position
  (grating on DMD)                             (beam at ion location)
```

The relationship: each spatial frequency component on the DMD maps to a specific position at the image plane. By creating a carefully designed binary amplitude grating, we engineer the wavefront so the first diffraction order forms a tightly focused Gaussian beam at a chosen ion position.

**Why this matters:** Unlike a simple focused beam, holographic addressing allows aberration correction, beam shaping, and repositioning — all by reprogramming the DMD pattern, with no moving optics.

**Multi-frequency addressing (DMD zones + AOM).** For entangling gates (Mølmer–Sørensen)
each ion may need several frequency tones at once. Shih et al. (2021) pair the DMD with an
AOM: multiple RF tones split the input into angularly-separated, frequency-shifted copies,
each landing on a **different zone of the DMD** carrying its own hologram. Each optical
frequency becomes an independent addressing channel, and the lens superimposes the zone
outputs at the ion plane — enabling parallel single-qubit rotations and arbitrary spin–spin
coupling graphs, all reprogrammable in software. See `theory.md` §4.6.

---

### The Amplitude Grating — Phase and Amplitude from Binary Pixels

A DMD mirror can only be ON (+12°) or OFF (−12°). This is binary amplitude modulation. To achieve full phase AND amplitude control, we use a carrier grating:

```
  Grating function:
                    |F(k)|
  G(k) = η × ────────── × ½ × [ cos(x₀·k + Φ_out(k) − Φ_in(k)) + 1 ]
                   E_in(k)

  Where:
    • x₀ = λf / period      → sets beam position (first-order angle)
    • Φ_out(k)               → target beam phase
    • Φ_in(k)                → aberration correction (cancels in first order!)
    • |F(k)| / E_in(k)       → amplitude shaping
```

The inverse Fourier transform of this grating produces three diffraction orders:
- **m=0 (zeroth):** Undiffracted, carries residual aberration → blocked
- **m=+1 (first):** The target beam profile, **aberration-free** → used
- **m=−1 (negative first):** Complex conjugate, 2× aberration → blocked

**Significance:** This is why the hologram can compensate for arbitrary optical aberrations — the math guarantees the first-order beam is aberration-free as long as Φ_in is measured correctly.

---

### IFTA — Iterative Fourier Transform Algorithm

The continuous grating G(k) has values between 0 and 1, but DMD mirrors are binary. Binarization creates artifacts. IFTA iteratively minimizes these artifacts within a defined signal window:

```
  ┌─────────────────────────────────────────────────────────────────┐
  │                      IFTA Loop (N iterations)                   │
  │                                                                 │
  │   Start: unbinarized (ideal) hologram                           │
  │     │                                                           │
  │     ▼                                                           │
  │   BINARIZE at FP                                                │
  │   threshold: t = i/(2N), progressively sharper each iteration   │
  │     │                                                           │
  │     ▼                                                           │
  │   PROPAGATE to IP (FFT)                                         │
  │   Compare beam profile within signal window D                   │
  │     │                                                           │
  │     ▼                                                           │
  │   CORRECT within signal window                                  │
  │   Replace with ideal target (outside: leave as-is)              │
  │     │                                                           │
  │     ▼                                                           │
  │   PROPAGATE back to FP (IFFT) → next iteration                  │
  │                                                                 │
  │   Result: binary hologram with minimized artifacts in window    │
  └─────────────────────────────────────────────────────────────────┘
```

**Performance:**
- Random method (no iteration): IX ~ 10⁻³, computes in ~0.01–0.02 s on the GPU
- IFTA (2000 iterations): IX < 10⁻⁴ within signal window, 1.7 s on the GPU (RTX 5060 Ti, pySLM2-pytorch; was ~8 s with TensorFlow). See [Hologram computation performance](#hologram-computation-performance).

**Significance:** IFTA is what makes sub-10⁻⁴ intensity crosstalk possible. The `signal_window` parameter defines where beam quality is optimized — outside it, errors are uncontrolled (hence the need for the double-pass pupil for long-range suppression).

---

### Aberration Compensation — In-Situ Phase Map Extraction

Real optics introduce wavefront aberrations that create sidelobes raising crosstalk. The DMD itself is used to measure and correct these:

```
  MEASUREMENT:

  1. Turn on two patches on DMD (reference + scanning)

     DMD (FP):              Camera (IP):
     ┌────────────┐         ┌────────────┐
     │  □      □  │   →     │ ║║║║║║║║║║ │  (interference fringes)
     │ ref   scan │         │ ║║║║║║║║║║ │
     └────────────┘         └────────────┘

  2. Each patch → near-plane-wave at IP → they interfere
     I(x) = A₁² + A₂² + 2A₁A₂ cos((k₁−k₂)·x + φ₁−φ₂)

  3. Extract phase difference from fringe pattern
  4. Scan patch across grid → build 2D phase map

  CORRECTION:

  Maps obtained in stages:
    Φ₀: main aberration (input path) — typically 10–20π peak-to-peak
    Φ₁: first-order path            — typically 4π peak-to-peak
    Φ₂: second-pass (double-pass only)

  Encode (Bloodstone is always double pass): input_profile = exp(1j × (−Φ₀ − Φ₁ + Φ₂))
  (Φ₂ = 0 with a logged warning if it is not loaded). Every map is 1600 × 1960: the FP
  hologram region, DMD columns 0:1960.
  First-order beam emerges aberration-free (math guarantees cancellation).
  After compensation: residual < 0.2λ RMS (~50× improvement).
```

**In-situ refinement with the ions (Shih et al. 2021).** The camera-based fringe method only
sees aberrations up to the imaging plane — it is blind to the viewport and relay optics
between that plane and the ions. Shih et al. closed this gap by using **the trapped ions
themselves as the wavefront sensor**: a beam aimed at a target ion leaks onto its neighbor,
and that leakage is measured directly via the AC Stark shift / scattering rate on the
neighbor ion. Scanning the encoded aberration (and secondary-grating) parameters to minimize
that ion-measured leakage tunes the correction against the true end-to-end system, and is
what first reached the ~10⁻⁴ baseline. This is why the server keeps aberration maps and
secondary-grating parameters as reloadable state — the production calibration path is a
scan → measure-on-ion → update loop.

**Significance:** Without this, the beam has severe sidelobes. With it, diffraction-limited quality. Must be re-measured when optics are realigned or temperature drifts.

---

### Secondary Grating — Nearest-Neighbor Crosstalk Suppression

Even after IFTA, the nearest neighbor (at 4w) sees ~10⁻⁴ intensity (measured baseline
−42.6 dB). A secondary grating (a "multiplexed" Fourier hologram) creates destructive
interference at that location:

```
  E_total at neighbor = Ã₁·e^(iΦ₁) + Ã₂·e^(iΦ_s)   (paper notation: A_s, Φ_s)

  I = Ã₁² + Ã₂² + 2Ã₁Ã₂ cos(Φ₁ − Φ_s)

  When Φ₁ − Φ_s = π and Ã₁ ≈ Ã₂:  I_min = (Ã₁ − Ã₂)² → 0

  On DMD: secondary binary grating in a small window (m=2 × l=460 pixels,
          narrow along transverse, long along ion axis; random binarization)
  Optimize: scan Φ_s 0→4π (optimum 2.77π), then scan A_s (optimum 0.38).

  Result (paper): baseline −42.6 dB → −48 dB with one hologram (~5 dB, up to 10 dB).
  Multiplexing 6 holograms (±4w,±8w,±12w) → IX ≲ −50 dB (10⁻⁵) at all sites.
```

**Significance:** Approaches the inter-ion scattering limit (~10⁻⁵). Can target any
neighbor. Up to ~6 secondary holograms have been demonstrated; performance degrades beyond
~8 (auxiliary-beam overlap and loss of primary Fourier components).

---

### Double-Pass Pupil — Long-Range Crosstalk Suppression

Beyond the signal window, intensity saturates at a residual floor (~10⁻⁴) that accumulates
across many qubits. A programmable **reflective square pupil** at the intermediate image
plane (IP1) clips the far tail. The same DMD is reused: FP1 region = hologram, IP1 region =
pupil ("double pass" = two interactions with different regions of one reflective DMD).

```
  DMD split (paper): FP1 = cols 0–2060 (1600×2060 px) | IP1 = cols 2060–2560 (1600×500 px)
                     (IFTA hologram lives in 0–1960 with a ~100 px guard region up to 2060)

  Light path:
    fiber(370nm)→L1(waist 10mm)→AS1→DMD FP1→L2(f)→retro→DMD IP1[square pupil]
    →D-mirror→AS2(FP2, blocks 2nd-pass orders)→relay 250+150mm (demag 0.6)→IP2

  Effective aperture d' (distance where IX < −50 dB) saturates at ≈14w' as pupil shrinks.
  Result: IX < −50 dB beyond ~14w' ; approaches −60 dB (10⁻⁶) beyond ~30w' (noise floor).
```

**Caveat (from the paper):** introducing the intermediate image plane raises near-field
crosstalk by ~6 dB at 4w (small IP1 waist ≈2 DMD pixels; hard to block DMD diffraction orders
through AS2; scattering and non-planar ON mirrors add aberration). The secondary holograms
still cancel this extra near-field crosstalk, so the combined scheme holds IX ≤ −50 dB across
the full field.

**Significance:** For a 30-ion chain, reduces cumulative error from ~3% to ~0.03% (100× lower
IX). The demonstration is optical (characterized to IP2); relaying to ions and using them for
fine-tuning is future work.

**How the server builds every frame (Bloodstone optics are always double pass).** There is
no single-pass mode. `compute_hologram`, `prepare_ion_sequence` and `prepare_flut_sequence`
all take the same path:

1. The hologram is computed on a **1600 × 1960 pySLM2 model of the FP region** (369 nm,
   f = 250 mm, carrier period 4, θ = −π/4, negative first order, 7.56 µm pitch;
   `pySLM2.DLP9000_FP` if the installed pySLM2 has it, otherwise the same geometry built from
   `pySLM2.DMD`). The signal window of `ifta` / `gradient` is centred on this model's
   first-order origin.
2. The input profile is `exp(1j × (−Φ₀ − Φ₁ + Φ₂))`, with all three maps (1600, 1960).
   `load_aberration_maps` / `set_aberration_maps` refuse any other shape with a `ValueError`.
   Without Φ₂ the server uses Φ₂ = 0 and logs a warning.
3. A configured secondary grating is added inside the FP region (its window must lie in
   rows 0:1600, columns 0:1960), with the same input phase.
4. The FP hologram goes into **columns 0:1960** of a 1600 × 2560 frame. Columns 1960:2560
   (guard band and IP1) are OFF, except the IP1 pupil (columns 2060:2560) when it is set with
   `configure_double_pass_pupil`.

**Maps at startup.** When the server starts it loads Φ₀, Φ₁ and Φ₂ from
`C:\Users\qiti\Desktop\DMD\aberration_maps` (`Phi0_V0_unaltered_phase_FP_rad.npy`, `phi_first_FP_rad.npy`,
`Phi2_PostTightening_Exclude_Ghosts_H650_V1_FP_rad.npy`). Use `--aberration-dir DIR` (or the environment variable
`DMD_ABERRATION_DIR`) for another folder, or `--no-default-maps` to start without maps. If a file is missing or
has the wrong shape, the error is logged and the server still starts; holograms then fail until
`load_aberration_maps` is called. ARTIQ may still call `load_aberration_maps` to replace the maps.

The `double_pass` argument of `compute_hologram` is kept only so old calls still work; it
defaults to `True` and `double_pass=False` is ignored with a warning. OFF frames
(`(None, None)`) and `display_static` frames are full 1600 × 2560 frames; `display_static`,
`upload_single` and `upload_sequence` show frames as given and refuse other shapes.

---

### HDR Imaging — Measuring Across 6 Orders of Magnitude

Single exposure: ~10³ dynamic range. To verify IX = 10⁻⁶, combine multiple exposures:

```
  120 μs → 1.2 ms → 12 ms → 120 ms → 1.2 s → 12 s
  (peak)   (mid)    (faint)  (tail)   (far)   (floor)

  Background-subtracted and stitched → profile spanning 10⁰ to 10⁻⁶.
```

**Significance:** The primary diagnostic for verifying hologram quality meets targets.

---

### Why It All Matters — MCMR Fidelity Summary

```
  ┌──────────────────────────────────────────────────────────────────────┐
  │  Method                     │  IX        │  P_AQM     │  Fidelity   │
  ├─────────────────────────────┼────────────┼────────────┼─────────────┤
  │  IFTA alone (baseline)      │ −42.6 dB   │  < 4×10⁻³  │  99.6%      │
  │  + secondary (single)       │  −48 dB    │  ~ 1×10⁻³  │  99.9%      │
  │  + secondary (multiplexed)  │ ≲ 10⁻⁵     │  ~ 1×10⁻³  │  99.9%      │
  │  + double-pass pupil        │ <10⁻⁶ far  │ scatt-lim  │  >99.99%    │
  │  Fundamental limit          │  ~ 10⁻⁵    │  ~ 2×10⁻⁵  │  99.998%    │
  └─────────────────────────────┴────────────┴────────────┴─────────────┘

  Surface code threshold: P_AQM < 0.57%  ← all methods meet this.
  Bloodstone target:      P_AQM < 0.1%   ← requires secondary grating.
```

---

## Data Flow: Experiment Lifecycle

```
┌────────────────────────────────────────────────────────────────────────────┐
│                         EXPERIMENT LIFECYCLE                               │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│  ┌─── STARTUP (once per session) ────────────────────────────────────┐     │
│  │                                                                   │     │
│  │  self.dmd.load_aberration_maps(phi0_path, phi1_path, phi2_path)   │     │
│  │       │                                                           │     │
│  │       ▼                                                           │     │
│  │  Server loads 1600x1960 .npy maps, builds -phi0-phi1+phi2, hash   │     │
│  │                                                                   │     │
│  └───────────────────────────────────────────────────────────────────┘     │
│                             │                                              │
│                             ▼                                              │
│  ┌─── PREPARE (per experiment, host-side Python) ────────────────────┐     │
│  │                                                                   │     │
│  │  self.dmd.prepare_flut_sequence(                                  │     │
│  │      ion_positions_list = [[(5e-6,0)], [(12e-6,0)], [(0,0)]],     │     │
│  │      playback_order = [0, 1, 0, 2, 1, 0, ...],                    │     │
│  │      beam_waist = 1e-6,                                           │     │
│  │      method = "ifta"                                              │     │
│  │  )                                                                │     │
│  │       │                                                           │     │
│  │       ▼                                                           │     │
│  │  ┌──────────────────────────────────────────────────────────┐     │     │
│  │  │  For each unique position:                               │     │     │
│  │  │    Cache hit? → use cached hologram                      │     │     │
│  │  │    Cache miss? → compute_hologram() [GPU, 1.7s IFTA]     │     │     │
│  │  │                                                          │     │     │
│  │  │  Upload all unique frames to DDR RAM [USB, ~10ms/frame]  │     │     │
│  │  │  Program FLUT with playback_order [USB, ~1ms]            │     │     │
│  │  │  Arm slave mode [USB, ~1ms]                              │     │     │
│  │  └──────────────────────────────────────────────────────────┘     │     │
│  │                                                                   │     │
│  │  Returns: {n_unique_frames: 3, flut_entries: 6, prep_time: 20s}   │     │
│  │                                                                   │     │
│  └───────────────────────────────────────────────────────────────────┘     │
│                             │                                              │
│                             ▼                                              │
│  ┌─── RUN (real-time, @kernel on Kasli FPGA) ────────────────────────┐     │
│  │                                                                   │     │
│  │  ┌─── Per-shot loop (repeats at ~3 ms/shot) ──────────────────┐   │     │
│  │  │                                                            │   │     │
│  │  │  ┌─────────┐  ┌─────────┐  ┌──────────┐  ┌────────────┐    │   │     │
│  │  │  │ Cooling │  │  Prep   │  │   DMD    │  │ Detection  │    │   │     │
│  │  │  │  ~1 ms  │→ │ ~100 μs │→ │ ~180 μs  │→ │  ~20 μs    │    │   │     │
│  │  │  └─────────┘  └─────────┘  └────┬─────┘  └────────────┘    │   │     │
│  │  │                                  │                         │   │     │
│  │  │                    DMD_TTL.pulse(1*us)                     │   │     │
│  │  │                    delay(180*us)  # 2xPictureTime+settle   │   │     │
│  │  │                         │                                  │   │     │
│  │  │         ┌───────────────▼──────────────────────┐           │   │     │
│  │  │         │  Vialux hardware (no PC involved):   │           │   │     │
│  │  │         │  1. FPGA reads FLUT[counter]         │           │   │     │
│  │  │         │  2. Frame transition 1–2×PictureTime │           │   │     │
│  │  │         │     (~77–154 μs after the edge)      │           │   │     │
│  │  │         │  3. Mirrors settle (~10-20 μs)       │           │   │     │
│  │  │         │  4. Counter += 1                     │           │   │     │
│  │  │         │  5. Synch OUT pulse (optional)       │           │   │     │
│  │  │         └──────────────────────────────────────┘           │   │     │
│  │  │                                                            │   │     │
│  │  └────────────────────────────────────────────────────────────┘   │     │
│  │                                                                   │     │
│  │  No PC communication during this phase. Fully deterministic.      │     │
│  │                                                                   │     │
│  └───────────────────────────────────────────────────────────────────┘     │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## FLUT Sequencing Model

```
                    UNIQUE FRAMES IN DDR
                    ━━━━━━━━━━━━━━━━━━━━
                    Frame 0: hologram(ion 5)
                    Frame 1: hologram(ion 12)
                    Frame 2: hologram(ion 0)


        FLUT (programmed before experiment)
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        Entry 0 → Frame 0 (ion 5)      ◄── Trigger 1 displays this
        Entry 1 → Frame 1 (ion 12)     ◄── Trigger 2 displays this
        Entry 2 → Frame 0 (ion 5)      ◄── Trigger 3 displays this
        Entry 3 → Frame 2 (ion 0)      ◄── Trigger 4 displays this
        Entry 4 → Frame 1 (ion 12)     ◄── Trigger 5 displays this
        Entry 5 → Frame 0 (ion 5)      ◄── Trigger 6 displays this
        ...
        (up to 4096 entries, wraps around)


        KERNEL (fires triggers blindly)
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        Shot 1: dmd_advance() → Trigger 1 → FLUT[0] → Frame 0 → ion 5
        Shot 2: dmd_advance() → Trigger 2 → FLUT[1] → Frame 1 → ion 12
        Shot 3: dmd_advance() → Trigger 3 → FLUT[2] → Frame 0 → ion 5
        Shot 4: dmd_advance() → Trigger 4 → FLUT[3] → Frame 2 → ion 0
        ...

        ┌─────────────────────────────────────────────────────────┐
        │  KEY POINT: The kernel does NOT know which ion it's     │
        │  addressing. It just fires triggers. The FLUT was       │
        │  programmed by prepare() to match the shot order.       │
        └─────────────────────────────────────────────────────────┘
```

---

## Hologram Computation Pipeline

```
    User specifies:                      Server computes:
    ━━━━━━━━━━━━━━━                      ━━━━━━━━━━━━━━━━

    Ion position (x, y)                  Output profile (HermiteGaussian)
         │                                    │
         │                                    ▼
    Beam waist (w)                       Composite profile (sum for multi-ion)
         │                                    │
         │                                    ▼
    Aberration maps ──────────────────►  Input profile = exp(1j * aberration)
    (−Φ₀ − Φ₁ + Φ₂, 1600×1960 FP maps)        │
         │                                    │
         │                                    ▼
    Method: "ifta", "gradient", "random" ┌─────────────────────────────────┐
         │                               │  pySLM2 FP model (1600 × 1960)  │
         │                               │  .calculate_dmd_state(          │
         │                               │      input_profile,             │
         └──────────────────────────────►│      output_profile,            │
                                         │      method, N, signal_window   │
                                         │  )                              │
                                         └──────────────┬──────────────────┘
                                                        │
                                                        ▼
                                         FP state bool[1600 × 1960]
                                         → columns 0:1960 of bool[1600 × 2560]
                                           (+ IP1 pupil if configured)
                                                        │
                                    ┌───────────────────┼───────────────────┐
                                    │                   │                   │
                                    ▼                   ▼                   ▼
                              Store in cache     Upload to DDR       Return to caller
                              (in memory)        (ALP SeqPut)        (packed 8 mirrors/byte)
```

- **Cache:** in memory only (lost when the server restarts), keyed by positions, beam waist, method,
  `N` and `s` (IFTA, gradient) or `r` (random) and the aberration hash. The hash covers the combined
  phase −Φ₀ − Φ₁ + Φ₂ and the double-pass / FP-geometry convention; loading maps, changing the
  pupil or the secondary grating clears the cache.
- **Returned frames** are packed: `{"shape": [1600, 2560], "bits": uint8 array}` (`numpy.packbits`, row-major).
  sipyco sends numpy arrays as base64, so one frame is ~0.68 MB (0.008 s) instead of a ~4M-element list (9.9 s).
  Decode with `np.unpackbits(f["bits"], count=1600*2560).reshape(f["shape"]).astype(bool)`.
  `upload_single`, `upload_sequence` and `display_static` accept packed frames.

## Hologram computation performance

pySLM2 was ported from TensorFlow to PyTorch ([QITI/pySLM2-pytorch](https://github.com/QITI/pySLM2-pytorch)) because
TensorFlow has no GPU support on native Windows after 2.10, and the server must run on Windows for the ALP DLL.
The IFTA loop was then optimized with a fused GPU kernel. Measured on the GPU PC (RTX 5060 Ti), one 2560×1600 frame:

| | TensorFlow 2.21 (WSL2) | PyTorch, unoptimized | **PyTorch, current** |
|---|---|---|---|
| IFTA, N = 2000 (server default) | 7.9 s | 5.0 s | **1.7 s** |
| IFTA, N = 200 | 0.77 s | 0.51 s | **0.18 s** |
| random (1 / 10 ions) | 0.05 / 0.23 s | 0.011 / 0.018 s | 0.011 / 0.020 s |

The quality is the same for all three (1, 5 and 10 ions). It improves up to N = 2000 for 1 and 5 ions, so N = 2000
stays the default; at N = 500 (0.43 s) the worst-case crosstalk in the window is 1.4–3× higher. Batching several frames
into one GPU call does not help on this GPU.

pySLM2 now also has a gradient-descent method (`method="gradient"`). It reaches the quality of IFTA N = 2000 in
0.17 s for 5 and 10 ions and 0.51 s for 1 ion, and at N = 500 (0.52 s) it has 6–13× lower worst-case crosstalk and
21–25% more power in the signal window. The server accepts `method="gradient"` (default N = 500, s = 1.3) in
`compute_hologram`, `prepare_ion_sequence` and `prepare_flut_sequence`; IFTA stays as it was (N = 2000, s = 1)
and `s` can now also be passed for IFTA. The full
study (method, metrics, all tables, gradient method, future plans) is in
[`docs/hologram_computation.md`](docs/hologram_computation.md).

### Unified ion-addressing solvers: `v2_fast` and `v2_deep`

The server also accepts `method="v2_fast"` and `method="v2_deep"`, the unified solvers of pySLM2 (spot-phase
optimization, an ion-site loss that keeps the non-addressed ions dark, fp16 GPU annealing and mirror-flip
refinement). They give the lowest crosstalk of all methods: on the measured Bloodstone wavefront (9-ion chain),
the median worst-case crosstalk C_max on `3_of_9` / `5_of_9` is 8.4e-7 / 1.0e-6 for `v2_fast` (1.45 s) and
4.2e-7 / 4.0e-7 for `v2_deep` (2.5 s), against 8.4e-6 / 2.4e-5 for IFTA N = 2000. Use `v2_deep` for holograms
prepared before a run and `v2_fast` when frames are recomputed during a run. Details, all methods and the
reasoning are in [`docs/unified_dmd_holography_monograph.pdf`](docs/unified_dmd_holography_monograph.pdf)
(Section 16) and in the docstring of `pySLM2.DMD.calculate_dmd_state`.

**Faster variants: `v2_fast_graph` and `v2_deep_graph`.** The same solvers with a faster GPU loop (pySLM2
`precision="fp16_graph"`: the whole annealing step runs as one CUDA graph, with a custom update kernel that moves
fewer bytes). In simulation on the lab PC (server in-process, measured maps, 9-ion chain) a hologram takes about
1.2 s / 2.0 s instead of 1.5 s / 2.5 s. `v2_fast` and `v2_deep` are unchanged (bit-identical frames). The `_graph`
frames are deterministic but not bit-identical to them. Over seeds 0-4 on 1, 2, 3 and 5 of 9 addressed ions, their
median C_max is within the seed scatter of the original methods, with one exception: `v2_fast_graph` on `3_of_9`
has a median of 7.4e-7 against 5.8e-7 over 15 seeds (the interquartile ranges overlap). The first `_graph`
call after a start compiles the kernel once (about 0.5 s). Not yet tested on hardware. Data:
`pySLM2-pytorch/benchmarks/results/gpu_headroom/`.

**Fastest variants: `v2_fast_active` and `v2_deep_active`.** The same solvers with an active-set loop (pySLM2
`precision="fp16_active"`). Most mirrors saturate early in the anneal and then no longer change the field, so the
loop freezes them at their binary value and keeps working only on the undecided ones; the schedule, the loss and
the update rule are unchanged. In simulation on the lab PC (server in-process, measured maps, 9-ion chain) a
hologram takes 0.35-0.48 s (`v2_fast_active`) and 0.53-0.68 s (`v2_deep_active`), against about 1.2 s / 2.0 s for
the `_graph` variants. All other methods are unchanged (bit-identical frames). The `_active` frames are
deterministic but not bit-identical to the others. Quality against the `_graph` variants, median C_max over
seeds: on 2 and 5 of 9 addressed ions the medians agree within about 5 % for `v2_fast` and within 15 % for `v2_deep`
(5 seeds); on `3_of_9` the `_active` median is higher, 8.7e-7 against 7.4e-7 for `v2_fast` and 4.0e-7 against
3.6e-7 for `v2_deep` (15 seeds, interquartile ranges overlap); on `1_of_9` it is 4.2e-8 against 4.3e-8 and 2.8e-8
against 2.4e-8 (15 seeds). Uniformity and addressed power are unchanged. So expect equal quality on most cases
and possibly a 10-20 % higher C_max on some; use `v2_deep_active` when quality matters most (it is still faster
than `v2_fast`). The first `_active` call for a new geometry adds about 0.1 s of set-up. Not yet tested on
hardware. Data and method: `pySLM2-pytorch/benchmarks/results/gpu_headroom/active_set_report.md`.

**Ion positions.** Positions are `(x, y)` in meters at the pySLM2 image plane, in the ion-chain frame: the
**first coordinate `x` is along the ion chain**, which the lab calls the **Y** axis (lab labels: Z = propagation,
Y = ion chain, X = the rest; because of a 90° fold mirror, Y is gravity along the DMD and relay boards but not at
the ions). Send a chain as `[(x_i, 0.0), ...]`, never `[(0.0, y_i), ...]`. The server builds the target as
`HermiteGaussian(-x, -y).rotate(-π/4)` (the lab convention, also used by pySLM2's ion solvers). In simulation this
puts the chain perpendicular to the line from the zeroth to the first diffraction order, as the optics require
(confirmed with Faizan Samad, 2026-12-14); `(0.0, y)` positions would land parallel to it. Note that pySLM2's
`.rotate(-π/4)` turns spots 45° anticlockwise. **Not yet checked on hardware:** which end of the chain is `+x`. A
sign error would address ion N−1−i instead of ion i; check by displaying single spots at `(+50e-6, 0.0)` and
`(-50e-6, 0.0)` and noting which way each moves on the camera.

These methods also need the positions of the ions that must stay dark, so give every ion site of the chain once:

```python
dmd.set_ion_sites([((i - 4) * 67.4e-6, 0.0) for i in range(9)])    # all sites, same coordinates as positions
frame = dmd.compute_hologram([(-67.4e-6, 0.0), (0.0, 0.0)], beam_waist=16.85e-6, method="v2_deep")
dmd.prepare_flut_sequence(frames, order, beam_waist=16.85e-6, method="v2_fast")
```

Every position must be one of the sites (within 0.1 beam waist), and at least one site must stay dark. Leave
`N` and `s` at None to use the tested defaults. Changing the sites drops the cached v2 frames. They need a CUDA GPU.
On the server (double pass, 1600 x 1960 FP-region model) a `v2_fast` hologram takes about 1.5 s and a `v2_deep`
hologram about 2.5 s in simulation; the first call after start adds about 1 s of one-time GPU setup.

---

## Crosstalk Suppression Modes

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                                                                              │
│   MODE 1: IFTA ONLY (baseline)                                               │
│   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━                                               │
│                                                                              │
│   DMD state: [═══════════════ primary IFTA grating ═══════════════════]      │
│              ◄──────────── 2560 pixels ────────────────────────────────►     │
│                                                                              │
│   Result: IX < 10⁻⁴ within signal window                                     │
│                                                                              │
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   MODE 2: IFTA + SECONDARY GRATING (nearest-neighbor suppression)            │
│   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━           │
│                                                                              │
│   DMD state: [══════ primary grating ══════[SG]══════════════════════]       │
│                                             ↑                                │
│                                    secondary grating                         │
│                                    (m=2 × l=460 pixel window)                │
│                                    phase Φ_s: 0→4π (optimum 2.77π)           │
│                                    amplitude A_s: 0→1 (optimum 0.38)         │
│                                                                              │
│   Result: −42.6 dB → −48 dB (single, ~5 dB); multiplexed ≲ −50 dB (10⁻⁵)    │
│                                                                              │
│   Server methods:                                                            │
│     configure_secondary_grating(phase, amplitude, position_offset)           │
│     scan_secondary_grating(phase_steps=20)                                   │
│                                                                              │
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   MODE 3: DOUBLE PASS (long-range suppression)                               │
│   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━                              │
│                                                                              │
│   DMD regions (paper):                                                       │
│   ◄──── FP1 (cols 0–2060, 1600×2060) ────►◄── IP1 (cols 2060–2560, ×500) ─►  │
│   [══ IFTA hologram (0–1960) + guard ════]  [███ reflective SQUARE pupil ██] │
│                                                     ↑                        │
│                                           center, size d (tunable)           │
│                                                                              │
│   Light path: FP1 → retro-reflector → IP1 (square pupil clips tails)         │
│               → AS2 (FP2) → relay 250+150mm (demag 0.6) → IP2                │
│                                                                              │
│   Result: IX < −50 dB beyond ~14w' ; → −60 dB (10⁻⁶) beyond ~30w'           │
│                                                                              │
│   Server methods:                                                            │
│     configure_double_pass_pupil(center_row, center_col, radius)              │
│     compute_hologram(...)  (always double pass; hologram in cols 0–1960)     │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## Timing Diagram: One Shot Cycle

```
Time ──────────────────────────────────────────────────────────────────────────►

Kasli kernel:
 ┌──────────┐ ┌────────┐ ┌──┐          ┌────────────┐ ┌──────────────┐
 │  Cooling │ │  Pump  │ │  │ (delay)  │ AOM gate   │ │  Detection   │
 │  1 ms    │ │ 10 μs  │ │T │ ~180 μs  │  1–500 μs  │ │  ~20 μs      │
 └──────────┘ └────────┘ └──┘          └────────────┘ └──────────────┘
                          ↑ TTL pulse
                          │
DMD hardware:            ┌────────────────────────────┐
                         │ frame transition            │
                         │ 1–2 × PictureTime (77–154μs)│
                         │ + mirror settle ~20 μs      │
                         └────────────────────────────┘
                                            ↑
                                     Beam stable here
                                     AOM gates ON

AOM (addressing laser):
 OFF ────────────────────────────────┌──────┐──────────────── OFF
                                     │  ON  │
                                     └──────┘
                                 (only after mirrors stable)

 ◄────────── ~1.2 ms ──────────────►◄──── ~0.5 ms ────►◄── ~1 ms ──►
              state prep                  addressing         readout
```

---

## Trigger Latency & Jitter

The DMD does **not** switch instantly on the trigger edge. Per the ALP-4.3 API, the
frame transition happens **between `1×PictureTime + SynchDelay` and `2×PictureTime +
SynchDelay` after the trigger edge**.

**Why:** the DMD displays frames on an internal frame clock of period `PictureTime`
(floor ≈ the 77 µs minimum picture time). Your TTL trigger is *asynchronous* to that
clock and the swap only happens at an internal frame boundary, with a one-frame
pipeline. So the delay is a **one-frame pipeline latency plus up to one full
`PictureTime` of jitter**, depending on where the edge lands relative to the clock.
`SynchDelay` is a small programmable offset (usually 0).

```
internal frame clock: |---PictureTime---|---PictureTime---|---PictureTime---|
edge just BEFORE a boundary:  new frame up ≈ 1×PictureTime later   (best case)
edge just AFTER  a boundary:  new frame up ≈ 2×PictureTime later   (worst case)
                              ⇒ up to ~1×PictureTime shot-to-shot jitter
```

**At the minimum PictureTime (~77 µs):**

| | after trigger edge |
|---|---|
| Best case | ~77 µs |
| Worst case | ~154 µs |
| + mirror settle | ~20 µs |
| **Safe wait before AOM ON** | **≈ 2×PictureTime + settle ≈ 180 µs** (use ~200 µs for margin) |

**Consequences**
- Gate the addressing AOM only after `≈ 180–200 µs`, **not** 100 µs — 100 µs covers
  only the best/typical case and can illuminate the ions during a mid-transition state
  on late-phase triggers.
- There is inherent **~77 µs shot-to-shot jitter** in when the beam appears. To remove
  it, don't wait a fixed delay — wait for the **SYNCH OUT** pulse that marks the new
  frame going live (wire Vialux SYNCH OUT → a Kasli TTL input; see the
  `dmd_advance_verified()` stub and `configure_synch_output()`).
- The FLUT works identically here (it just changes *which* frame the transition lands
  on); the latency/jitter is the same.

---

## Installation

### Prerequisites

- Windows 10/11 (required for the Vialux ALP DLL)
- Python 3.10 or newer (PyTorch constraint)
- NVIDIA GPU with CUDA (optional, for IFTA acceleration; runs on the CPU otherwise)
- Vialux ALP 4.3 SDK installed (provides `alp4395.dll`)
- USB 3.0 connection to the Vialux V-9001 module

### Dependency map

| Package | Source | Notes |
|---------|--------|-------|
| `numpy` | PyPI | core |
| `sipyco` | [M-Labs git](https://git.m-labs.hk/M-Labs/sipyco.git) | ARTIQ RPC transport (`simple_server_loop`) |
| `ALP4lib` | PyPI / [GitHub](https://github.com/wavefrontshaping/ALP4lib) | Vialux driver; needs `alp4395.dll` at runtime |
| `pySLM2` | [GitHub (QITI/pySLM2-pytorch)](https://github.com/QITI/pySLM2-pytorch) | hologram engine (PyTorch port of [QITI/pySLM2](https://github.com/QITI/pySLM2)); pulls in `scipy`, `matplotlib`, `torch` |
| `torch` | [PyTorch index](https://download.pytorch.org/whl/cu132) | GPU backend; use the CUDA build (`requirements.txt` selects CUDA 13.2) |
| `PySpin` | Teledyne FLIR SDK | **optional** (camera/HDR); not on PyPI — install manually |

The server itself only imports `numpy`, `sipyco`, `ALP4`, and `pySLM2`; `scipy`,
`matplotlib`, and `torch` arrive as pySLM2's own dependencies.

> **Why PyTorch?** The original pySLM2 uses TensorFlow, which has no GPU support on
> native Windows after version 2.10, and 2.10 has no kernels for current GPUs such as
> the RTX 5060 Ti. The server must run on Windows because of the Vialux ALP DLL, so
> pySLM2 was ported to PyTorch, which supports CUDA natively on Windows. Details and a
> TensorFlow comparison are in the [pySLM2-pytorch README](https://github.com/QITI/pySLM2-pytorch).
> The migration and the hologram speed-up study (iterations, fused IFTA, batching, frame
> compression, algorithm search, all measured results) are documented in
> [`docs/hologram_computation.md`](docs/hologram_computation.md).

### Option A — pip + virtualenv (recommended)

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate     Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt        # core + ALP4lib + torch (CUDA) + pySLM2-pytorch (from GitHub)
pip install -e .                        # install this server (adds the `dmd-server` command)
```

### Option B — conda

```bash
conda env create -f environment.yml
conda activate dmd-server
```

### Option C — editable local clones

If `pySLM2-pytorch` and `ALP4lib` are already checked out next to this repo:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu132   # CUDA build first
pip install -e ../pySLM2-pytorch -e ../ALP4lib
pip install -e .
```

### Optional components

```bash
# GPU IFTA acceleration comes from the CUDA build of torch installed by requirements.txt.
# Check it with:  python -c "import torch; print(torch.cuda.is_available())"

# FLIR camera / HDR imaging — PySpin is NOT on PyPI:
#   download the Spinnaker SDK + matching wheel from Teledyne FLIR, then:
pip install spinnaker_python-<version>-cp3XX-*.whl

# Bench calibration scripts (experiment_scans/, Stage0_Phi0 package) — extra imports
# (imageio, Pillow, scikit-image, tqdm, h5py, pandas). The server does not need these:
pip install ".[calibration]"           # or: pip install imageio Pillow scikit-image tqdm h5py pandas
```

> **Running the production calibration code in this environment.** `dmd_server.py`
> only needs `numpy`, `sipyco`, `ALP4lib`, and `pySLM2`. The Φ₀/Φ₁ acquisition and
> analysis scripts (e.g. `experiment_scans/Stage0_Phi0_Package_v2_AUDITED_3908/`)
> additionally import `imageio`, `Pillow`, `scikit-image`, `tqdm`, `h5py`, `pandas`
> (all covered by the `calibration` extra) and `PySpin` for camera acquisition. `scipy`
> and `matplotlib` are already present as pySLM2 dependencies, and `pySLM2.util.ALPController`
> uses `ALP4lib`, so those match automatically.

After installation you can launch either with the entry point or directly:

```bash
dmd-server --port 12345                 # console script (from pip install .)
python dmd_server.py --port 12345       # equivalent direct invocation
python dmd_server.py --simulation       # no hardware (development)
```

The ALP library is loaded from `C:\Program Files\ALP-4.3\ALP-4.3 API\x64\alp4395.dll` (the ALP-4.3 installer's
location; ALP4lib's own auto-detection looks in a different folder). Override with `--alp-lib-dir <folder>` or the
`ALP_LIB_DIR` environment variable.

Check that the GPU is used: `python -c "import torch, pySLM2; print(torch.cuda.is_available(), pySLM2.BACKEND.device)"`.

### ALP4lib bug fix (required for FLUT)

```python
# In ALP4.py ProjControlEx method, change:
self._checkError(self._ALPLib.AlpProjContro(self.ALP_ID, ...))
# To:
self._checkError(self._ALPLib.AlpProjControlEx(self.ALP_ID, ...))
```

---

## Quick Start

```bash
# With hardware:
python dmd_server.py --port 12345

# Development mode (no hardware):
python dmd_server.py --port 12345 --simulation
```

### Verify

```bash
sipyco_rpctool 192.168.1.XXX 12345 list-targets   # → dmd
sipyco_rpctool 192.168.1.XXX 12345 call ping       # → True
sipyco_rpctool 192.168.1.XXX 12345 call get_status
```

### Run as an auto-start service (Windows)

`service\dmd_service.ps1` registers a scheduled task "DMD NDSP Server" that starts the server 30 s after boot
(as SYSTEM, no login needed, port 12345, using `.venv`) and restarts it 60 s after it exits, e.g. while the DMD
is not connected yet. Output goes to `logs\service_console.log`. From an Administrator PowerShell in the repo:

```powershell
powershell -ExecutionPolicy Bypass -File service\dmd_service.ps1 install    # create (starts at next boot)
powershell -ExecutionPolicy Bypass -File service\dmd_service.ps1 start      # start now
powershell -ExecutionPolicy Bypass -File service\dmd_service.ps1 status
powershell -ExecutionPolicy Bypass -File service\dmd_service.ps1 disable    # pause: stop, no start at boot
powershell -ExecutionPolicy Bypass -File service\dmd_service.ps1 enable     # resume at boot
powershell -ExecutionPolicy Bypass -File service\dmd_service.ps1 stop | uninstall
```

The ARTIQ host needs inbound TCP 12345 allowed in the Windows Firewall.

---

## ARTIQ Registration

```python
# device_db.py
device_db["dmd"] = {
    "type": "controller",
    "host": "192.168.1.XXX",  # GPU PC IP
    "port": 12345
}
```

```python
# config.py mapping_dict addition
"DMD_TTL": "ttl7",   # TTL output → Vialux Trigger IN (BNC)
"dmd": "dmd",        # NDSP controller
```

---

## RPC API Reference

### Core Ion Addressing

| Method | Description |
|--------|-------------|
| `prepare_flut_sequence(positions_list, playback_order, beam_waist, method, N, r, s)` | Compute + upload + FLUT in one call (same double-pass frames as `compute_hologram`) |
| `prepare_ion_sequence(positions_list, beam_waist, method, N, r, s)` | Compute + upload (linear sequence; same double-pass frames) |
| `compute_hologram(positions, beam_waist, method, N, r, double_pass=True, packed=True, s)` | Positions `(x, y)` with `x` along the ion chain (lab Y), e.g. `[(x_i, 0.0), ...]`. Compute one double-pass hologram (FP model 1600 × 1960 in columns 0:1960, IP1 pupil if configured); returns a packed 1600 × 2560 frame `{"shape", "bits"}` (8 mirrors/byte), `packed=False` for a nested list. `double_pass` is kept for old callers; `False` is ignored with a warning |
| `set_ion_sites(sites)` / `get_ion_sites()` | All ion sites of the chain (needed by `method="v2_fast"` / `"v2_deep"`); `None` clears |

### Frame & Sequence Control

| Method | Description |
|--------|-------------|
| `upload_single(dmd_state)` | Upload and display one frame (static); packed frame or 2D array |
| `upload_sequence(dmd_states)` | Upload N frames, arm slave mode; send packed frames over RPC (unpacked lists exceed sipyco's 4 MB request limit) |
| `program_flut(frame_order)` | Program FLUT with arbitrary playback order |
| `arm_slave_mode(trigger_edge)` | Arm for TTL triggers |
| `display_static(dmd_state)` | Continuous display (alignment); packed frame or 2D array |
| `halt()` | Stop active sequence |

### Calibration & Aberration

| Method | Description |
|--------|-------------|
| `load_aberration_maps(zeroth_path, first_path, second_path)` | Load Φ₀, Φ₁, Φ₂ (.npy, radians, each (1600, 1960), local paths on the server PC: the service runs as SYSTEM and cannot see mapped drives). Input phase −Φ₀ − Φ₁ + Φ₂; Φ₂ = 0 with a warning if omitted. Other shapes raise `ValueError` |
| `set_aberration_maps(phi_z, phi_f, phi_s)` | Same, from arrays |
| `get_aberration_info()` | Loaded maps: paths, shapes, `phi_second_loaded`, convention, hash |
| `hdr_acquire(dmd_state, exposures, iterations)` | HDR imaging with FLIR camera |

### Crosstalk Suppression

| Method | Description |
|--------|-------------|
| `configure_secondary_grating(phase, amplitude, position_offset, ...)` | Enable secondary beam (window inside the FP region, columns 0:1960) |
| `scan_secondary_grating(phase_steps, amplitude, position_offset, ...)` | Generate phase-scan sequence |
| `disable_secondary_grating()` | Turn off overlay |
| `configure_double_pass_pupil(center_row, center_col, radius)` | Set IP1 pupil (columns 2060–2560); added to every hologram frame |
| `disable_double_pass_pupil()` | Turn off pupil |

### Diagnostics & Cache

| Method | Description |
|--------|-------------|
| `ping()` | Connectivity check |
| `get_status()` | Mode, frames, FLUT, temperature |
| `get_device_info()` | Resolution, memory, model |
| `get_memory_status()` | DDR capacity/usage |
| `get_frame_counter()` | Triggers since arm |
| `configure_synch_output(pulse_width, polarity)` | Synch OUT BNC config |
| `cache_status()` | Cache entries + memory (in-memory cache) |
| `clear_cache()` | Invalidate all cached holograms |

---

## Kernel Stubs

```python
@kernel
def dmd_advance(self):
    """Advance to next FLUT entry, then wait until the frame is displayed.
    Wait = worst-case 2*PictureTime + settle (see 'Trigger Latency & Jitter')."""
    self.DMD_TTL.pulse(1*us)
    delay(180*us)   # 2 x PictureTime(~77us) + ~20us settle; NOT 100us

@kernel
def dmd_select_frame(self, target_frame, current_frame, n_frames):
    """Jump to specific frame. Costs (steps × 77 μs) + final-frame settle."""
    steps = (target_frame - current_frame) % n_frames
    if steps > 0:
        for i in range(steps):
            self.DMD_TTL.pulse(1*us)
            delay(76*us)
        delay(180*us)   # final frame transition is up to 2*PictureTime after last edge
```

> **Note:** the older `delay(100*us)` only covered the best/typical case. See
> [Trigger Latency & Jitter](#trigger-latency--jitter) — the frame can appear up to
> `2*PictureTime` after the edge, so wait ~180–200 µs (or use SYNCH OUT feedback).

---

## Experiment Example

```python
class MCMRExperiment(Bloodstone_Experiment):

    def prepare(self):
        self.init()
        result = self.dmd.prepare_flut_sequence(
            ion_positions_list=[[(5e-6, 0)], [(12e-6, 0)], [(0, 0)]],
            playback_order=[0, 1, 0, 2],
            beam_waist=1e-6,
            method="ifta"
        )
        self.n_shots = 4

    @kernel
    def run(self):
        self.core.reset()
        self.core.break_realtime()
        for shot in range(self.n_shots):
            self.doppler_cooling()
            self.pumping()
            self.dmd_advance()
            self.global_pmt_detection()
```

---

## Hardware Wiring

```
┌─────────────────┐              ┌──────────────────┐
│  Kasli FPGA     │              │  Vialux ALP 4.3  │
│                 │    BNC       │                  │
│  ttl7 (OUT) ────┼─────────────►│  Trigger IN      │
│                 │              │                  │
│  ttl28 (IN)  ◄──┼──────────────│  Synch OUT       │
│                 │    BNC       │                  │
└─────────────────┘              └────────┬─────────┘
                                          │ USB 3.0
                                 ┌────────▼─────────┐
                                 │  GPU PC (Windows)│
                                 │  dmd_server.py   │
                                 └──────────────────┘
```

---

## Testing

```bash
# Terminal 1 (use a free port: 12345 is the production server on the lab PC):
python dmd_server.py --port 12346 --simulation

# Terminal 2 (same machine: the test loads aberration maps from temporary files):
python test_dmd_server.py --host localhost --port 12346
```

The test sends frames packed and computes holograms from ion positions (`compute_hologram`, `prepare_ion_sequence`,
`prepare_flut_sequence`, all five methods, cache hits). It also checks the double-pass layout: maps of the wrong
shape are refused, every hologram frame is 1600 × 2560 with ON mirrors only in columns 0:1960 (plus the IP1 pupil
when configured), and the secondary grating stays inside the FP region. Hologram quality and speed benchmarks are in pySLM2-pytorch (`benchmarks/ifta_study.py`).

---

## Project Structure

```
dmd-server/
├── dmd_server.py         # NDSP server (all capabilities)
├── artiq_stubs.py        # Kernel stubs + example experiment
├── test_dmd_server.py    # Integration test suite
├── pyproject.toml        # packaging + `dmd-server` entry point + dependencies
├── requirements.txt      # pip runtime dependencies
├── environment.yml       # conda environment
├── preliminary_test/     # standalone DMD↔PC connection tests (upload + FLUT)
├── docs/hologram_computation.md  # PyTorch migration + hologram speed-up study and results
├── service/              # auto-start scheduled task (dmd_service.ps1, run_dmd_server.ps1)
├── theory.md             # full optical theory
├── DMD_Documentation.tex # combined LaTeX document
└── README.md             # This file
```

## Related Repositories

- [pySLM2-pytorch](https://github.com/QITI/pySLM2-pytorch) — Hologram computation engine used by this server (PyTorch port of [pySLM2](https://github.com/QITI/pySLM2))
- [ALP4lib](https://github.com/QITI/ALP4lib) — Vialux hardware driver
- [Bloodstone-Control-Artiq](https://github.com/QITI/Bloodstone-Control-Artiq) — Experiment control system
- [Bloodstone_DMD](https://github.com/QITI/Bloodstone_DMD) — Experiment scripts and analysis

---

## References

1. **C.-Y. Shih et al.**, "Reprogrammable and high-precision holographic optical addressing of trapped ions for scalable quantum control," *npj Quantum Information* **7**, 57 (2021). [nature.com/articles/s41534-021-00396-0](https://www.nature.com/articles/s41534-021-00396-0) — *foundational method: high-precision IFTA, in-situ ion-referenced aberration correction (baseline IX ~ 10⁻⁴), DMD+AOM multi-frequency addressing.*
2. **S. Mahato and R. Islam**, "Achieving 10⁻⁵ level relative intensity crosstalk in optical holographic qubit addressing via a double-pass digital micromirror device," arXiv:2512.13882v1 (2025) — *primary reference for secondary-grating multiplexing and double-pass pupil filtering; all crosstalk figures in this README follow this paper.*
3. **S. Mahato**, "Mitigating Optical Crosstalk for In-Situ Mid-Circuit Measurement and Reset in a Trapped-Ion Quantum Simulator," MSc Thesis, University of Waterloo (2025).
4. **C.-Y. Shih**, "Holographic Optical Manipulation of Trapped Ions for Quantum Simulation," MSc Thesis, University of Waterloo (2019).
5. **P. Zupancic et al.**, "Ultra-precise holographic beam shaping for microscopic quantum control," *Optics Express* **24**(13), 13881 (2016).

See `theory.md` for the complete derivations and the full reference list.
