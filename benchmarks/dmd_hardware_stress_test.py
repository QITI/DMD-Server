"""Step C: Live DLP9000 Hardware Stress Test (compute -> pack -> ALP SeqPut -> FLUT).

Tests the integrated pySLM2-pytorch gradient engine and DMDServer upload/FLUT pipeline
directly against the attached Vialux DLP9000 hardware, leaving the DMD halted and closed
in a finally block.
"""
import hashlib
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

PYSLM2_ROOT = Path(r"C:\Users\qiti\Desktop\DMD\pySLM2-pytorch")
DMD_SERVER_ROOT = Path(r"C:\Users\qiti\Desktop\DMD\DMD-Server")
sys.path.insert(0, str(PYSLM2_ROOT))
sys.path.insert(0, str(DMD_SERVER_ROOT))

import dmd_server as DS
import pySLM2
from pySLM2 import DLP9000, HermiteGaussian, RectangularWindowRectangle, RectangularWindowCircular

PHI0_PATH = Path(
    r"Z:\Bloodstone_Data\2026\10\06\DMD Aberration final and raw data"
    r"\Phi0_Run\Analysis_Phi0_Shilpa_v1\FINAL_SELECTED_MAPS\phi_zeroth_FP.npy"
)
AMP0_PATH = Path(
    r"Z:\Bloodstone_Data\2026\10\06\DMD Aberration final and raw data"
    r"\Phi0_Run\Analysis_Phi0_Shilpa_v1\FINAL_SELECTED_MAPS\phi0_amplitude_FP.npy"
)
PHI1_PATH = Path(
    r"Z:\Bloodstone_Data\2026\10\06\DMD Aberration final and raw data"
    r"\Phi1_Run\Analysis_Phi1_Shilpa_v2\branches\Primary\Support_740\products"
    r"\V1_Piston_Tilt_Removed\interpolation_linear\phi_first_FP_rad.npy"
)


def build_realistic_positions_list(n_unique=20):
    """Build 19 realistic 1..5 ion patterns + 1 OFF frame (Stage 6 IP1 scale)."""
    m13 = (200.0 / 250.0) * (44.5 / 600.0)
    spacing = 4e-6 / m13
    xs = [(i - 4) * spacing for i in range(9)]
    patterns = []
    # 9 single-ion frames
    for i in range(9):
        patterns.append([(xs[i], 0.0)])
    # 5 two-ion frames
    for i in range(0, 8, 2):
        patterns.append([(xs[i], 0.0), (xs[i + 1], 0.0)])
    # 3 three-ion frames
    patterns.append([(xs[2], 0.0), (xs[4], 0.0), (xs[6], 0.0)])
    patterns.append([(xs[3], 0.0), (xs[4], 0.0), (xs[6], 0.0)])
    patterns.append([(xs[1], 0.0), (xs[4], 0.0), (xs[7], 0.0)])
    # 2 five-ion frames
    patterns.append([(xs[i], 0.0) for i in range(2, 7)])
    patterns.append([(xs[i], 0.0) for i in [0, 2, 4, 6, 8]])
    # 1 OFF frame
    patterns.append([(None, None)])
    return patterns[:n_unique]


def main():
    logging.disable(logging.INFO)
    lines = ["# Step C: Live DLP9000 Hardware Stress-Test Report\n"]
    lines.append(f"- GPU: torch {torch.__version__}, {torch.cuda.get_device_name(0)}")
    lines.append(f"- `pySLM2` loaded from: `{pySLM2.__file__}`")

    server = None
    try:
        try:
            server = DS.DMDServer()
            hw_error = None
        except Exception as exc:
            hw_error = str(exc)
            DS.ALP_AVAILABLE = False
            server = DS.DMDServer()

        info = server.get_device_info()
        status = server.get_status()
        lines.append(f"- Hardware connected: **{info['hardware_connected']}**"
                     + (f" (fallback reason: `{hw_error}`)" if hw_error else ""))
        lines.append(f"- Resolution: {info['Nx']}x{info['Ny']}, DDR capacity: {info['memory_capacity_frames']} frames")
        if status.get("temperature_C") is not None:
            lines.append(f"- ALP PCB Temperature: {status['temperature_C']:.2f} C")
        if server._alp is not None:
            # Query minimum picture time on a 1-frame alloc later
            pass

        # Load real aberration maps (padded to 1600x2560 for DMDServer)
        phi0_fp = np.load(str(PHI0_PATH)).astype(np.float64)
        phi1_fp = np.load(str(PHI1_PATH)).astype(np.float64)
        amp0_fp = np.load(str(AMP0_PATH)).astype(np.float64)
        phi0 = np.zeros((1600, 2560), dtype=np.float64)
        phi1 = np.zeros((1600, 2560), dtype=np.float64)
        phi0[:, :1960] = -phi0_fp
        phi1[:, :1960] = -phi1_fp
        server.set_aberration_maps(phi0, phi1)

        # Warm-up pySLM2 CUDA kernels
        m13 = (200.0 / 250.0) * (44.5 / 600.0)
        waist_ip1 = 1e-6 / m13
        server.compute_hologram([(0.0, 0.0)], beam_waist=waist_ip1, method="ifta", N=5, s=1.0, packed=False)
        server.compute_hologram([(0.0, 0.0)], beam_waist=waist_ip1, method="gradient", N=5, s=1.3, packed=False)
        server.clear_cache()
        torch.cuda.synchronize()

        # 1. Single-frame compute + pack integrity check (with unified new features)
        inp_measured = np.zeros((1600, 2560), dtype=np.complex128)
        inp_measured[:, :1960] = amp0_fp * np.exp(1j * (-(phi0_fp + phi1_fp)))
        dmd = DLP9000(wavelength=369e-9, focal_length=250e-3, periodicity=4, theta=-np.pi / 4, negative_order=True)
        x0, y0 = dmd.first_order_origin
        sig_win = RectangularWindowRectangle(-x0, -y0, 2000e-6, 500e-6)
        spacing_ip1 = 4e-6 / m13
        positions_5 = [((i - 4) * spacing_ip1, 0.0) for i in range(2, 7)]
        xt_win = None
        for i in [0, 1, 7, 8]:
            dx = -((i - 4) * spacing_ip1) * np.cos(-np.pi / 4)
            dy = ((i - 4) * spacing_ip1) * np.sin(-np.pi / 4)
            circ = RectangularWindowCircular(-x0 + dx, -y0 + dy, 1.5 * waist_ip1)
            xt_win = circ if xt_win is None else (xt_win + circ)

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        phases, cf_red = dmd.optimize_spot_phases(positions_5, waist_ip1, inp_measured)
        prof = complex(np.exp(1j * phases[0])) * HermiteGaussian(-positions_5[0][0], -positions_5[0][1], 1, waist_ip1)
        for p, ph in zip(positions_5[1:], phases[1:]):
            prof = prof + complex(np.exp(1j * ph)) * HermiteGaussian(-p[0], -p[1], 1, waist_ip1)
        prof = prof.rotate(-np.pi / 4)
        dmd.calculate_dmd_state(inp_measured, prof, method="gradient", signal_window=sig_win,
                                crosstalk_window=xt_win, refine_k=400, N=500, s=1.3)
        torch.cuda.synchronize()
        t_unified = time.perf_counter() - t0
        peak_gpu_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)

        t_pk0 = time.perf_counter()
        packed = DS.pack_frame(dmd.dmd_state)
        unpacked = DS.unpack_frame(packed)
        t_pack_ms = 1e3 * (time.perf_counter() - t_pk0)
        assert np.array_equal(dmd.dmd_state, unpacked), "Pack/unpack mismatch!"
        md5_orig = hashlib.md5(dmd.dmd_state.tobytes()).hexdigest()[:12]
        lines.append(f"- Peak GPU memory (unified `5_of_9` w/ `refine_k=400`): **{peak_gpu_mib:.1f} MiB**")
        lines.append(f"- Unified `5_of_9` (FreePhase + IonSite + Rank1) wall time: **{t_unified:.3f} s** (CF red={cf_red:.2f}x), pack+unpack round-trip: **{t_pack_ms:.2f} ms**, md5=`{md5_orig}`\n")

        # 2. 20-frame ARTIQ FLUT sequence benchmark: IFTA vs Gradient N=500 vs Gradient N=300
        patterns = build_realistic_positions_list(20)
        lines.append("## End-to-End 20-Frame Sequence Preparation (`prepare_flut_sequence`, 2000-entry FLUT)\n")
        lines.append("| Method | Compute (19 active + 1 OFF) [s] | ALP Upload (`upload_sequence`) [s] | FLUT Program (2000 entries) [s] | Total Cold Prep [s] | Warm Cache Prep [s] |")
        lines.append("|---|---:|---:|---:|---:|---:|")

        playback_2000 = [i % len(patterns) for i in range(2000)]
        for label, method, kw in [
            ("IFTA N=2000, s=1.0", "ifta", dict(N=2000, s=1.0)),
            ("Gradient N=500, s=1.3", "gradient", dict(N=500, s=1.3)),
            ("Gradient N=300, s=1.3", "gradient", dict(N=300, s=1.3)),
        ]:
            server.clear_cache()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            states, _ = server._build_frames(patterns, waist_ip1, method, kw["N"], 10, kw["s"])
            torch.cuda.synchronize()
            t_comp = time.perf_counter() - t0

            t1 = time.perf_counter()
            server.upload_sequence(states)
            t_up = time.perf_counter() - t1

            t2 = time.perf_counter()
            server.program_flut(playback_2000)
            t_flut = time.perf_counter() - t2

            # Warm cache end-to-end call
            t3 = time.perf_counter()
            server.prepare_flut_sequence(patterns, playback_2000, beam_waist=waist_ip1, method=method, **kw)
            t_warm = time.perf_counter() - t3

            t_tot = t_comp + t_up + t_flut
            row = f"| {label} | {t_comp:.3f} | {t_up:.3f} | {t_flut:.3f} | {t_tot:.3f} | {t_warm:.3f} |"
            lines.append(row)
            print(row, flush=True)

        # 3. ALP SeqPut scaling with frame count (1, 10, 20, 50 frames)
        lines.append("\n## ALP Upload & Min Picture Time Scaling\n")
        lines.append("| Frames Uploaded | Payload (1-bit packed) [MB] | `uint8` Buffer (`SeqPut`) [MB] | Upload Time [s] | Effective Rate [frames/s] |")
        lines.append("|---:|---:|---:|---:|---:|")
        sample_frame = DS.unpack_frame(packed)
        for nf in [1, 10, 20, 50]:
            batch = [sample_frame if (i % 2 == 0) else np.zeros_like(sample_frame) for i in range(nf)]
            t0 = time.perf_counter()
            server.upload_sequence(batch)
            dt = time.perf_counter() - t0
            packed_mb = nf * (2560 * 1600 / 8) / 1e6
            u8_mb = nf * (2560 * 1600) / 1e6
            row = f"| {nf} | {packed_mb:.2f} | {u8_mb:.1f} | {dt:.3f} | {nf / dt:.1f} |"
            lines.append(row)
            print(row, flush=True)

        if server._alp is not None:
            min_pic_us = server._alp.SeqInquire(DS.ALP_MIN_PICTURE_TIME)
            mem_stat = server.get_memory_status()
            lines.append(f"\n- Reported `ALP_MIN_PICTURE_TIME`: **{min_pic_us} us** ({1e6 / min_pic_us:.1f} Hz max frame rate)")
            lines.append(f"- Post-test DDR status: {mem_stat}")

    finally:
        if server is not None:
            try:
                server.halt()
            except Exception:
                pass
            server.close()

    out_path = DMD_SERVER_ROOT / "docs" / "step_c_hardware_stress_report.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
