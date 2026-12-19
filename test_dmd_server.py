"""
Integration test for the DMD NDSP Server.

Run the server first (12345 is the production server on the lab PC, so use another port):
    python dmd_server.py --port 12346 --simulation

Then run this test (on the same machine: aberration maps are loaded from temporary files):
    python test_dmd_server.py [--host localhost] [--port 12346] [--maps-dir DIR]

--maps-dir: also load the measured maps Phi0/phi_first/Phi2 *_FP_rad.npy from DIR at the end.

The optics are always double pass: every hologram frame is 1600 x 2560 with ON mirrors only in
the FP hologram columns 0:1960, plus the IP1 pupil (columns 2060:2560) when one is configured.

Frames are sent packed (8 mirrors per byte, see pack_frame in dmd_server.py); unpacked
frames as nested lists exceed sipyco's 4 MB request limit.
"""

import argparse
import os
import tempfile
import time
import numpy as np
from sipyco.pc_rpc import Client

FULL_SHAPE = (1600, 2560)
FP_SHAPE = (1600, 1960)   # aberration maps and FP hologram model
FP_COLS = 1960
IP1_COL = 2060


def pack_frame(state):
    """Same format as dmd_server.pack_frame."""
    state = np.asarray(state, dtype=bool)
    return {"shape": list(state.shape), "bits": np.packbits(state)}


def unpack_frame(frame):
    shape = tuple(frame["shape"])
    return np.unpackbits(np.asarray(frame["bits"], dtype=np.uint8),
                         count=shape[0] * shape[1]).reshape(shape).astype(bool)


def assert_double_pass_layout(state, pupil=False):
    """Full frame, ON mirrors only in columns 0:1960 (and in the IP1 pupil if configured)."""
    assert state.shape == FULL_SHAPE, state.shape
    assert state[:, :FP_COLS].any(), "no ON mirrors in the FP hologram region"
    assert not state[:, FP_COLS:IP1_COL].any(), "ON mirrors in the guard band 1960:2060"
    if pupil:
        assert state[:, IP1_COL:].any(), "IP1 pupil missing"
    else:
        assert not state[:, IP1_COL:].any(), "ON mirrors in IP1 without a pupil"


def expect_error(func, text):
    """Call func, require an exception whose message contains text."""
    try:
        func()
    except Exception as e:
        assert text in str(e), e
        return str(e)
    raise AssertionError(f"expected an error containing {text!r}")


def test_connectivity(dmd):
    """Test basic RPC connectivity."""
    print("\n[TEST] Connectivity...")
    assert dmd.ping() == True, "ping() failed"
    print("  ✓ ping() returned True")


def test_device_info(dmd):
    """Test device info query."""
    print("\n[TEST] Device Info...")
    info = dmd.get_device_info()
    print(f"  Resolution: {info['Nx']}x{info['Ny']}")
    print(f"  Memory: {info['memory_capacity_frames']} frames")
    print(f"  Hardware: {'CONNECTED' if info['hardware_connected'] else 'SIMULATION'}")
    assert info['Nx'] == 2560
    assert info['Ny'] == 1600
    print("  ✓ device info correct")


def test_status(dmd):
    """Test status query."""
    print("\n[TEST] Status...")
    status = dmd.get_status()
    assert status['mode'] == 'idle' or status['mode'] == 'displaying'
    print(f"  Mode: {status['mode']}")
    print(f"  Cache entries: {status['cache_entries']}")
    print("  ✓ status query works")


def test_static_display(dmd):
    """Test static display mode."""
    print("\n[TEST] Static Display...")

    # Display all-off
    dmd.display_static(None)
    status = dmd.get_status()
    assert status['mode'] == 'displaying'
    print("  ✓ display_static(None) → displaying mode")

    # Display a pattern
    state = np.zeros((1600, 2560), dtype=bool)
    state[700:900, 1200:1400] = True  # center block
    dmd.display_static(pack_frame(state))
    print("  ✓ display_static(pattern) accepted")
    msg = expect_error(lambda: dmd.display_static(pack_frame(np.zeros(FP_SHAPE, dtype=bool))), "full frame")
    print(f"  ✓ a 1600x1960 frame is refused: {msg}")

    # Halt
    dmd.halt()
    status = dmd.get_status()
    assert status['mode'] == 'idle'
    print("  ✓ halt() → idle mode")


def test_aberration_maps(dmd):
    """Test aberration map management."""
    print("\n[TEST] Aberration Maps...")

    # Fake FP aberration maps, loaded from files (full float maps exceed the 4 MB request limit)
    d = tempfile.mkdtemp(prefix="dmd_test_")
    paths = [os.path.join(d, f"phi{k}.npy") for k in range(3)]
    np.save(paths[0], (0.1 * np.random.randn(*FP_SHAPE)).astype(np.float32))
    np.save(paths[1], np.zeros(FP_SHAPE, dtype=np.float32))
    np.save(paths[2], np.zeros(FP_SHAPE, dtype=np.float32))
    bad = os.path.join(d, "phi_full.npy")
    np.save(bad, np.zeros(FULL_SHAPE, dtype=np.float32))

    dmd.load_aberration_maps(paths[0], paths[1])          # phi2 missing -> 0, with a warning
    info = dmd.get_aberration_info()
    assert info['loaded'] and info['phi_second_loaded'] is False
    hash_no_phi2 = info['hash']
    print("  ✓ load without phi_second accepted (phi2 = 0)")

    dmd.load_aberration_maps(*paths)
    info = dmd.get_aberration_info()
    assert info['loaded'] == True and info['phi_second_loaded'] is True
    assert info['phi_zeroth_shape'] == info['phi_first_shape'] == info['phi_second_shape'] == list(FP_SHAPE)
    assert "-phi0 - phi1 + phi2" in info['convention']
    assert info['hash'] == hash_no_phi2, "phi2 = 0 loaded or not gives the same phase"
    print(f"  Aberration hash: {info['hash']}, convention: {info['convention']}")
    print("  ✓ load_aberration_maps(phi0, phi1, phi2) accepted with shape (1600, 1960)")

    for args in [(bad, paths[1], paths[2]), (paths[0], bad), (paths[0], paths[1], bad)]:
        msg = expect_error(lambda: dmd.load_aberration_maps(*args), "(1600, 1960)")
    print(f"  ✓ a (1600, 2560) map is refused: {msg}")
    assert dmd.get_aberration_info()['hash'] == info['hash'], "a refused load must not change the maps"
    print("  ✓ the loaded maps are unchanged after a refused load")


def test_cache(dmd):
    """Test hologram caching."""
    print("\n[TEST] Cache...")

    status = dmd.cache_status()
    print(f"  Initial cache entries: {status['entries']}")

    dmd.clear_cache()
    status = dmd.cache_status()
    assert status['entries'] == 0
    print("  ✓ clear_cache() works")


def test_holograms_from_positions(dmd):
    """Compute holograms on the server from ion positions (the normal ARTIQ use)."""
    print("\n[TEST] Holograms from positions...")
    t = time.time()
    frame = dmd.compute_hologram([(0.0, 0.0)], method="random")
    state = unpack_frame(frame)
    assert_double_pass_layout(state)
    print(f"  ✓ compute_hologram (packed) -> {state.shape}, {100 * state.mean():.2f}% on, {time.time() - t:.2f}s")
    legacy = unpack_frame(dmd.compute_hologram([(0.0, 0.0)], method="random", double_pass=False))
    assert np.array_equal(legacy, state), "double_pass=False must give the same double-pass frame"
    print("  ✓ double_pass=False is ignored (same double-pass frame)")
    state = unpack_frame(dmd.compute_hologram([(0.0, 0.0)], method="ifta", N=200))
    assert_double_pass_layout(state)
    print(f"  ✓ compute_hologram(ifta, N=200) -> FP columns only, {100 * state.mean():.2f}% on")
    seq = [[(0.0, 0.0)], [(-50e-6, 0.0), (50e-6, 0.0)], [(None, None)]]
    r = dmd.prepare_ion_sequence(seq, method="ifta", N=200)
    assert r["n_frames"] == 3 and r["n_off_frames"] == 1
    print(f"  ✓ prepare_ion_sequence(ifta, N=200) -> {r}")
    r = dmd.prepare_ion_sequence(seq, method="ifta", N=200)
    assert r["cache_hits"] == 2
    print(f"  ✓ repeated sequence served from cache -> {r}")
    t = time.time()
    frame = dmd.compute_hologram([(0.0, 0.0)], method="gradient", N=100)
    state = unpack_frame(frame)
    assert_double_pass_layout(state)
    print(f"  ✓ compute_hologram(gradient, N=100) -> {100 * state.mean():.2f}% on, {time.time() - t:.2f}s")
    r = dmd.prepare_ion_sequence([[(0.0, 0.0)]], method="gradient", N=100)
    assert r["cache_hits"] == 1
    r = dmd.prepare_ion_sequence([[(0.0, 0.0)]], method="gradient", N=100, s=1.0)
    assert r["cache_misses"] == 1, "s is part of the cache key"
    print(f"  ✓ gradient frames cached per (N, s) -> {r}")
    r = dmd.prepare_flut_sequence([[(0.0, 0.0)], [(50e-6, 0.0)], (None, None)], [0, 1, 2, 1, 0],
                                  method="random")
    assert r["n_unique_frames"] == 3 and r["n_off_frames"] == 1 and r["flut_entries"] == 5
    print(f"  ✓ prepare_flut_sequence(2 positions + (None, None)) -> {r}")
    dmd.halt()


def test_v2_holograms(dmd):
    """Unified ion-addressing solvers "v2_fast" / "v2_deep" and their "_graph" / "_active" variants (need all ion sites)."""
    print("\n[TEST] v2_fast / v2_deep holograms...")
    sites = [((i - 4) * 50e-6, 0.0) for i in range(9)]
    addressed = [sites[3], sites[4], sites[6]]
    dmd.set_ion_sites(None)
    try:
        dmd.compute_hologram(addressed, method="v2_fast")
        raise AssertionError("v2_fast without ion sites should fail")
    except Exception as e:
        assert "set_ion_sites" in str(e), e
    print("  ✓ v2_fast without set_ion_sites() is refused")
    assert dmd.set_ion_sites(sites) and len(dmd.get_ion_sites()) == 9
    assert dmd.get_status()["n_ion_sites"] == 9
    for method in ("v2_fast", "v2_deep", "v2_fast_graph", "v2_deep_graph", "v2_fast_active", "v2_deep_active"):
        t = time.time()
        state = unpack_frame(dmd.compute_hologram(addressed, method=method))
        assert_double_pass_layout(state)
        print(f"  ✓ compute_hologram({method}, 3 of 9) -> {100 * state.mean():.2f}% on, {time.time() - t:.2f}s")
    seq = [[sites[4]], addressed, [(None, None)]]
    r = dmd.prepare_ion_sequence(seq, method="v2_fast")
    assert r["n_frames"] == 3 and r["n_off_frames"] == 1 and r["cache_hits"] == 1
    print(f"  ✓ prepare_ion_sequence(v2_fast) -> {r}")
    r = dmd.prepare_ion_sequence(seq, method="v2_fast_graph")
    assert r["n_frames"] == 3 and r["n_off_frames"] == 1 and r["cache_hits"] == 1
    print(f"  ✓ prepare_ion_sequence(v2_fast_graph) -> {r}")
    r = dmd.prepare_ion_sequence(seq, method="v2_fast_active")
    assert r["n_frames"] == 3 and r["n_off_frames"] == 1 and r["cache_hits"] == 1
    print(f"  ✓ prepare_ion_sequence(v2_fast_active) -> {r}")
    try:
        dmd.compute_hologram([(10e-6, 0.0)], method="v2_fast")
        raise AssertionError("a position off the ion sites should fail")
    except Exception as e:
        assert "not one of the ion sites" in str(e), e
    print("  ✓ positions off the ion sites are refused")
    dmd.set_ion_sites([((i - 4) * 60e-6, 0.0) for i in range(9)])
    r = dmd.prepare_ion_sequence([[(0.0, 0.0)]], method="v2_fast")
    assert r["cache_misses"] == 1, "changing the ion sites must invalidate v2 frames"
    print("  ✓ new ion sites invalidate cached v2 frames")
    dmd.halt()


def test_upload_sequence(dmd):
    """Test sequence upload."""
    print("\n[TEST] Upload Sequence...")

    # Create 3 dummy frames
    frames = []
    for i in range(3):
        state = np.zeros((1600, 2560), dtype=bool)
        state[i * 100:(i + 1) * 100, :] = True
        frames.append(pack_frame(state))

    result = dmd.upload_sequence(frames)
    print(f"  Result: {result}")
    assert result['n_frames'] == 3
    assert 'armed' in result['mode']
    print("  ✓ upload_sequence(3 frames) → armed")

    # Halt
    dmd.halt()


def test_flut(dmd):
    """Test FLUT programming."""
    print("\n[TEST] FLUT Programming...")

    # First upload 3 frames
    frames = []
    for i in range(3):
        state = np.zeros((1600, 2560), dtype=bool)
        state[i * 100:(i + 1) * 100, :] = True
        frames.append(pack_frame(state))
    dmd.upload_sequence(frames)

    # Program FLUT with non-linear order
    result = dmd.program_flut([2, 0, 1, 2, 1, 0])
    print(f"  Result: {result}")
    assert result['flut_entries'] == 6
    assert 'armed' in result['mode']
    print("  ✓ program_flut([2,0,1,2,1,0]) → armed with 6 entries")

    # Test invalid index
    try:
        dmd.program_flut([0, 1, 5])  # index 5 doesn't exist (only 0-2)
        assert False, "Should have raised error"
    except Exception as e:
        print(f"  ✓ Invalid index correctly rejected: {e}")

    dmd.halt()


def test_secondary_grating(dmd):
    """Test secondary grating configuration."""
    print("\n[TEST] Secondary Grating...")

    config = dmd.configure_secondary_grating(
        phase=np.pi,
        amplitude=0.7,
        position_offset=36e-6,  # 4w at w=9μm
        window_length=200,
        window_width=3
    )
    print(f"  Config: periodicity={config['periodicity']:.2f}")
    print("  ✓ configure_secondary_grating() accepted")
    state = unpack_frame(dmd.compute_hologram([(0.0, 0.0)], method="random"))
    assert_double_pass_layout(state)
    assert state[799:802, 780:1180].any(), "secondary grating missing from its window"
    print("  ✓ hologram + secondary grating stays in FP columns 0:1960")
    msg = expect_error(lambda: dmd.configure_secondary_grating(np.pi, 0.7, 36e-6, window_length=400,
                                                               center_col=1800), "FP hologram region")
    print(f"  ✓ a window crossing column 1960 is refused: {msg}")

    dmd.disable_secondary_grating()
    status = dmd.get_status()
    assert status['secondary_grating_enabled'] == False
    print("  ✓ disable_secondary_grating() works")


def test_double_pass_pupil(dmd):
    """Test double-pass pupil configuration."""
    print("\n[TEST] Double-Pass Pupil...")

    config = dmd.configure_double_pass_pupil(
        center_row=800,
        center_col=2300,
        radius=100
    )
    print(f"  Config: {config}")
    print("  ✓ configure_double_pass_pupil() accepted")
    state = unpack_frame(dmd.compute_hologram([(0.0, 0.0)], method="random"))
    assert_double_pass_layout(state, pupil=True)
    ip1 = state[:, IP1_COL:]
    rows, cols = np.nonzero(ip1)
    assert ((rows - 800) ** 2 + (cols + IP1_COL - 2300) ** 2 <= 100 ** 2).all()
    assert abs(ip1.sum() - np.pi * 100 ** 2) < 0.02 * np.pi * 100 ** 2
    print(f"  ✓ hologram frame carries the IP1 pupil ({ip1.sum()} mirrors) and nothing in 1960:2060")
    r = dmd.prepare_ion_sequence([[(0.0, 0.0)], (None, None)], method="random")
    assert r["cache_hits"] == 1 and r["n_off_frames"] == 1
    print(f"  ✓ prepare_ion_sequence uses the same double-pass frame -> {r}")

    # Test invalid column
    try:
        dmd.configure_double_pass_pupil(800, 1000, 100)  # col=1000 is outside 2060-2560
        assert False, "Should have raised error"
    except Exception as e:
        print(f"  ✓ Invalid column correctly rejected: {e}")

    dmd.disable_double_pass_pupil()
    assert_double_pass_layout(unpack_frame(dmd.compute_hologram([(0.0, 0.0)], method="random")))
    print("  ✓ disable_double_pass_pupil() works (IP1 OFF again)")
    dmd.halt()


def test_measured_maps(dmd, maps_dir):
    """Load the measured Bloodstone FP maps and compute one hologram."""
    print("\n[TEST] Measured maps...")
    names = ["Phi0_V0_unaltered_phase_FP_rad.npy", "phi_first_FP_rad.npy",
             "Phi2_PostTightening_Exclude_Ghosts_H650_V1_FP_rad.npy"]
    dmd.load_aberration_maps(*[os.path.join(maps_dir, n) for n in names])
    info = dmd.get_aberration_info()
    assert info['phi_zeroth_shape'] == info['phi_first_shape'] == info['phi_second_shape'] == list(FP_SHAPE)
    print(f"  ✓ shapes {info['phi_zeroth_shape']}, hash {info['hash']}")
    assert_double_pass_layout(unpack_frame(dmd.compute_hologram([(0.0, 0.0)], method="random")))
    print("  ✓ hologram from the measured maps has the double-pass layout")


def test_memory_status(dmd):
    """Test memory status query."""
    print("\n[TEST] Memory Status...")
    mem = dmd.get_memory_status()
    print(f"  Total: {mem['total_frames']} frames")
    print(f"  Available: {mem['available_frames']} frames")
    print(f"  Loaded: {mem['loaded_frames']} frames")
    print("  ✓ get_memory_status() works")


def main():
    parser = argparse.ArgumentParser(description="Test DMD NDSP Server")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=12346,
                        help="server port (default 12346; 12345 is the production server)")
    parser.add_argument("--maps-dir", default=None,
                        help="also load the measured *_FP_rad.npy maps from this folder")
    args = parser.parse_args()

    print("=" * 60)
    print(f"  DMD Server Integration Test")
    print(f"  Connecting to {args.host}:{args.port}")
    print("=" * 60)

    dmd = Client(args.host, args.port, "dmd")

    try:
        test_connectivity(dmd)
        test_device_info(dmd)
        test_status(dmd)
        test_memory_status(dmd)
        test_static_display(dmd)
        test_aberration_maps(dmd)
        test_cache(dmd)
        test_holograms_from_positions(dmd)
        test_v2_holograms(dmd)
        test_upload_sequence(dmd)
        test_flut(dmd)
        test_secondary_grating(dmd)
        test_double_pass_pupil(dmd)
        if args.maps_dir:
            test_measured_maps(dmd, args.maps_dir)

        print("\n" + "=" * 60)
        print("  ALL TESTS PASSED ✓")
        print("=" * 60)

    except Exception as e:
        print(f"\n  ✗ TEST FAILED: {e}")
        raise
    finally:
        dmd.close_rpc()


if __name__ == "__main__":
    main()
