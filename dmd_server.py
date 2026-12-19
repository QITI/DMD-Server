"""
DMD NDSP Server for Bloodstone ARTIQ Control System

This server exposes RPC methods for controlling the Vialux DLP9000XUV DMD
via the sipyco protocol, following the same pattern as the Spectrum AWG server.

The Bloodstone optics are always double pass. Every hologram is computed on a 1600 x 1960 model
of the Fourier-plane (FP) region with input phase -phi0 - phi1 + phi2 (aberration maps of shape
(1600, 1960)) and placed in columns 0:1960 of the 1600 x 2560 frame; columns 1960:2560 are OFF
except the IP1 pupil (columns 2060:2560) when configured. See "DMD geometry and optics" below.

Usage:
    python dmd_server.py [--port 12345] [--bind 0.0.0.0]

Requirements:
    - Windows OS (ALP4lib DLL dependency)
    - pySLM2 (hologram computation)
    - ALP4lib (Vialux hardware control)
    - PyTorch with CUDA (GPU acceleration for IFTA, via pySLM2-pytorch)
    - sipyco (ARTIQ RPC transport)
"""

import argparse
import functools
import hashlib
import inspect
import itertools
import logging
import threading
import time
import os
import ctypes as ct

import numpy as np

from sipyco.pc_rpc import simple_server_loop

# Conditional imports for hardware that may not be present during development
try:
    from ALP4 import (
        ALP4, ALP_OK, ALP_DEFAULT, ALP_ENABLE,
        ALP_AVAIL_MEMORY, ALP_DEV_DISPLAY_WIDTH, ALP_DEV_DISPLAY_HEIGHT,
        ALP_DEV_DMDTYPE, ALP_DEVICE_NUMBER, ALP_VERSION,
        ALP_PCB_TEMPERATURE,
        ALP_BIN_MODE, ALP_BIN_UNINTERRUPTED,
        ALP_PROJ_MODE, ALP_MASTER, ALP_SLAVE,
        ALP_TRIGGER_EDGE, ALP_EDGE_RISING, ALP_EDGE_FALLING,
        ALP_MIN_PICTURE_TIME, ALP_SYNCH_POLARITY, ALP_LEVEL_HIGH, ALP_LEVEL_LOW,
        ALP_FLUT_MODE, ALP_FLUT_NONE, ALP_FLUT_9BIT,
        ALP_FLUT_ENTRIES9, ALP_FLUT_MAX_ENTRIES9,
        ALP_FLUT_WRITE_9BIT, tFlutWrite,
        ALP_PROJ_INVERSION,
    )
    ALP_AVAILABLE = True
except ImportError:
    ALP_AVAILABLE = False

try:
    import pySLM2
    from pySLM2 import DMD, HermiteGaussian, RectangularWindowRectangle
    PYSLM2_AVAILABLE = True
except ImportError:
    PYSLM2_AVAILABLE = False


# ==========================================
# DMD geometry and optics (Bloodstone, always double pass)
# ==========================================
#
# The DLP9000XUV frame is 1600 x 2560 mirrors (rows x columns). The optics are double pass:
#   FP1 = columns 0-2060: the hologram in columns 0-1960, then a ~100 px guard band (OFF)
#   IP1 = columns 2060-2560: the retro-reflected pupil (_apply_pupil), OFF unless configured
# Holograms are computed on a 1600 x 1960 model of the FP region only (the measured aberration
# maps cover exactly that region) and then placed in columns 0:1960 of the full frame.
# The input phase is -phi0 - phi1 + phi2 (the double-pass sign; the reference is the Stage 3
# launcher in Faizan_DMD/.../Bloodstone_Defocus_Lab_Final, slot coefficients -1, -1, +1).

DMD_NY, DMD_NX = 1600, 2560          # full DLP9000XUV frame (rows, columns)
FP_NX = 1960                         # hologram columns 0:FP_NX
FP_SHAPE = (DMD_NY, FP_NX)           # shape of the FP model and of every aberration map
IP1_COL_START = 2060                 # IP1 pupil columns IP1_COL_START:DMD_NX
PIXEL_PITCH = 7.56e-6
WAVELENGTH = 369.5e-9
FOCAL_LENGTH = 250e-3
PERIODICITY = 4
THETA = -np.pi / 4
NEGATIVE_ORDER = True
ABERRATION_CONVENTION = "double-pass: -phi0 - phi1 + phi2, FP model 1600x1960 in columns 0:1960"

# Ion positions (compute_hologram, prepare_*_sequence, set_ion_sites) are (x, y) in meters at the
# pySLM2 image plane, in the ion-chain frame: the FIRST coordinate x is along the ion chain, i.e. the
# lab's chain axis "Y" (Bloodstone lab labels: Z = propagation, Y = ion chain, X = the rest; a 90 degree
# fold mirror means Y is gravity along the DMD and relay boards but not at the ions). Send a chain as
# [(x_i, 0.0), ...], not [(0.0, y_i), ...]. The target is HermiteGaussian(-x, -y).rotate(-pi/4), the
# lab convention also used by pySLM2's ion solvers. In simulation it puts the chain perpendicular to
# the line from the zeroth to the first diffraction order, as the optics require (confirmed by Faizan
# Samad, 2026-12-14); (0.0, y) positions would land parallel to it. Not yet checked on hardware: which
# end of the chain is +x (a sign error would address ion N-1-i instead of ion i). Check on the camera
# by displaying single spots at (+50e-6, 0.0) and (-50e-6, 0.0).


def make_fp_dmd(periodicity=PERIODICITY, negative_order=NEGATIVE_ORDER):
    """pySLM2 model of the FP hologram region: 1600 x 1960 mirrors, 7.56 um pitch.

    Uses pySLM2.DLP9000_FP when the installed pySLM2 has it, otherwise builds the same geometry
    from the DMD base class (as _make_fp_dmd in the Stage 3 reference launcher does).
    """
    if not PYSLM2_AVAILABLE:
        raise RuntimeError("pySLM2 not available. Cannot compute holograms.")
    cls = getattr(pySLM2, "DLP9000_FP", None)
    if cls is not None:
        dmd = cls(WAVELENGTH, FOCAL_LENGTH, periodicity, THETA, negative_order=negative_order)
    else:
        dmd = DMD(WAVELENGTH, FOCAL_LENGTH, periodicity, THETA, FP_NX, DMD_NY, PIXEL_PITCH,
                  negative_order=negative_order)
    if tuple(dmd.dmd_state.shape) != FP_SHAPE:
        raise RuntimeError(f"FP DMD model shape {dmd.dmd_state.shape} != expected {FP_SHAPE}")
    return dmd


def embed_fp(fp_state):
    """Place a 1600 x 1960 FP hologram in columns 0:1960 of an all-OFF 1600 x 2560 frame."""
    fp_state = np.asarray(fp_state, dtype=bool)
    if fp_state.shape != FP_SHAPE:
        raise ValueError(f"FP hologram has shape {fp_state.shape}, expected {FP_SHAPE}")
    frame = np.zeros((DMD_NY, DMD_NX), dtype=bool)
    frame[:, :FP_NX] = fp_state
    return frame

try:
    import PySpin
    PYSPIN_AVAILABLE = True
except ImportError:
    PYSPIN_AVAILABLE = False


# ==========================================
# Logging
# ==========================================
#
# Every RPC call from ARTIQ is logged with its full arguments (defaults
# filled in), its return value and duration. Large arrays (DMD frames,
# aberration maps) are summarized as shape/dtype/ON-pixel count/md5 so a
# frame can be matched between compute -> upload -> ALP SeqPut. Every call
# made to the ALP board is logged as "ALP ->". Logs go to
# logs/dmd_server_<timestamp>.log (git-ignored) and to the console.

logger = logging.getLogger("dmd_server")

DEFAULT_LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")

# Folder containing x64\alp4395.dll (installed by the ViALUX ALP-4.3 API package).
# ALP4lib's own auto-detection looks in "ALP-4.3 high-speed API", which does not
# match the standard installer location. Override with --alp-lib-dir or ALP_LIB_DIR.
DEFAULT_ALP_LIB_DIR = os.environ.get("ALP_LIB_DIR",
                                     r"C:\Program Files\ALP-4.3\ALP-4.3 API")

# Aberration maps loaded at startup (phi0, phi1, phi2; each (1600, 1960), radians). A local path:
# the service runs as SYSTEM and cannot see mapped drives. Override with --aberration-dir or
# DMD_ABERRATION_DIR; --no-default-maps starts without maps (load them later over RPC).
DEFAULT_ABERRATION_DIR = os.environ.get("DMD_ABERRATION_DIR",
                                        r"C:\Users\qiti\Desktop\DMD\aberration_maps")
DEFAULT_ABERRATION_FILES = ("Phi0_V0_unaltered_phase_FP_rad.npy",
                            "phi_first_FP_rad.npy",
                            "Phi2_PostTightening_Exclude_Ghosts_H650_V1_FP_rad.npy")


def load_default_aberration_maps(server, directory=DEFAULT_ABERRATION_DIR,
                                 files=DEFAULT_ABERRATION_FILES):
    """Load phi0, phi1, phi2 from `directory` into `server` at startup. Returns True on success.

    A missing or invalid map is logged as an error and the server starts without maps
    (holograms then fail until load_aberration_maps is called), so ARTIQ can still connect.
    """
    paths = [os.path.join(directory, f) for f in files]
    try:
        server.load_aberration_maps(*paths)
    except Exception as e:
        logger.error("Default aberration maps NOT loaded from %s: %s. Holograms need "
                     "load_aberration_maps() before use.", directory, e)
        return False
    logger.info("Default aberration maps loaded from %s", directory)
    return True

# RPC methods polled often; logged at DEBUG so they don't flood the log.
_QUIET_RPC_METHODS = {"ping", "get_status", "get_frame_counter",
                      "get_memory_status", "cache_status"}

_rpc_state = threading.local()
_rpc_counter = itertools.count(1)


def setup_logging(log_dir=DEFAULT_LOG_DIR, verbose=False):
    """Log to logs/dmd_server_<timestamp>.log and the console. Returns the log file path."""
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(
        log_dir, f"dmd_server_{time.strftime('%Y-%m-%d_%H-%M-%S')}.log"
    )
    fmt = logging.Formatter(
        "%(asctime)s.%(msecs)03d %(levelname)s:%(name)s:%(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(fmt)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    root.addHandler(file_handler)
    root.addHandler(console_handler)
    return log_file


def _array_summary(a):
    """One-line summary of an array: shape, dtype, ON pixels and md5 for binary frames."""
    a = np.asarray(a)
    if a.dtype == bool or a.dtype.kind in "ui":
        nonzero = int(np.count_nonzero(a))
        is_binary = a.dtype == bool or set(np.unique(a).tolist()) <= {0, 1, 255}
        if is_binary:
            # md5 of the packed ON/OFF bits, so bool and uint8*255 versions of
            # the same frame produce the same hash.
            digest = hashlib.md5(np.packbits(a != 0).tobytes()).hexdigest()[:8]
            pct = 100.0 * nonzero / a.size if a.size else 0.0
            return (f"array(shape={a.shape}, dtype={a.dtype}, on={nonzero} "
                    f"({pct:.2f}%), md5={digest})")
    digest = hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()[:8]
    if a.dtype.kind in "fc" and a.size:
        return (f"array(shape={a.shape}, dtype={a.dtype}, "
                f"min={np.min(np.real(a)):.4g}, max={np.max(np.real(a)):.4g}, md5={digest})")
    return f"array(shape={a.shape}, dtype={a.dtype}, md5={digest})"


def pack_frame(state):
    """Pack a binary DMD frame for RPC: 8 mirrors per byte (numpy.packbits, row-major, MSB first).

    Returns {"shape": [Ny, Nx], "bits": uint8 array}. sipyco sends numpy arrays as base64, so a
    2560x1600 frame travels as ~0.68 MB instead of a ~4M-element JSON list of booleans.
    """
    state = np.asarray(state, dtype=bool)
    return {"shape": list(state.shape), "bits": np.packbits(state)}


def unpack_frame(frame):
    """Inverse of pack_frame. Also accepts a plain 2D array or nested list (returned as bool array)."""
    if isinstance(frame, dict) and "bits" in frame:
        shape = tuple(int(n) for n in frame["shape"])
        bits = np.asarray(frame["bits"], dtype=np.uint8)
        return np.unpackbits(bits, count=shape[0] * shape[1]).reshape(shape).astype(bool)
    return np.asarray(frame, dtype=bool)


def _looks_like_image(v):
    """True for nested lists that are really 2D frames (e.g. dmd_state sent over RPC)."""
    try:
        return len(v) >= 64 and isinstance(v[0], (list, tuple, np.ndarray)) and len(v[0]) >= 64
    except TypeError:
        return False


def _fmt(v):
    """Format a value for the log: small values in full, large arrays summarized."""
    if isinstance(v, np.ndarray):
        return repr(v.tolist()) if v.size <= 16 else _array_summary(v)
    if isinstance(v, (list, tuple)):
        if _looks_like_image(v):
            return _array_summary(v)
        inner = ", ".join(_fmt(x) for x in v)
        if isinstance(v, tuple):
            return f"({inner},)" if len(v) == 1 else f"({inner})"
        return f"[{inner}]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k!r}: {_fmt(x)}" for k, x in v.items()) + "}"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.6g}"
    flut = getattr(v, "_obj", None)  # ct.byref(tFlutWrite)
    if flut is not None and hasattr(flut, "FrameNumbers"):
        n = flut.nSize
        return (f"byref(tFlutWrite(nOffset={flut.nOffset}, nSize={n}, "
                f"FrameNumbers={list(flut.FrameNumbers[:n])}))")
    return repr(v)


def _fmt_positions_um(positions):
    """Positions in micrometres, for per-frame readability."""
    return "[" + ", ".join(
        f"({p[0] * 1e6:.3f}, {p[1] * 1e6:.3f})" for p in positions
    ) + "] um"


def _rle(order):
    """Run-length encode a FLUT order as (start, end, frame) runs."""
    runs = []
    for i, f in enumerate(order):
        if runs and runs[-1][2] == f and runs[-1][1] == i - 1:
            runs[-1][1] = i
        else:
            runs.append([i, i, f])
    return runs


def _rpc_logged(func):
    """Log an RPC call: arguments (defaults applied), return value, duration, errors.

    Calls made from inside another server method are logged at DEBUG as
    internal calls, so the INFO log shows exactly what ARTIQ requested.
    """
    sig = inspect.signature(func)
    name = func.__name__

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        depth = getattr(_rpc_state, "depth", 0)
        is_rpc = depth == 0
        level = logging.DEBUG if (not is_rpc or name in _QUIET_RPC_METHODS) else logging.INFO
        call_id = next(_rpc_counter)
        tag = f"RPC #{call_id}" if is_rpc else f"  internal #{call_id}"

        if logger.isEnabledFor(level):
            try:
                bound = sig.bind(self, *args, **kwargs)
                bound.apply_defaults()
                arg_str = ", ".join(
                    f"{k}={_fmt(v)}" for k, v in bound.arguments.items() if k != "self"
                )
            except TypeError:
                arg_str = ", ".join([_fmt(a) for a in args] +
                                    [f"{k}={_fmt(v)}" for k, v in kwargs.items()])
            logger.log(level, "%s -> %s(%s)", tag, name, arg_str)

        _rpc_state.depth = depth + 1
        t0 = time.perf_counter()
        try:
            ret = func(self, *args, **kwargs)
        except Exception:
            dt = (time.perf_counter() - t0) * 1e3
            logger.exception("%s !! %s raised after %.1f ms", tag, name, dt)
            raise
        finally:
            _rpc_state.depth = depth
        dt = (time.perf_counter() - t0) * 1e3
        if logger.isEnabledFor(level):
            logger.log(level, "%s <- %s = %s  [%.1f ms]", tag, name, _fmt(ret), dt)
        return ret

    # Keep the real signature so sipyco's method docs still show argument names.
    wrapper.__signature__ = sig
    return wrapper


def _install_rpc_logging(cls):
    """Wrap every public method of cls with _rpc_logged."""
    for attr_name, attr in list(vars(cls).items()):
        if not attr_name.startswith("_") and inspect.isfunction(attr):
            setattr(cls, attr_name, _rpc_logged(attr))
    return cls


# Reverse map of ALP control/inquire type codes to names, for readable ALP logs.
# Only codes >= 2000 are used: control types live there and are unique, while
# small values (0, 1, ...) are shared by many constants.
_ALP_TYPE_NAMES = {}
if ALP_AVAILABLE:
    import ALP4 as _alp4_module
    for _n, _v in vars(_alp4_module).items():
        if _n.startswith("ALP_") and isinstance(_v, int) and _v >= 2000:
            _ALP_TYPE_NAMES.setdefault(_v, []).append(_n)

_ALP_TYPE_METHODS = {"DevInquire", "SeqInquire", "ProjInquire", "ProjInquireEx",
                     "DevControl", "DevControlEx", "ProjControl", "ProjControlEx",
                     "SeqControl"}


class _LoggedALP:
    """Proxy around the ALP4 object that logs every method call sent to the board."""

    def __init__(self, alp):
        object.__setattr__(self, "_alp_obj", alp)

    def __getattr__(self, name):
        attr = getattr(self._alp_obj, name)
        if name.startswith("_") or not callable(attr):
            return attr

        def call(*args, **kwargs):
            parts = [_fmt(a) for a in args] + [f"{k}={_fmt(v)}" for k, v in kwargs.items()]
            if name in _ALP_TYPE_METHODS:
                # Name the control type and (for Control calls) its value.
                for i in range(min(len(args), 2)):
                    if isinstance(args[i], int) and args[i] in _ALP_TYPE_NAMES:
                        parts[i] = "/".join(_ALP_TYPE_NAMES[args[i]])
            logger.info("ALP -> %s(%s)", name, ", ".join(parts))
            ret = attr(*args, **kwargs)
            if ret is not None:
                logger.info("ALP <- %s = %s", name, _fmt(ret))
            return ret

        return call

    def __setattr__(self, name, value):
        setattr(self._alp_obj, name, value)


# ==========================================
# Hologram Cache
# ==========================================

class HologramCache:
    """In-memory cache for computed holograms keyed by parameters."""

    def __init__(self):
        self._store = {}

    def _make_key(self, positions, beam_waist, method, aberration_hash, params=()):
        # params: the method parameters that change the hologram (e.g. N for "ifta", r for
        # "random"), so different settings never return each other's frames. aberration_hash
        # also encodes the double-pass convention and the FP geometry.
        pos_tuple = tuple(sorted(tuple(p) for p in positions))
        return (pos_tuple, beam_waist, method, aberration_hash, tuple(params))

    def get(self, positions, beam_waist, method, aberration_hash, params=()):
        key = self._make_key(positions, beam_waist, method, aberration_hash, params)
        return self._store.get(key, None)

    def put(self, positions, beam_waist, method, aberration_hash, state, params=()):
        key = self._make_key(positions, beam_waist, method, aberration_hash, params)
        self._store[key] = state

    def clear(self):
        self._store.clear()

    def drop_methods(self, methods):
        """Remove the entries computed with any of `methods`; returns how many were removed."""
        keys = [k for k in self._store if k[2] in methods]
        for k in keys:
            del self._store[k]
        return len(keys)

    @property
    def entries(self):
        return len(self._store)

    @property
    def memory_bytes(self):
        total = 0
        for v in self._store.values():
            total += v.nbytes if hasattr(v, 'nbytes') else 0
        return total


# ==========================================
# Secondary Grating Generator
# ==========================================

def secondary_grating_window(center_row, width, center_col, length):
    """Row and column slices of the secondary-grating window; it must lie inside the FP hologram."""
    r0 = int(center_row) - int(width) // 2
    r1 = r0 + int(width)
    c0, c1 = int(center_col) - int(length), int(center_col) + int(length)
    if not (0 <= r0 < r1 <= DMD_NY and 0 <= c0 < c1 <= FP_NX):
        raise ValueError(
            f"secondary grating window rows {r0}:{r1}, columns {c0}:{c1} must lie inside the FP "
            f"hologram region (rows 0:{DMD_NY}, columns 0:{FP_NX})")
    return slice(r0, r1), slice(c0, c1)


class SecondaryGratingGenerator:
    """Secondary grating for crosstalk suppression, inside the FP hologram region.

    phase_in is the same double-pass aberration phase as the main hologram (1600 x 1960).
    generate() returns a 1600 x 1960 bool array that is OFF outside the window.
    """

    def __init__(self, amplitude, periodicity, phase_in, phase_out,
                 center_row, width, center_col, length, negative_order=NEGATIVE_ORDER):
        self.amplitude = amplitude
        self.periodicity = periodicity
        self.negative_order = negative_order
        self.phase_in = phase_in
        self.phase_out = phase_out
        self.rows, self.cols = secondary_grating_window(center_row, width, center_col, length)

    def generate(self):
        """Compute the secondary grating binary state (FP region, 1600 x 1960)."""
        dmd = make_fp_dmd(periodicity=self.periodicity, negative_order=self.negative_order)
        dmd.set_dmd_grating_state(
            amp=self.amplitude,
            phase_in=self.phase_in,
            phase_out=self.phase_out,
            method='random'
        )
        output = np.zeros(FP_SHAPE, dtype=bool)
        output[self.rows, self.cols] = dmd.dmd_state[self.rows, self.cols]
        return output


# ==========================================
# DMD Server
# ==========================================

class DMDServer:
    """
    NDSP server for the Vialux DLP9000XUV DMD.

    Exposes RPC methods for hologram computation, frame upload,
    sequence control, aberration management, and diagnostics.
    """

    MAX_UINT8 = 255
    WAVELENGTH = WAVELENGTH
    DEFAULT_FOCAL_LENGTH = FOCAL_LENGTH
    DEFAULT_PERIODICITY = PERIODICITY
    DEFAULT_THETA = THETA

    def __init__(self, alp_lib_dir=DEFAULT_ALP_LIB_DIR):
        self._alp_lib_dir = alp_lib_dir
        # Internal state
        self._mode = "idle"
        self._n_loaded_frames = 0
        self._loaded_frame_labels = []
        self._flut_enabled = False
        self._flut_entries = 0
        self._frame_counter = 0
        self._synch_config = None

        # Aberration maps
        self._phi_zeroth = None
        self._phi_first = None
        self._phi_second = None
        self._aberration = None        # -phi0 - phi1 + phi2, float32, 1600 x 1960
        self._input_profile = None     # exp(1j * aberration), complex64, 1600 x 1960
        self._aberration_hash = None
        self._aberration_paths = {}
        self._fp_dmd = None            # pySLM2 FP model, built on first use

        # Secondary grating config
        self._secondary_grating_config = None

        # Double-pass pupil config
        self._pupil_config = None

        # All ion sites of the chain (addressed or not), needed by "v2_fast" / "v2_deep"
        self._ion_sites = None

        # Cache
        self._cache = HologramCache()

        # ALP hardware
        self._alp = None
        self._resolution = (DMD_NX, DMD_NY)  # (Nx, Ny)
        self._memory_capacity = 0

        # Initialize hardware
        self._init_hardware()

    # ==========================================
    # Task 2: Hardware Initialization
    # ==========================================

    def _init_hardware(self):
        """Initialize the Vialux ALP board."""
        if not ALP_AVAILABLE:
            logger.warning("ALP4lib not available. Running in SIMULATION mode "
                           "(no ALP calls will be made).")
            self._resolution = (DMD_NX, DMD_NY)
            self._memory_capacity = 16000
            return

        try:
            logger.info("ALP library dir: %s", self._alp_lib_dir)
            self._alp = _LoggedALP(ALP4(version='4.3', libDir=self._alp_lib_dir))
            self._alp.Initialize()

            nx = self._alp.DevInquire(ALP_DEV_DISPLAY_WIDTH)
            ny = self._alp.DevInquire(ALP_DEV_DISPLAY_HEIGHT)
            self._resolution = (nx, ny)
            self._memory_capacity = self._alp.DevInquire(ALP_AVAIL_MEMORY)

            logger.info("ALP board initialized: %dx%d, %d frames available",
                        nx, ny, self._memory_capacity)
            if (nx, ny) != (DMD_NX, DMD_NY):
                logger.error("ALP reports %dx%d mirrors, but holograms are built for %dx%d; "
                             "hologram frames will be refused.", nx, ny, DMD_NX, DMD_NY)

        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize ALP board: {e}. "
                "Check USB connection and Vialux drivers."
            )

    def _cleanup_sequence(self):
        """Free the last allocated sequence to avoid memory leaks."""
        if self._alp is not None and self._alp._lastDDRseq is not None:
            try:
                self._alp.Halt()
                self._alp.FreeSeq()
            except Exception:
                pass

    # ==========================================
    # Task 2 & 10: Lifecycle & Diagnostics
    # ==========================================

    def ping(self):
        """Check server responsiveness."""
        return True

    def get_device_info(self):
        """Return hardware identification."""
        return {
            "resolution": list(self._resolution),
            "Nx": self._resolution[0],
            "Ny": self._resolution[1],
            "memory_capacity_frames": self._memory_capacity,
            "hardware_connected": self._alp is not None,
            "pixel_size_um": PIXEL_PITCH * 1e6,
            "model": "DLP9000XUV",
            "controller": "Vialux ALP 4.3",
            "wavelength_nm": WAVELENGTH * 1e9,
            "focal_length_mm": FOCAL_LENGTH * 1e3,
            "periodicity": PERIODICITY,
            "theta_rad": THETA,
            "negative_order": NEGATIVE_ORDER,
            "double_pass": True,
            "hologram_model_shape": list(FP_SHAPE),
            "hologram_columns": [0, FP_NX],
            "ip1_columns": [IP1_COL_START, DMD_NX],
        }

    def get_memory_status(self):
        """Return DDR memory capacity and availability."""
        if self._alp is not None:
            available = self._alp.DevInquire(ALP_AVAIL_MEMORY)
        else:
            available = self._memory_capacity - self._n_loaded_frames
        return {
            "total_frames": self._memory_capacity,
            "available_frames": available,
            "loaded_frames": self._n_loaded_frames,
        }

    def get_status(self):
        """Return current operating status."""
        status = {
            "mode": self._mode,
            "n_loaded_frames": self._n_loaded_frames,
            "flut_enabled": self._flut_enabled,
            "flut_entries": self._flut_entries,
            "frame_counter": self._frame_counter,
            "hardware_connected": self._alp is not None,
            "aberration_loaded": self._aberration is not None,
            "phi_second_loaded": self._phi_second is not None,
            "aberration_convention": ABERRATION_CONVENTION,
            "secondary_grating_enabled": self._secondary_grating_config is not None,
            "double_pass_pupil_enabled": self._pupil_config is not None,
            "cache_entries": self._cache.entries,
            "n_ion_sites": None if self._ion_sites is None else len(self._ion_sites),
            "synch_config": self._synch_config,
        }
        if self._alp is not None:
            try:
                raw_temp = self._alp.DevInquire(ALP_PCB_TEMPERATURE)
                status["temperature_C"] = raw_temp / 256.0
            except Exception:
                status["temperature_C"] = None
        return status

    def get_frame_counter(self):
        """Return the number of trigger-advances since last arm."""
        return self._frame_counter

    def halt(self):
        """Stop any active sequence."""
        if self._alp is not None:
            self._alp.Halt()
        self._mode = "idle"
        return True

    def close(self):
        """Cleanly shut down hardware."""
        if self._alp is not None:
            try:
                self._alp.Halt()
                if self._alp._lastDDRseq is not None:
                    self._alp.FreeSeq()
                self._alp.Free()
            except Exception as e:
                logger.error("Shutdown error: %s", e)
            self._alp = None
        self._mode = "idle"
        logger.info("DMD server shut down.")

    # ==========================================
    # Task 3: Static Display
    # ==========================================

    def display_static(self, dmd_state=None):
        """Display a single static frame (alignment mode). dmd_state: a full 1600 x 2560 frame
        (packed or not); None shows the OFF frame. The frame is shown as given: no pupil is added."""
        dmd_state = self._off_state() if dmd_state is None else self._check_frame(unpack_frame(dmd_state))
        if self._alp is None:
            self._mode = "displaying"
            return True

        self._cleanup_sequence()
        self._alp.SeqAlloc(nbImg=1, bitDepth=1)
        self._alp.SeqControl(ALP_BIN_MODE, ALP_BIN_UNINTERRUPTED)
        self._alp.SeqPut(imgData=dmd_state.astype(np.uint8) * self.MAX_UINT8)
        self._alp.SetTiming()
        self._alp.Run(loop=True)

        self._mode = "displaying"
        self._n_loaded_frames = 1
        self._loaded_frame_labels = [_array_summary(dmd_state)]
        return True

    def display_number(self, index):
        """Display a numbered test pattern."""
        if PYSLM2_AVAILABLE:
            from pySLM2.util.sample import number_image
            img = number_image(index, self._resolution[0], self._resolution[1])
            return self.display_static(img)
        else:
            # Fallback: create simple pattern
            state = np.zeros((self._resolution[1], self._resolution[0]), dtype=bool)
            # Draw the number as a block in the center
            cy, cx = self._resolution[1] // 2, self._resolution[0] // 2
            state[cy - 50:cy + 50, cx - 50:cx + 50] = True
            return self.display_static(state)

    # ==========================================
    # Task 4: Aberration Map Management
    # ==========================================

    def load_aberration_maps(self, phi_zeroth_path, phi_first_path, phi_second_path=None):
        """
        Load the aberration phase maps (radians, .npy) from local paths on the server PC.

        Every map must have shape (1600, 1960): the FP hologram region, columns 0:1960. The
        hologram input phase is -phi0 - phi1 + phi2 (double pass). Without phi_second_path,
        phi2 = 0 and a warning is logged. The server runs as SYSTEM, so use local paths
        (C:\\...), not mapped drives such as Z:. Nothing changes if any map is rejected.
        """
        paths = {"phi_zeroth": phi_zeroth_path, "phi_first": phi_first_path,
                 "phi_second": phi_second_path or None}
        maps = {}
        for name, path in paths.items():
            if path is None:
                maps[name] = None
                continue
            if not os.path.exists(path):
                raise FileNotFoundError(f"{name} not found: {path}")
            maps[name] = np.load(path)
        self._set_maps(maps["phi_zeroth"], maps["phi_first"], maps["phi_second"], paths)
        return True

    def set_aberration_maps(self, phi_zeroth, phi_first, phi_second=None):
        """Set the aberration maps from arrays (radians, each (1600, 1960)); see load_aberration_maps."""
        self._set_maps(phi_zeroth, phi_first, phi_second,
                       {"phi_zeroth": "memory", "phi_first": "memory",
                        "phi_second": None if phi_second is None else "memory"})
        return True

    @staticmethod
    def _check_map(name, phi):
        """Return phi as float32 after checking it is a finite real (1600, 1960) array."""
        phi = np.asarray(phi)
        if phi.shape != FP_SHAPE:
            raise ValueError(
                f"{name} has shape {phi.shape}; every aberration map must be {FP_SHAPE} "
                f"(the FP hologram region, columns 0:{FP_NX} of the DMD)")
        if not np.isrealobj(phi):
            raise ValueError(f"{name} must be a real phase map in radians, got dtype {phi.dtype}")
        phi = phi.astype(np.float32)
        if not np.all(np.isfinite(phi)):
            raise ValueError(f"{name} contains NaN or infinite values")
        return phi

    def _set_maps(self, phi_zeroth, phi_first, phi_second, paths):
        """Check all maps first, then store them, the double-pass input profile and its hash."""
        phi0 = self._check_map("phi_zeroth", phi_zeroth)
        phi1 = self._check_map("phi_first", phi_first)
        phi2 = None if phi_second is None else self._check_map("phi_second", phi_second)

        self._phi_zeroth, self._phi_first, self._phi_second = phi0, phi1, phi2
        self._aberration_paths = paths
        aberration = -phi0 - phi1
        if phi2 is None:
            logger.warning("phi_second not loaded: using phi2 = 0, input phase = -phi0 - phi1. "
                           "Load phi_second for the full double-pass correction.")
        else:
            aberration = aberration + phi2
        self._aberration = aberration.astype(np.float32)
        self._input_profile = np.exp(1j * self._aberration).astype(np.complex64)
        # The hash covers the convention and the combined phase, so frames from another
        # convention, geometry or map set are never returned from the cache.
        self._aberration_hash = hashlib.md5(
            ABERRATION_CONVENTION.encode() + self._aberration.tobytes()).hexdigest()[:12]
        self._cache.clear()
        logger.info("Aberration maps loaded (%s). phi2 %s. Hash: %s", ABERRATION_CONVENTION,
                    "loaded" if phi2 is not None else "NOT loaded (0)", self._aberration_hash)

    def get_aberration_info(self):
        """Return info about loaded aberration maps."""
        info = {
            "loaded": self._aberration is not None,
            "paths": self._aberration_paths,
            "hash": self._aberration_hash,
            "convention": ABERRATION_CONVENTION,
            "expected_shape": list(FP_SHAPE),
        }
        if self._aberration is not None:
            info["phi_zeroth_shape"] = list(self._phi_zeroth.shape)
            info["phi_first_shape"] = list(self._phi_first.shape)
            info["phi_second_shape"] = list(self._phi_second.shape) if self._phi_second is not None else None
            info["phi_second_loaded"] = self._phi_second is not None
        return info

    # ==========================================
    # OFF State (all mirrors off)
    # ==========================================

    @staticmethod
    def _is_off_marker(p):
        """True if p is the OFF marker (None, None). Accepts list too, since RPC turns tuples into lists."""
        return (
            isinstance(p, (list, tuple)) and len(p) == 2
            and p[0] is None and p[1] is None
        )

    def _is_off_frame(self, positions):
        """
        True if a frame's positions request the OFF state.

        Accepted forms: (None, None) or [(None, None), ...].
        Mixing (None, None) with real positions in one frame raises ValueError.
        """
        if self._is_off_marker(positions):
            return True
        if isinstance(positions, (list, tuple)) and len(positions) > 0:
            n_off = sum(1 for p in positions if self._is_off_marker(p))
            if n_off == len(positions):
                return True
            if n_off > 0:
                raise ValueError(
                    "Frame mixes (None, None) OFF marker with real positions: "
                    f"{positions}. Use (None, None) alone for an OFF frame."
                )
        return False

    def _off_state(self):
        """Return an all-mirrors-off DMD state (Ny x Nx bool zeros, 1600 x 2560)."""
        return np.zeros((self._resolution[1], self._resolution[0]), dtype=bool)

    def _check_frame(self, state):
        """Raise ValueError unless state is a full (Ny, Nx) = (1600, 2560) frame."""
        expected = (self._resolution[1], self._resolution[0])
        if state.shape != expected:
            raise ValueError(f"DMD frame has shape {state.shape}, expected the full frame {expected}")
        return state

    # ==========================================
    # Task 5: Hologram Computation
    # ==========================================

    def compute_hologram(self, positions, beam_waist=15e-6, method="random",
                         N=None, r=10, double_pass=True, packed=True, s=None):
        """
        Compute a binary hologram for the given ion positions (always double pass).

        The hologram is computed on a 1600 x 1960 model of the FP region with input phase
        -phi0 - phi1 + phi2 and placed in columns 0:1960 of the 1600 x 2560 frame. Columns
        1960:2560 are OFF, except the IP1 pupil (columns 2060:2560) when one is configured with
        configure_double_pass_pupil. A configured secondary grating is added inside the FP region.

        Parameters
        ----------
        positions : list of (x, y) tuples in meters, x along the ion chain (the lab's chain axis "Y";
            send a chain as [(x_i, 0.0), ...]); see "Ion positions" at the top of this file
        beam_waist : float, beam waist in meters
        method : "ifta", "gradient", "random", "v2_fast", "v2_deep", "v2_fast_graph", "v2_deep_graph",
            "v2_fast_active" or "v2_deep_active"
            "v2_fast" / "v2_deep" are the unified ion-addressing solvers of pySLM2 (lowest crosstalk;
            ~1.5 s / ~2.5 s per hologram on the GPU). They need every ion site of the chain, set once
            with set_ion_sites(); positions must be a subset of those sites. Use "v2_deep" for
            holograms prepared before a run and "v2_fast" when frames are recomputed during a run.
            "v2_fast_graph" / "v2_deep_graph" are the same solvers with a faster GPU loop (pySLM2
            precision="fp16_graph": the annealing loop runs as one CUDA graph). Same quality within
            seed scatter, but the frames are not bit-identical to "v2_fast" / "v2_deep".
            "v2_fast_active" / "v2_deep_active" are the same solvers with the active-set loop (pySLM2
            precision="fp16_active": only the mirrors that are not yet saturated are updated);
            ~0.4 s / ~0.6 s per hologram in simulation. Frames are not bit-identical to the other
            variants; see the README for the quality comparison.
        N : int, iterations ("ifta", default 2000) or steps ("gradient", default 500); for
            "v2_fast" / "v2_deep" the annealing steps (default 2000 / 3500; normally leave None)
        r : int, random method steepness
        double_pass : kept for backward compatibility only. The optics are always double pass,
            so every hologram uses the double-pass path; double_pass=False is ignored with a warning.
        s : float, target field scale for "ifta" (default 1.0) and "gradient" (default 1.3);
            for "v2_fast" / "v2_deep" leave None (1.3)
        packed : bool
            True (default): return the frame packed 8 mirrors per byte,
            {"shape": [1600, 2560], "bits": uint8 array} (see pack_frame).
            Decode with np.unpackbits(f["bits"], count=1600*2560).reshape(f["shape"]).astype(bool).
            False: return a nested list of bools (slow: ~4M elements over RPC).

        Returns
        -------
        dmd_state : dict (packed=True) or nested list of bool (packed=False), shape (1600, 2560)

        If positions is (None, None) (or [(None, None)]), returns the OFF
        state with all mirrors off.
        """
        if not double_pass:
            logger.warning("compute_hologram(double_pass=False) ignored: the optics are always double "
                           "pass, so the double-pass hologram (-phi0 - phi1 + phi2) is returned.")
        state, _ = self._get_state(positions, beam_waist, method, N, r, s)
        return pack_frame(state) if packed else state.tolist()

    def _get_state(self, positions, beam_waist=15e-6, method="random", N=None, r=10, s=None):
        """
        One full 1600 x 2560 frame, from the cache or computed. The single hologram path for
        compute_hologram, prepare_ion_sequence and prepare_flut_sequence.

        Returns (state, source) with source "OFF", "cache-hit" or "computed".
        """
        N, s = self._method_defaults(method, N, s)
        if self._is_off_frame(positions):
            return self._off_state(), "OFF"
        if len(positions) == 0:
            raise ValueError("positions list cannot be empty")
        if self._input_profile is None:
            raise RuntimeError("Aberration maps not loaded. Call load_aberration_maps() first.")

        params = self._cache_params(method, N, r, s)
        cached = self._cache.get(positions, beam_waist, method, self._aberration_hash, params)
        if cached is not None:
            return cached, "cache-hit"

        fp_state = self._compute_fp_state(positions, beam_waist, method, N, r, s)
        if self._secondary_grating_config is not None:
            fp_state = np.logical_or(fp_state, self._generate_secondary_grating())
        state = self._full_frame(fp_state)
        self._cache.put(positions, beam_waist, method, self._aberration_hash, state, params)
        return state, "computed"

    def _fp_model(self):
        """The 1600 x 1960 pySLM2 FP model, built once and reused (all solvers overwrite dmd_state)."""
        if self._fp_dmd is None:
            self._fp_dmd = make_fp_dmd()
        return self._fp_dmd

    def _compute_fp_state(self, positions, beam_waist, method, N, r, s):
        """Run the solver on the FP model; returns a 1600 x 1960 bool array."""
        dmd = self._fp_model()
        input_profile = self._input_profile

        if method in self.ION_METHODS:
            sites, addressed = self._addressed_sites(positions, beam_waist)
            extra = {}
            if N is not None:
                extra["N"] = int(N)
            if s is not None:
                extra["s"] = float(s)
            lib_method = method
            if method in self.GRAPH_METHODS:
                lib_method = method[:-len("_graph")]
                extra["precision"] = "fp16_graph"
            elif method in self.ACTIVE_METHODS:
                lib_method = method[:-len("_active")]
                extra["precision"] = "fp16_active"
            dmd.calculate_dmd_state(input_profile, None, method=lib_method, positions=sites,
                                    addressed=addressed, beam_waist=beam_waist, **extra)
            info = dmd.last_solve_info
            logger.info("%s hologram: %d of %d sites, %.2f s (phase %.2f, main %.2f, refine %.2f), %d flips",
                        method, len(addressed), len(sites), info["times"]["total"], info["times"]["phase"],
                        info["times"]["main"], info["times"]["refine"], info["flips"])
        else:
            # Target: sum of Gaussians at the positions, rotated for the 45 degree DMD mounting
            # (x along the chain ends up perpendicular to the diffraction-order separation).
            output_profile = None
            for pos in positions:
                spot = HermiteGaussian(-pos[0], -pos[1], 1, beam_waist, n=0, m=0)
                output_profile = spot if output_profile is None else output_profile + spot
            output_profile = output_profile.rotate(-np.pi / 4)

            if method in ("ifta", "gradient"):
                x0, y0 = dmd.first_order_origin
                signal_window = RectangularWindowRectangle(-x0, -y0, 2000e-6, 500e-6)
                dmd.calculate_dmd_state(input_profile, output_profile, method=method,
                                        signal_window=signal_window, N=N, s=s)
            else:
                dmd.calculate_dmd_state(input_profile, output_profile, method="random", r=r)

        return np.array(dmd.dmd_state, dtype=bool, copy=True)

    def _full_frame(self, fp_state):
        """FP hologram in columns 0:1960 of a 1600 x 2560 frame, plus the IP1 pupil if configured."""
        state = embed_fp(fp_state)
        if self._pupil_config is not None:
            state = self._apply_pupil(state)
        return state

    # ==========================================
    # Ion sites (for "v2_fast" / "v2_deep")
    # ==========================================

    def set_ion_sites(self, sites):
        """
        Set every ion site of the chain, addressed or not, as a list of (x, y) in meters.

        Same coordinates as the positions given to compute_hologram: x along the ion chain (the
        lab's chain axis "Y"), so a chain is [(x_i, 0.0), ...] (before the 45 degree
        rotation). "v2_fast" and "v2_deep" keep these sites dark except the addressed ones,
        so all sites must be listed. Pass None to clear.
        """
        if sites is None:
            self._cache.drop_methods(self.ION_METHODS)
            self._ion_sites = None
            return True
        sites = [(float(x), float(y)) for x, y in sites]
        if len(sites) < 2:
            raise ValueError("set_ion_sites needs at least two sites (one addressed, one dark)")
        if sites != self._ion_sites:
            n = self._cache.drop_methods(self.ION_METHODS)   # v2 frames depend on the dark sites
            if n:
                logger.info("Dropped %d cached v2 frames computed for the previous ion sites", n)
        self._ion_sites = sites
        logger.info("Ion sites set: %d sites %s", len(sites), _fmt_positions_um(sites))
        return True

    def get_ion_sites(self):
        """Return the ion sites set with set_ion_sites (list of [x, y] in meters) or None."""
        return None if self._ion_sites is None else [list(p) for p in self._ion_sites]

    def _addressed_sites(self, positions, beam_waist):
        """Map positions onto the stored ion sites. Returns (sites, sorted addressed indices)."""
        if self._ion_sites is None:
            raise RuntimeError("v2_fast / v2_deep need the ion sites: call set_ion_sites() first")
        sites = np.asarray(self._ion_sites, dtype=float)
        tol = 0.1 * float(beam_waist)
        addressed = []
        for p in positions:
            d = np.hypot(sites[:, 0] - float(p[0]), sites[:, 1] - float(p[1]))
            i = int(np.argmin(d))
            if d[i] > tol:
                raise ValueError(f"position {tuple(p)} is not one of the ion sites set with set_ion_sites()")
            addressed.append(i)
        if len(set(addressed)) != len(addressed):
            raise ValueError(f"positions {positions} repeat an ion site")
        if len(addressed) == len(sites):
            raise ValueError("v2_fast / v2_deep need at least one non-addressed ion site")
        return self._ion_sites, sorted(addressed)

    METHODS = ("ifta", "gradient", "random", "v2_fast", "v2_deep", "v2_fast_graph", "v2_deep_graph",
               "v2_fast_active", "v2_deep_active")
    ION_METHODS = ("v2_fast", "v2_deep", "v2_fast_graph", "v2_deep_graph", "v2_fast_active", "v2_deep_active")
    GRAPH_METHODS = ("v2_fast_graph", "v2_deep_graph")   # pySLM2 precision="fp16_graph"
    ACTIVE_METHODS = ("v2_fast_active", "v2_deep_active")   # pySLM2 precision="fp16_active"
    # Default (N, s) per method. "gradient" reaches the quality of IFTA N = 2000 in 150-500 steps
    # (docs/hologram_computation.md, Section 5); IFTA keeps its original defaults.
    METHOD_DEFAULTS = {"ifta": (2000, 1.0), "gradient": (500, 1.3)}

    @classmethod
    def _method_defaults(cls, method, N, s):
        """Check the method name and fill in N and s when they are None."""
        if method not in cls.METHODS:
            raise ValueError(f"unknown method {method!r}; use one of {cls.METHODS}")
        if method in cls.METHOD_DEFAULTS:
            dN, ds = cls.METHOD_DEFAULTS[method]
            N = dN if N is None else int(N)
            s = ds if s is None else float(s)
        return N, s

    @classmethod
    def _cache_params(cls, method, N, r, s=None):
        """Method parameters that change the hologram (part of the cache key).

        The double-pass convention and FP geometry are in the aberration hash, the other part of
        the key; the pupil and secondary-grating settings clear the cache when they change.
        """
        N, s = cls._method_defaults(method, N, s)
        if method in cls.METHOD_DEFAULTS:
            return (int(N), float(s))
        if method in cls.ION_METHODS:
            return (N, s)
        return (float(r),)

    # ==========================================
    # Task 6: Cache Management
    # ==========================================

    def clear_cache(self):
        """Clear the hologram cache."""
        self._cache.clear()
        return True

    def cache_status(self):
        """Return cache statistics."""
        return {
            "entries": self._cache.entries,
            "memory_bytes": self._cache.memory_bytes,
        }

    # ==========================================
    # Task 7: Frame Upload
    # ==========================================

    def upload_single(self, dmd_state):
        """Upload and display a single frame (static, master mode)."""
        return self.display_static(dmd_state)

    def upload_sequence(self, dmd_states):
        """
        Upload multiple frames and configure for TTL-triggered playback.

        Parameters
        ----------
        dmd_states : list of frames (each 1600x2560): 2D bool arrays / nested lists,
            or packed frames from pack_frame / compute_hologram (recommended over RPC:
            a list of unpacked frames exceeds sipyco's 4 MB request limit)
        """
        dmd_states = [self._check_frame(unpack_frame(s)) for s in dmd_states]
        n_frames = len(dmd_states)

        # Remember a short label per loaded frame for FLUT logging.
        self._loaded_frame_labels = []
        for s in dmd_states:
            s = np.asarray(s)
            label = _array_summary(s)
            if not np.any(s):
                label = "OFF " + label
            self._loaded_frame_labels.append(label)

        if self._alp is None:
            self._n_loaded_frames = n_frames
            self._mode = "armed"
            self._frame_counter = 0
            return {"n_frames": n_frames, "mode": "armed (simulation)"}

        # Check memory
        available = self._alp.DevInquire(ALP_AVAIL_MEMORY)
        if n_frames > available:
            raise RuntimeError(
                f"Not enough DDR memory: requested {n_frames} frames, "
                f"only {available} available."
            )

        self._cleanup_sequence()

        # Allocate and upload
        self._alp.SeqAlloc(nbImg=n_frames, bitDepth=1)
        self._alp.SeqControl(ALP_BIN_MODE, ALP_BIN_UNINTERRUPTED)

        # Concatenate all frames
        concat = np.concatenate(
            [np.asarray(s, dtype=np.uint8) * self.MAX_UINT8 for s in dmd_states]
        )
        self._alp.SeqPut(imgData=concat)

        # Configure slave mode
        self._alp.ProjControl(ALP_PROJ_MODE, ALP_SLAVE)
        self._alp.DevControl(ALP_TRIGGER_EDGE, ALP_EDGE_RISING)
        self._alp.SetTiming(pictureTime=self._alp.SeqInquire(ALP_MIN_PICTURE_TIME))
        self._alp.Run()

        self._n_loaded_frames = n_frames
        self._mode = "armed"
        self._frame_counter = 0
        self._flut_enabled = False

        return {"n_frames": n_frames, "mode": "armed"}

    # ==========================================
    # Task 8: FLUT Programming
    # ==========================================

    def program_flut(self, frame_order):
        """
        Program the Frame Look-Up Table for non-linear playback.

        Parameters
        ----------
        frame_order : list of int, frame indices in desired playback order
        """
        # Validate
        if len(frame_order) > 4096:
            raise ValueError(
                f"FLUT supports max 4096 entries, got {len(frame_order)}"
            )
        for idx in frame_order:
            if idx >= self._n_loaded_frames or idx < 0:
                raise ValueError(
                    f"Invalid frame index {idx}. "
                    f"Only {self._n_loaded_frames} frames loaded (0–{self._n_loaded_frames - 1})."
                )

        # Log the playback order as trigger runs -> frame, so it can be checked
        # against the frame table logged when the frames were built.
        logger.info("FLUT playback (%d entries, %d loaded frames):",
                    len(frame_order), self._n_loaded_frames)
        for start, end, frame in _rle(frame_order):
            trig = f"trigger {start}" if start == end else f"triggers {start}-{end}"
            label = (self._loaded_frame_labels[frame]
                     if frame < len(self._loaded_frame_labels) else "")
            logger.info("  %-18s -> frame %3d  %s", trig, frame, label)

        if self._alp is None:
            self._flut_enabled = True
            self._flut_entries = len(frame_order)
            self._mode = "armed"
            self._frame_counter = 0
            return {"flut_entries": len(frame_order), "mode": "armed (simulation)"}

        # Must halt before reprogramming
        self._alp.Halt()

        # Enable FLUT 9-bit mode
        self._alp.SeqControl(ALP_FLUT_MODE, ALP_FLUT_9BIT)
        self._alp.SeqControl(ALP_FLUT_ENTRIES9, len(frame_order))

        # Build FLUT struct
        flut = tFlutWrite()
        flut.nOffset = 0
        flut.nSize = len(frame_order)
        for i, frame_idx in enumerate(frame_order):
            flut.FrameNumbers[i] = frame_idx

        # Write FLUT (NOTE: requires patched ProjControlEx in ALP4lib)
        self._alp.ProjControlEx(ALP_FLUT_WRITE_9BIT, ct.byref(flut))

        # Re-arm slave mode
        self._alp.ProjControl(ALP_PROJ_MODE, ALP_SLAVE)
        self._alp.DevControl(ALP_TRIGGER_EDGE, ALP_EDGE_RISING)
        self._alp.SetTiming(pictureTime=self._alp.SeqInquire(ALP_MIN_PICTURE_TIME))
        self._alp.Run()

        self._flut_enabled = True
        self._flut_entries = len(frame_order)
        self._mode = "armed"
        self._frame_counter = 0

        return {"flut_entries": len(frame_order), "mode": "armed"}

    # ==========================================
    # Task 9: Slave Mode & Synch
    # ==========================================

    def arm_slave_mode(self, trigger_edge="rising"):
        """Arm the DMD in slave mode waiting for TTL triggers."""
        if self._alp is None:
            self._mode = "armed"
            return True

        edge = ALP_EDGE_RISING if trigger_edge == "rising" else ALP_EDGE_FALLING
        self._alp.ProjControl(ALP_PROJ_MODE, ALP_SLAVE)
        self._alp.DevControl(ALP_TRIGGER_EDGE, edge)
        self._alp.SetTiming(pictureTime=self._alp.SeqInquire(ALP_MIN_PICTURE_TIME))
        self._alp.Run()

        self._mode = "armed"
        self._frame_counter = 0
        return True

    def configure_synch_output(self, pulse_width=10, polarity="high"):
        """Configure the Synch OUT BNC signal."""
        if self._alp is not None:
            pol = ALP_LEVEL_HIGH if polarity == "high" else ALP_LEVEL_LOW
            self._alp.DevControl(ALP_SYNCH_POLARITY, pol)
            self._alp.SetTiming(synchPulseWidth=pulse_width)

        self._synch_config = {"pulse_width_us": pulse_width, "polarity": polarity}
        return True

    # ==========================================
    # Task 11: Batch Preparation
    # ==========================================

    def _build_frames(self, ion_positions_list, beam_waist, method, N, r, s=None):
        """
        Build one DMD state per entry of ion_positions_list and log a frame table.

        Every frame goes through _get_state, the same double-pass path as compute_hologram.
        Returns (states, sources); sources[i] is "OFF", "cache-hit" or "computed".
        """
        states = []
        sources = []
        for positions in ion_positions_list:
            state, source = self._get_state(positions, beam_waist, method, N, r, s)
            states.append(state)
            sources.append(source)

        logger.info("Frame table (%d frames, beam_waist=%.3g m, method=%s, aberration=%s, %s, phi2 %s, "
                    "IP1 pupil %s):", len(states), beam_waist, method, self._aberration_hash,
                    ABERRATION_CONVENTION, "loaded" if self._phi_second is not None else "NOT loaded (0)",
                    "on" if self._pupil_config is not None else "off")
        for i, (positions, state, source) in enumerate(zip(ion_positions_list, states, sources)):
            if source == "OFF":
                pos_str = "(None, None) -> all mirrors off"
            else:
                pos_str = f"{len(positions)} ion(s) {_fmt_positions_um(positions)}"
            logger.info("  frame[%3d] %-9s %s  %s", i, source, pos_str, _array_summary(state))
        return states, sources

    def prepare_ion_sequence(self, ion_positions_list, beam_waist=15e-6, method="random", N=None, r=10, s=None):
        """
        Compute and upload holograms for a list of ion position sets.

        Parameters
        ----------
        ion_positions_list : list of lists of (x, y) tuples
            Each entry is the set of ion positions for one frame.
            An entry of (None, None) (or [(None, None)]) gives an OFF frame
            with all mirrors off.
        beam_waist : float
        method : "ifta", "gradient", "random" or one of the v2 methods (N, r and s as for
            compute_hologram; the v2 methods need set_ion_sites() first)

        Every frame is the double-pass hologram of compute_hologram (FP region columns 0:1960,
        input phase -phi0 - phi1 + phi2, IP1 pupil when configured).

        Returns
        -------
        dict with n_frames, n_off_frames, prep_time_seconds, cache_hits, cache_misses
        """
        t_start = time.time()
        states, sources = self._build_frames(
            ion_positions_list, beam_waist, method, N, r, s
        )
        cache_hits = sources.count("cache-hit")
        cache_misses = sources.count("computed")
        n_off_frames = sources.count("OFF")

        # Upload
        self.upload_sequence(states)
        logger.info("Sequence armed: %d frames play in upload order, one per trigger.",
                    len(states))

        t_elapsed = time.time() - t_start
        return {
            "n_frames": len(states),
            "n_off_frames": n_off_frames,
            "prep_time_seconds": round(t_elapsed, 2),
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
        }

    def prepare_flut_sequence(self, ion_positions_list, playback_order,
                              beam_waist=15e-6, method="random", N=None, r=10, s=None):
        """
        Compute unique holograms, upload, and program FLUT with playback order.

        Parameters
        ----------
        ion_positions_list : list of unique position sets (frames to upload)
            An entry of (None, None) (or [(None, None)]) gives an OFF frame
            with all mirrors off; reference its index in playback_order.
        playback_order : list of int indices into ion_positions_list
        method, N, r, s : as for compute_hologram (every frame is double pass, as there)
        """
        t_start = time.time()

        # Compute unique frames
        states, sources = self._build_frames(
            ion_positions_list, beam_waist, method, N, r, s
        )
        cache_hits = sources.count("cache-hit")
        n_off_frames = sources.count("OFF")

        # Upload unique frames
        self.upload_sequence(states)

        # Program FLUT
        self.program_flut(playback_order)

        t_elapsed = time.time() - t_start
        return {
            "n_unique_frames": len(states),
            "n_off_frames": n_off_frames,
            "flut_entries": len(playback_order),
            "prep_time_seconds": round(t_elapsed, 2),
            "cache_hits": cache_hits,
        }

    # ==========================================
    # Task 12: Secondary Grating
    # ==========================================

    def configure_secondary_grating(self, phase, amplitude, position_offset,
                                    window_length=400, window_width=3,
                                    center_row=DMD_NY // 2, center_col=FP_NX // 2):
        """
        Configure secondary grating for crosstalk suppression.

        Parameters
        ----------
        phase : float, grating phase (0 to 4*pi)
        amplitude : float, grating amplitude (0 to 1)
        position_offset : float, target position offset in meters from first-order
        window_length : int, half-length of grating window in pixels
        window_width : int, width of grating window in pixels
        center_row, center_col : window centre; the window must lie inside the FP hologram
            region (rows 0:1600, columns 0:1960). It is added to every hologram, with the same
            double-pass input phase.
        """
        secondary_grating_window(center_row, window_width, center_col, window_length)
        self._secondary_grating_config = {
            "phase": phase,
            "amplitude": amplitude,
            "periodicity": self._secondary_periodicity(position_offset),
            "position_offset": position_offset,
            "window_length": window_length,
            "window_width": window_width,
            "center_row": center_row,
            "center_col": center_col,
        }
        # Invalidate cache since hologram output changes
        self._cache.clear()
        return self._secondary_grating_config

    def disable_secondary_grating(self):
        """Disable secondary grating overlay."""
        self._secondary_grating_config = None
        self._cache.clear()
        return True

    def scan_secondary_grating(self, phase_steps=20, amp_steps=1,
                               amplitude=0.7, position_offset=None,
                               window_length=400, window_width=3,
                               center_row=DMD_NY // 2, center_col=FP_NX // 2):
        """
        Generate a sequence scanning secondary grating phase from 0 to 4π.

        Each frame holds only the secondary grating (no main hologram), computed in the FP
        region with the double-pass input phase -phi0 - phi1 + phi2, plus the IP1 pupil when
        configured. Returns the sequence upload result.
        """
        if self._aberration is None:
            raise RuntimeError("Aberration maps not loaded.")
        if position_offset is None:
            raise ValueError("position_offset is required.")

        periodicity = self._secondary_periodicity(position_offset)
        states = []
        for phase in np.linspace(0, 4 * np.pi, phase_steps):
            sg = SecondaryGratingGenerator(
                amplitude=amplitude,
                periodicity=periodicity,
                phase_in=self._aberration,
                phase_out=phase,
                center_row=center_row,
                width=window_width,
                center_col=center_col,
                length=window_length,
            )
            states.append(self._full_frame(sg.generate()))

        # Upload as triggered sequence
        return self.upload_sequence(states)

    def _secondary_periodicity(self, position_offset):
        """Grating period in pixels that shifts the beam by position_offset (meters)."""
        return (np.cos(np.pi / 4) * self.WAVELENGTH * self.DEFAULT_FOCAL_LENGTH) / (
            position_offset * PIXEL_PITCH)

    def _generate_secondary_grating(self):
        """Secondary grating (FP region, 1600 x 1960) from the current config and maps."""
        cfg = self._secondary_grating_config
        sg = SecondaryGratingGenerator(
            amplitude=cfg["amplitude"],
            periodicity=cfg["periodicity"],
            phase_in=self._aberration,
            phase_out=cfg["phase"],
            center_row=cfg["center_row"],
            width=cfg["window_width"],
            center_col=cfg["center_col"],
            length=cfg["window_length"],
        )
        return sg.generate()

    # ==========================================
    # Task 13: Double-Pass Pupil
    # ==========================================

    def configure_double_pass_pupil(self, center_row, center_col, radius):
        """
        Configure the IP1 pupil (columns 2060-2560) of the double-pass optics.

        Once configured, the pupil is part of every hologram frame (compute_hologram,
        prepare_ion_sequence, prepare_flut_sequence). Without it the IP1 columns stay OFF.

        Parameters
        ----------
        center_row : int, row center of pupil in DMD pixels
        center_col : int, column center (must be in range 2060–2560)
        radius : int, pupil radius in pixels
        """
        if center_col < IP1_COL_START or center_col > DMD_NX:
            raise ValueError(
                f"center_col must be in range [{IP1_COL_START}, {DMD_NX}], got {center_col}"
            )
        self._pupil_config = {
            "center_row": center_row,
            "center_col": center_col,
            "radius": radius,
        }
        self._cache.clear()
        return self._pupil_config

    def disable_double_pass_pupil(self):
        """Disable the double-pass pupil."""
        self._pupil_config = None
        self._cache.clear()
        return True

    def _apply_pupil(self, state):
        """Apply circular pupil mask to the IP1 region of the DMD state."""
        cfg = self._pupil_config
        if cfg is None:
            return state

        # Circular mask over the IP1 columns: inside the pupil ON, outside OFF
        rr, cc = np.meshgrid(np.arange(state.shape[0]), np.arange(IP1_COL_START, state.shape[1]),
                             indexing='ij')
        state[:, IP1_COL_START:] = (rr - cfg["center_row"]) ** 2 + (cc - cfg["center_col"]) ** 2 \
            <= cfg["radius"] ** 2
        return state

    # ==========================================
    # Task 14: HDR Beam Characterization
    # ==========================================

    def hdr_acquire(self, dmd_state, exposure_settings=None, iterations=3, camera_serial="22532077"):
        """
        Acquire HDR images coordinating DMD states with FLIR camera.

        Parameters
        ----------
        dmd_state : 2D bool array or None (uses current)
        exposure_settings : list of exposure times in microseconds
        iterations : int, shots per exposure
        camera_serial : str, FLIR camera serial number

        Returns
        -------
        dict mapping exposure → {"foreground": [...], "background": [...]}
        """
        if not PYSPIN_AVAILABLE:
            raise RuntimeError("PySpin not available. FLIR camera cannot be accessed.")

        if exposure_settings is None:
            exposure_settings = [120, 1200, 12000, 120000, 1200000, 12000000]

        # Initialize camera
        system = PySpin.System.GetInstance()
        cam_list = system.GetCameras()
        cam = cam_list.GetBySerial(camera_serial)
        cam.Init()
        cam.AcquisitionMode.SetValue(PySpin.AcquisitionMode_Continuous)
        cam.Gain.SetValue(0)
        cam.TriggerMode.SetValue(PySpin.TriggerMode_On)
        cam.BeginAcquisition()

        # Off state
        off_state = self._off_state()

        results = {}
        try:
            for exposure in exposure_settings:
                cam.ExposureTime.SetValue(float(exposure))
                time.sleep(1)

                # Background (DMD off)
                self.display_static(off_state)
                time.sleep(1)
                bg_images = []
                for _ in range(iterations):
                    cam.TriggerSoftware.Execute()
                    img_result = cam.GetNextImage(1000)
                    if not img_result.IsIncomplete():
                        bg_images.append(img_result.GetNDArray().tolist())
                    img_result.Release()
                    time.sleep(0.1)

                # Foreground (DMD on)
                if dmd_state is not None:
                    self.display_static(dmd_state)
                time.sleep(1)
                fg_images = []
                for _ in range(iterations):
                    cam.TriggerSoftware.Execute()
                    img_result = cam.GetNextImage(1000)
                    if not img_result.IsIncomplete():
                        fg_images.append(img_result.GetNDArray().tolist())
                    img_result.Release()
                    time.sleep(0.1)

                results[exposure] = {
                    "foreground": fg_images,
                    "background": bg_images,
                }

        finally:
            cam.EndAcquisition()
            cam.TriggerMode.SetValue(PySpin.TriggerMode_Off)
            cam.DeInit()
            cam_list.Clear()
            system.ReleaseInstance()

        return results


# Log every public (RPC) method call.
_install_rpc_logging(DMDServer)


# ==========================================
# Main Entry Point
# ==========================================

def get_argparser():
    parser = argparse.ArgumentParser(description="DMD NDSP Server for Bloodstone ARTIQ")
    parser.add_argument("--port", type=int, default=12345,
                        help="TCP port (default: 12345)")
    parser.add_argument("--bind", type=str, default="0.0.0.0",
                        help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--simulation", action="store_true",
                        help="Run without hardware (for development)")
    parser.add_argument("--log-dir", type=str, default=DEFAULT_LOG_DIR,
                        help="Directory for log files (default: ./logs next to this script, git-ignored)")
    parser.add_argument("--alp-lib-dir", type=str, default=DEFAULT_ALP_LIB_DIR,
                        help="Folder containing x64\\alp4395.dll "
                             "(default: $ALP_LIB_DIR or %(default)s)")
    parser.add_argument("--aberration-dir", type=str, default=DEFAULT_ABERRATION_DIR,
                        help="Folder with the aberration maps loaded at startup: "
                             + ", ".join(DEFAULT_ABERRATION_FILES)
                             + " (default: $DMD_ABERRATION_DIR or %(default)s)")
    parser.add_argument("--no-default-maps", action="store_true",
                        help="Start without loading the aberration maps")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Also log polling calls (ping, get_status, ...) and internal calls")
    return parser


def main():
    args = get_argparser().parse_args()

    log_file = setup_logging(args.log_dir, args.verbose)
    # sipyco logs every call with raw arguments at DEBUG (whole frames); keep it quiet.
    logging.getLogger("sipyco").setLevel(logging.INFO)

    logger.info("=" * 60)
    logger.info("DMD NDSP Server for Bloodstone ARTIQ Control System")
    logger.info("Log file:   %s", log_file)
    logger.info("Port:       %d", args.port)
    logger.info("Bind:       %s", args.bind)
    logger.info("Simulation: %s", args.simulation)
    logger.info("=" * 60)

    if args.simulation:
        # Force simulation mode
        global ALP_AVAILABLE
        ALP_AVAILABLE = False

    server = DMDServer(alp_lib_dir=args.alp_lib_dir)
    if not args.no_default_maps:
        load_default_aberration_maps(server, args.aberration_dir)

    info = server.get_device_info()
    logger.info("Hardware:   %s", "CONNECTED" if info["hardware_connected"] else "SIMULATION")
    logger.info("Resolution: %dx%d", info["Nx"], info["Ny"])
    logger.info("Memory:     %d frames", info["memory_capacity_frames"])
    logger.info("Connect with: sipyco_rpctool <host> %d call ping", args.port)

    try:
        simple_server_loop({"dmd": server}, args.bind, args.port)
    finally:
        server.close()


if __name__ == "__main__":
    main()
