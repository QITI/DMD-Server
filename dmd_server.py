"""
DMD NDSP Server for Bloodstone ARTIQ Control System

This server exposes RPC methods for controlling the Vialux DLP9000XUV DMD
via the sipyco protocol, following the same pattern as the Spectrum AWG server.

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
    from pySLM2 import DLP9000, HermiteGaussian, RectangularWindowRectangle
    PYSLM2_AVAILABLE = True
except ImportError:
    PYSLM2_AVAILABLE = False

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
        # "random", double_pass), so different settings never return each other's frames.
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

class SecondaryGratingGenerator:
    """Generates a secondary grating pattern for crosstalk suppression."""

    def __init__(self, focal_length, amplitude, periodicity, negative_order,
                 phase_in, phase_out, center_row, width, center_col, length):
        self.focal_length = focal_length
        self.amplitude = amplitude
        self.periodicity = periodicity
        self.negative_order = negative_order
        self.phase_in = phase_in
        self.phase_out = phase_out
        self.center_row = center_row
        self.width = width
        self.center_col = center_col
        self.length = length

    def generate(self):
        """Compute the secondary grating binary state."""
        if not PYSLM2_AVAILABLE:
            raise RuntimeError("pySLM2 not available for secondary grating generation")

        dmd = DLP9000(
            wavelength=369e-9,
            focal_length=self.focal_length,
            periodicity=self.periodicity,
            theta=-np.pi / 4,
            negative_order=self.negative_order
        )
        dmd.set_dmd_state_off()
        dmd.set_dmd_grating_state(
            amp=self.amplitude,
            phase_in=self.phase_in,
            phase_out=self.phase_out,
            method='random'
        )

        # Extract only the rectangular window region
        a, d, b, l = self.center_row, self.width, self.center_col, self.length
        if d % 2 != 0:
            slit = dmd.dmd_state[a - d // 2: a + d // 2 + 1, b - l: b + l].copy()
        else:
            slit = dmd.dmd_state[a - d // 2: a + d // 2, b - l: b + l].copy()

        # Create clean output with only the secondary grating region
        output = np.zeros((1600, 2560), dtype=bool)
        if d % 2 != 0:
            output[a - d // 2: a + d // 2 + 1, b - l: b + l] = slit
        else:
            output[a - d // 2: a + d // 2, b - l: b + l] = slit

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
    WAVELENGTH = 369e-9
    DEFAULT_FOCAL_LENGTH = 250e-3
    DEFAULT_PERIODICITY = 4
    DEFAULT_THETA = -np.pi / 4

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
        self._aberration_hash = None
        self._aberration_paths = {}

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
        self._resolution = (2560, 1600)  # (Nx, Ny)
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
            self._resolution = (2560, 1600)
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
            "pixel_size_um": 7.56,
            "model": "DLP9000XUV",
            "controller": "Vialux ALP 4.3",
            "wavelength_nm": 369,
            "focal_length_mm": 250,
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
            "aberration_loaded": self._phi_zeroth is not None,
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
        """Display a single static frame (alignment mode)."""
        if self._alp is None:
            self._mode = "displaying"
            return True

        self._cleanup_sequence()

        if dmd_state is None:
            dmd_state = np.zeros((self._resolution[1], self._resolution[0]), dtype=bool)
        else:
            dmd_state = unpack_frame(dmd_state)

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
        """Load aberration phase maps from disk."""
        if not os.path.exists(phi_zeroth_path):
            raise FileNotFoundError(f"phi_zeroth not found: {phi_zeroth_path}")
        if not os.path.exists(phi_first_path):
            raise FileNotFoundError(f"phi_first not found: {phi_first_path}")
        if phi_second_path and not os.path.exists(phi_second_path):
            raise FileNotFoundError(f"phi_second not found: {phi_second_path}")

        self._phi_zeroth = np.load(phi_zeroth_path)
        self._phi_first = np.load(phi_first_path)
        self._phi_second = np.load(phi_second_path) if phi_second_path else None

        self._aberration_paths = {
            "phi_zeroth": phi_zeroth_path,
            "phi_first": phi_first_path,
            "phi_second": phi_second_path,
        }
        self._aberration_hash = self._compute_aberration_hash()
        self._cache.clear()

        logger.info("Aberration maps loaded. Hash: %s", self._aberration_hash[:8])
        return True

    def set_aberration_maps(self, phi_zeroth, phi_first, phi_second=None):
        """Set aberration maps from numpy arrays directly."""
        self._phi_zeroth = np.asarray(phi_zeroth)
        self._phi_first = np.asarray(phi_first)
        self._phi_second = np.asarray(phi_second) if phi_second is not None else None
        self._aberration_paths = {"phi_zeroth": "memory", "phi_first": "memory", "phi_second": "memory"}
        self._aberration_hash = self._compute_aberration_hash()
        self._cache.clear()
        return True

    def get_aberration_info(self):
        """Return info about loaded aberration maps."""
        info = {
            "loaded": self._phi_zeroth is not None,
            "paths": self._aberration_paths,
            "hash": self._aberration_hash,
        }
        if self._phi_zeroth is not None:
            info["phi_zeroth_shape"] = list(self._phi_zeroth.shape)
            info["phi_first_shape"] = list(self._phi_first.shape)
            info["phi_second_shape"] = list(self._phi_second.shape) if self._phi_second is not None else None
        return info

    def _compute_aberration_hash(self):
        """Compute MD5 hash of loaded aberration maps for cache keying."""
        parts = []
        if self._phi_zeroth is not None:
            parts.append(self._phi_zeroth.tobytes())
        if self._phi_first is not None:
            parts.append(self._phi_first.tobytes())
        if self._phi_second is not None:
            parts.append(self._phi_second.tobytes())
        if not parts:
            return "none"
        return hashlib.md5(b"".join(parts)).hexdigest()[:12]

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
        """Return an all-mirrors-off DMD state (Ny x Nx bool zeros)."""
        return np.zeros((self._resolution[1], self._resolution[0]), dtype=bool)

    # ==========================================
    # Task 5: Hologram Computation
    # ==========================================

    def compute_hologram(self, positions, beam_waist=15e-6, method="random",
                         N=None, r=10, double_pass=False, packed=True, s=None):
        """
        Compute a binary hologram for the given ion positions.

        Parameters
        ----------
        positions : list of (x, y) tuples in meters
        beam_waist : float, beam waist in meters
        method : "ifta", "gradient", "random", "v2_fast" or "v2_deep"
            "v2_fast" / "v2_deep" are the unified ion-addressing solvers of pySLM2 (lowest crosstalk;
            ~1.5 s / ~2.5 s per hologram on the GPU). They need every ion site of the chain, set once
            with set_ion_sites(); positions must be a subset of those sites. Use "v2_deep" for
            holograms prepared before a run and "v2_fast" when frames are recomputed during a run.
        N : int, iterations ("ifta", default 2000) or steps ("gradient", default 500); for
            "v2_fast" / "v2_deep" the annealing steps (default 2000 / 3500; normally leave None)
        r : int, random method steepness
        double_pass : bool, use DLP9000_FP variant
        s : float, target field scale for "ifta" (default 1.0) and "gradient" (default 1.3);
            for "v2_fast" / "v2_deep" leave None (1.3)
        packed : bool
            True (default): return the frame packed 8 mirrors per byte,
            {"shape": [1600, 2560], "bits": uint8 array} (see pack_frame).
            Decode with np.unpackbits(f["bits"], count=1600*2560).reshape(f["shape"]).astype(bool).
            False: return a nested list of bools (slow: ~4M elements over RPC).

        Returns
        -------
        dmd_state : dict (packed=True) or nested list of bool (packed=False)

        If positions is (None, None) (or [(None, None)]), returns the OFF
        state with all mirrors off.
        """
        state = self._compute_state(positions, beam_waist, method, N, r, double_pass, s)
        return pack_frame(state) if packed else state.tolist()

    def _compute_state(self, positions, beam_waist=15e-6, method="random", N=None, r=10, double_pass=False,
                       s=None):
        """Compute (or fetch from the cache) one hologram as an (Ny, Nx) bool array."""
        N, s = self._method_defaults(method, N, s)
        if self._is_off_frame(positions):
            return self._off_state()

        if not PYSLM2_AVAILABLE:
            raise RuntimeError("pySLM2 not available. Cannot compute holograms.")

        if self._phi_zeroth is None or self._phi_first is None:
            raise RuntimeError("Aberration maps not loaded. Call load_aberration_maps() first.")

        # Check cache
        params = self._cache_params(method, N, r, double_pass, s)
        cached = self._cache.get(positions, beam_waist, method, self._aberration_hash, params)
        if cached is not None:
            return cached

        # Build input profile with aberration correction
        if double_pass and self._phi_second is not None:
            aberration = -self._phi_zeroth - self._phi_first + self._phi_second
        else:
            aberration = self._phi_zeroth + self._phi_first

        input_profile = np.exp(1j * aberration)

        # Create DMD model
        dmd = DLP9000(
            wavelength=self.WAVELENGTH,
            focal_length=self.DEFAULT_FOCAL_LENGTH,
            periodicity=self.DEFAULT_PERIODICITY,
            theta=self.DEFAULT_THETA,
            negative_order=True
        )

        if len(positions) == 0:
            raise ValueError("positions list cannot be empty")

        if method in self.ION_METHODS:
            sites, addressed = self._addressed_sites(positions, beam_waist)
            extra = {}
            if N is not None:
                extra["N"] = int(N)
            if s is not None:
                extra["s"] = float(s)
            dmd.calculate_dmd_state(input_profile, None, method=method, positions=sites,
                                    addressed=addressed, beam_waist=beam_waist, **extra)
            info = dmd.last_solve_info
            logger.info("%s hologram: %d of %d sites, %.2f s (phase %.2f, main %.2f, refine %.2f), %d flips",
                        method, len(addressed), len(sites), info["times"]["total"], info["times"]["phase"],
                        info["times"]["main"], info["times"]["refine"], info["flips"])
            return self._finish_state(dmd.dmd_state.copy(), aberration, positions, beam_waist, method,
                                      params, double_pass)

        # Build output profile (sum of Gaussians at each position)

        output_profile = HermiteGaussian(
            -positions[0][0], -positions[0][1], 1, beam_waist, n=0, m=0
        )
        for pos in positions[1:]:
            output_profile = output_profile + HermiteGaussian(
                -pos[0], -pos[1], 1, beam_waist, n=0, m=0
            )
        # Rotate for DMD 45° mounting
        output_profile = output_profile.rotate(-np.pi / 4)

        # Compute hologram
        if method in ("ifta", "gradient"):
            x0, y0 = dmd.first_order_origin
            signal_window = RectangularWindowRectangle(-x0, -y0, 2000e-6, 500e-6)
            dmd.calculate_dmd_state(
                input_profile, output_profile,
                method=method, signal_window=signal_window, N=N, s=s
            )
        else:
            dmd.calculate_dmd_state(
                input_profile, output_profile,
                method='random', r=r
            )

        return self._finish_state(dmd.dmd_state.copy(), aberration, positions, beam_waist, method, params,
                                  double_pass)

    def _finish_state(self, state, aberration, positions, beam_waist, method, params, double_pass):
        """Secondary grating, double-pass pupil and caching, common to all methods."""
        # Apply secondary grating if configured
        if self._secondary_grating_config is not None:
            sg_state = self._generate_secondary_grating(aberration)
            state = np.logical_or(state, sg_state)

        # Apply double-pass pupil if configured
        if double_pass and self._pupil_config is not None:
            state = self._apply_pupil(state)

        # Cache the result
        self._cache.put(positions, beam_waist, method, self._aberration_hash, state, params)
        return state

    # ==========================================
    # Ion sites (for "v2_fast" / "v2_deep")
    # ==========================================

    def set_ion_sites(self, sites):
        """
        Set every ion site of the chain, addressed or not, as a list of (x, y) in meters.

        Same coordinates as the positions given to compute_hologram (before the 45 degree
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

    METHODS = ("ifta", "gradient", "random", "v2_fast", "v2_deep")
    ION_METHODS = ("v2_fast", "v2_deep")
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
    def _cache_params(cls, method, N, r, double_pass, s=None):
        """Method parameters that change the hologram (part of the cache key)."""
        N, s = cls._method_defaults(method, N, s)
        if method in cls.METHOD_DEFAULTS:
            return (int(N), float(s), bool(double_pass))
        if method in cls.ION_METHODS:
            return (N, s, bool(double_pass))
        return (float(r), bool(double_pass))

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
        dmd_states = [unpack_frame(s) for s in dmd_states]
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

        Returns (states, sources); sources[i] is "OFF", "cache-hit" or "computed".
        """
        states = []
        sources = []
        for positions in ion_positions_list:
            if self._is_off_frame(positions):
                states.append(self._off_state())
                sources.append("OFF")
                continue
            params = self._cache_params(method, N, r, False, s)
            cached = self._cache.get(positions, beam_waist, method, self._aberration_hash, params)
            if cached is not None:
                states.append(cached)
                sources.append("cache-hit")
            else:
                states.append(self._compute_state(positions, beam_waist=beam_waist, method=method, N=N, r=r,
                                                  s=s))
                sources.append("computed")

        logger.info("Frame table (%d frames, beam_waist=%.3g m, method=%s, aberration=%s):",
                    len(states), beam_waist, method, self._aberration_hash)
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
        method : "ifta", "gradient", "random", "v2_fast" or "v2_deep" (N, r and s as for
            compute_hologram; the v2 methods need set_ion_sites() first)

        Returns
        -------
        dict with n_frames, n_off_frames, prep_time_seconds, cache_hits, cache_misses
        """
        t_start = time.time()
        states = []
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
        method, N, r, s : as for compute_hologram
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
                                    center_row=800, center_col=980):
        """
        Configure secondary grating for crosstalk suppression.

        Parameters
        ----------
        phase : float, grating phase (0 to 4*pi)
        amplitude : float, grating amplitude (0 to 1)
        position_offset : float, target position offset in meters from first-order
        window_length : int, half-length of grating window in pixels
        window_width : int, width of grating window in pixels
        """
        # Calculate periodicity from position offset
        periodicity = (
            np.cos(np.pi / 4) * self.WAVELENGTH * self.DEFAULT_FOCAL_LENGTH
        ) / (position_offset * 7.56e-6)

        self._secondary_grating_config = {
            "phase": phase,
            "amplitude": amplitude,
            "periodicity": periodicity,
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
                               center_row=800, center_col=980):
        """
        Generate a sequence scanning secondary grating phase from 0 to 4π.

        Returns the sequence upload result.
        """
        if self._phi_zeroth is None:
            raise RuntimeError("Aberration maps not loaded.")
        if position_offset is None:
            raise ValueError("position_offset is required.")

        phases = np.linspace(0, 4 * np.pi, phase_steps)
        states = []

        aberration = self._phi_zeroth + self._phi_first

        periodicity = (
            np.cos(np.pi / 4) * self.WAVELENGTH * self.DEFAULT_FOCAL_LENGTH
        ) / (position_offset * 7.56e-6)

        # Compute base hologram (primary grating only)
        # Temporarily disable secondary grating for base
        saved_config = self._secondary_grating_config
        self._secondary_grating_config = None

        for phase in phases:
            sg = SecondaryGratingGenerator(
                focal_length=self.DEFAULT_FOCAL_LENGTH,
                amplitude=amplitude,
                periodicity=periodicity,
                negative_order=True,
                phase_in=aberration,
                phase_out=phase,
                center_row=center_row,
                width=window_width,
                center_col=center_col,
                length=window_length,
            )
            sg_state = sg.generate()
            states.append(sg_state)

        self._secondary_grating_config = saved_config

        # Upload as triggered sequence
        return self.upload_sequence(states)

    def _generate_secondary_grating(self, aberration):
        """Generate secondary grating state from current config."""
        cfg = self._secondary_grating_config
        sg = SecondaryGratingGenerator(
            focal_length=self.DEFAULT_FOCAL_LENGTH,
            amplitude=cfg["amplitude"],
            periodicity=cfg["periodicity"],
            negative_order=True,
            phase_in=aberration,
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
        Configure the IP1 pupil for double-pass mode.

        Parameters
        ----------
        center_row : int, row center of pupil in DMD pixels
        center_col : int, column center (must be in range 2060–2560)
        radius : int, pupil radius in pixels
        """
        if center_col < 2060 or center_col > 2560:
            raise ValueError(
                f"center_col must be in range [2060, 2560], got {center_col}"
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

        # Create circular mask for the IP1 region (columns 2060–2560)
        ny, nx = state.shape
        rows = np.arange(ny)
        cols = np.arange(2060, min(2560, nx))
        rr, cc = np.meshgrid(rows, cols, indexing='ij')

        dist = np.sqrt(
            (rr - cfg["center_row"]) ** 2 + (cc - cfg["center_col"]) ** 2
        )
        mask = dist <= cfg["radius"]

        # Set IP1 region: within pupil = ON, outside = OFF
        state[:, 2060:2560] = 0
        state[:, 2060:2560][:, :mask.shape[1]] = mask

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
        off_state = np.zeros((self._resolution[1], self._resolution[0]), dtype=bool)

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
