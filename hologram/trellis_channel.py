"""Active-DC-locked 17PP Viterbi trellis channel & spiral batch synthesizer."""
from __future__ import annotations

from dataclasses import dataclass
import ctypes as ct
import fcntl
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from .bulk import BASE, SIZE, UNIT, require

LADDER_STEPS = 48
DARK_PERIOD_UM = 0.4470
MAX_PERIOD_UM = 1.1920
T_UM = 0.0745
BLOCK_GROUP = 4

_SRC_DIR = Path(__file__).resolve().parent / "_trellis"
_C_SOURCES = ("bd_ecc.c", "trellis_17pp.c", "compass06_fast.c")
_C_HEADERS = ("hd_port.h", "bd_ecc.h", "trellis_17pp.h", "compass06_fast.h")


class _LockParams(ct.Structure):
    _fields_ = [
        ("g_m", ct.c_int32),
        ("g_s", ct.c_int32),
        ("rds_max", ct.c_int32),
        ("emargin", ct.c_int32),
        ("keep", ct.c_int32),
        ("tkeep", ct.c_int32),
        ("beam", ct.c_float),
        ("beam_in", ct.c_float),
        ("penalty", ct.c_float),
        ("repair", ct.c_int32),
        ("sigma0", ct.c_int32),
        ("phi_bins", ct.c_int32),
        ("bis_phi_bins", ct.c_int32),
        ("super_block", ct.c_int32),
    ]


class _ChanState(ct.Structure):
    _fields_ = [
        ("level", ct.c_int8),
        ("rds", ct.c_int32),
        ("prev", ct.c_uint8),
        ("term", ct.c_uint8),
    ]


class _PlanStats(ct.Structure):
    _fields_ = [
        ("ok", ct.c_int32),
        ("score", ct.c_float),
        ("nonrobust", ct.c_uint32),
        ("fail_or", ct.c_uint8),
        ("memo_hits", ct.c_uint64),
        ("memo_misses", ct.c_uint64),
    ]


class _SpiralSpecC(ct.Structure):
    _fields_ = [
        ("u", ct.c_double),
        ("v", ct.c_double),
        ("bit_nm", ct.c_double),
        ("handedness", ct.c_int32),
        ("grid_n", ct.c_int32),
        ("extent_mm", ct.c_double),
        ("r_min_mm", ct.c_double),
        ("r_max_mm", ct.c_double),
    ]


class _ChannelReportC(ct.Structure):
    _fields_ = [
        ("rll_valid", ct.c_int32),
        ("max_end_pre_diffs", ct.c_uint32),
        ("max_peak_sumsq_diffs", ct.c_uint32),
        ("total_checked_bits", ct.c_uint32),
        ("fourier_eff", ct.c_double),
    ]


def _source_digest() -> str:
    h = hashlib.sha256()
    for name in (*_C_HEADERS, *_C_SOURCES):
        p = _SRC_DIR / name
        require(p.is_file(), f"Missing trellis C source: {p}")
        h.update(name.encode("utf-8") + b"\0")
        h.update(p.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def _cache_dir() -> Path:
    cand = _SRC_DIR / "__pycache__"
    try:
        cand.mkdir(exist_ok=True)
        if os.access(cand, os.W_OK):
            return cand
    except OSError:
        pass
    fallback = Path(tempfile.gettempdir()) / "hologram_burner_trellis"
    fallback.mkdir(exist_ok=True)
    return fallback


@lru_cache(1)
def _lib() -> ct.CDLL:
    digest = _source_digest()
    cdir = _cache_dir()
    so_path = cdir / f"_compass06_{digest}.so"
    if not so_path.is_file():
        lock_path = cdir / f"_compass06_{digest}.lock"
        with lock_path.open("w") as lfp:
            fcntl.flock(lfp.fileno(), fcntl.LOCK_EX)
            if not so_path.is_file():
                cc = shutil.which("gcc") or shutil.which("cc")
                require(cc is not None, "C compiler (gcc or cc) required to build _trellis")
                fd, tmp_name = tempfile.mkstemp(prefix=f"_compass06_{digest}_", suffix=".so", dir=cdir)
                os.close(fd)
                tmp_path = Path(tmp_name)
                try:
                    cmd = [
                        cc,
                        "-O3",
                        "-shared",
                        "-fPIC",
                        "-pthread",
                        *(str(_SRC_DIR / s) for s in _C_SOURCES),
                        "-lm",
                        "-o",
                        str(tmp_path),
                    ]
                    subprocess.run(cmd, check=True, capture_output=True, text=True)
                    tmp_path.replace(so_path)
                finally:
                    tmp_path.unlink(missing_ok=True)

    dll = ct.CDLL(str(so_path))
    dll.bd_lock_params_default.argtypes = []
    dll.bd_lock_params_default.restype = _LockParams
    dll.bd_planner_create.argtypes = [ct.POINTER(_LockParams), ct.c_int]
    dll.bd_planner_create.restype = ct.c_void_p
    dll.bd_planner_destroy.argtypes = [ct.c_void_p]
    dll.bd_planner_destroy.restype = None
    dll.bd_synthesize_uniform_cluster.argtypes = [
        ct.c_void_p, ct.c_uint32, ct.c_uint8, ct.c_double, ct.c_int, ct.c_int, ct.POINTER(ct.c_uint8)
    ]
    dll.bd_synthesize_uniform_cluster.restype = _PlanStats
    dll.bd_ecc_cluster.argtypes = [
        ct.POINTER(ct.c_uint8), ct.c_uint32, ct.c_uint8, ct.POINTER(ct.c_uint8)
    ]
    dll.bd_ecc_cluster.restype = None
    dll.bd_initial_state.argtypes = []
    dll.bd_initial_state.restype = _ChanState
    dll.bd_modulate_cluster.argtypes = [
        ct.POINTER(ct.c_uint8), ct.POINTER(_ChanState), ct.c_uint32, ct.POINTER(ct.c_uint8), ct.c_void_p
    ]
    dll.bd_modulate_cluster.restype = ct.c_size_t

    dll.c06_ladder_period_um.argtypes = [ct.c_int32]
    dll.c06_ladder_period_um.restype = ct.c_double
    dll.c06_quantize_period_um.argtypes = [ct.c_double]
    dll.c06_quantize_period_um.restype = ct.c_int32
    dll.c06_xy_of_bit.argtypes = [
        ct.POINTER(_SpiralSpecC), ct.c_double,
        ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.POINTER(ct.c_double)
    ]
    dll.c06_xy_of_bit.restype = None
    dll.c06_synthesize_batch.argtypes = [
        ct.POINTER(_SpiralSpecC), ct.POINTER(ct.c_uint8),
        ct.c_uint32, ct.c_uint32, ct.c_int32,
        ct.POINTER(ct.c_uint8), ct.POINTER(ct.c_uint32)
    ]
    dll.c06_synthesize_batch.restype = ct.c_int32
    dll.c06_analyze_cluster.argtypes = [ct.POINTER(ct.c_uint8), ct.c_uint32, ct.c_double]
    dll.c06_analyze_cluster.restype = _ChannelReportC
    dll.c06_modulate_physical_nrzi.argtypes = [
        ct.POINTER(ct.c_uint8), ct.c_uint32, ct.c_uint32, ct.POINTER(ct.c_int8)
    ]
    dll.c06_modulate_physical_nrzi.restype = None
    dll.c06_project_triangles.argtypes = [
        ct.c_int32, ct.c_int32, ct.c_int32, ct.c_double,
        ct.POINTER(ct.c_double), ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_float)
    ]
    dll.c06_project_triangles.restype = None
    return dll


@dataclass(frozen=True)
class SpiralSpec:
    u: float
    v: float
    bit_nm: float = 74.5
    handedness: int = -1
    grid_n: int = 2400
    extent_mm: float = 60.0
    r_min_mm: float = 25.4
    r_max_mm: float = 56.0

    def __post_init__(self):
        for name, val in (("u", self.u), ("v", self.v), ("bit_nm", self.bit_nm),
                          ("extent_mm", self.extent_mm), ("r_min_mm", self.r_min_mm), ("r_max_mm", self.r_max_mm)):
            require(isinstance(val, (int, float)) and not isinstance(val, bool)
                    and math.isfinite(val) and val > 0, f"Invalid {name}")
        require(self.handedness in (-1, 1), "handedness must be -1 or 1")
        require(isinstance(self.grid_n, int) and not isinstance(self.grid_n, bool) and self.grid_n >= 64,
                "grid_n must be >= 64")
        require(self.r_min_mm < self.r_max_mm <= self.extent_mm, "Invalid radial bounds")

    @classmethod
    def from_fit(cls, fit: dict, **kwargs) -> SpiralSpec:
        return cls(
            u=float(fit["u"]),
            v=float(fit["v"]),
            bit_nm=float(fit.get("bit_nm_assumed", fit.get("bit_nm", 74.5))),
            **kwargs,
        )

    def _to_c(self) -> _SpiralSpecC:
        return _SpiralSpecC(
            u=float(self.u),
            v=float(self.v),
            bit_nm=float(self.bit_nm),
            handedness=int(self.handedness),
            grid_n=int(self.grid_n),
            extent_mm=float(self.extent_mm),
            r_min_mm=float(self.r_min_mm),
            r_max_mm=float(self.r_max_mm),
        )

    def xy_of_bit(self, s_cb: float) -> tuple[float, float, float]:
        require(math.isfinite(s_cb) and s_cb >= 0.0, "Channel bit offset must be finite and >= 0")
        dll = _lib()
        cs = self._to_c()
        x = ct.c_double()
        y = ct.c_double()
        q = ct.c_double()
        dll.c06_xy_of_bit(ct.byref(cs), float(s_cb), ct.byref(x), ct.byref(y), ct.byref(q))
        return x.value, y.value, q.value


def ladder_periods_um() -> np.ndarray:
    dll = _lib()
    return np.array([dll.c06_ladder_period_um(i) for i in range(LADDER_STEPS)], dtype=np.float64)


def quantize_period_um(periods_um: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(periods_um, dtype=np.float64)
    require(np.isfinite(arr).all(), "Nonfinite carrier period")
    clipped = np.clip(arr, DARK_PERIOD_UM, MAX_PERIOD_UM)
    log_min = math.log(DARK_PERIOD_UM)
    log_span = math.log(MAX_PERIOD_UM / DARK_PERIOD_UM)
    q = np.rint(((np.log(clipped) - log_min) / log_span) * (LADDER_STEPS - 1)).astype(np.int32)
    q = np.clip(q, 0, LADDER_STEPS - 1)
    return np.asarray(np.where(arr <= DARK_PERIOD_UM, 0, q), dtype=np.int32)


def synthesize_uniform_cluster(
    psn: int,
    period_um: float,
    *,
    phase_diverse: bool = False,
    block_group: int = BLOCK_GROUP,
) -> bytes:
    require(isinstance(psn, int) and 0 <= psn <= 0xFFFFFFFF and psn % 32 == 0, "Invalid cluster PSN")
    require(math.isfinite(period_um) and DARK_PERIOD_UM - 1e-6 <= period_um <= MAX_PERIOD_UM + 1e-6,
            f"Carrier period {period_um} um outside [0.4470, 1.1920] um")
    dll = _lib()
    lp = dll.bd_lock_params_default()
    pl = dll.bd_planner_create(ct.byref(lp), 1)
    require(bool(pl), "Failed to allocate trellis planner")
    try:
        out = (ct.c_uint8 * SIZE)()
        st = dll.bd_synthesize_uniform_cluster(
            pl, ct.c_uint32(psn), 0, float(period_um), int(bool(phase_diverse)), int(block_group), out
        )
        require(st.ok == 1, f"Trellis cluster synthesis failed at PSN {psn:#x}")
        return bytes(out)
    finally:
        dll.bd_planner_destroy(pl)


def validate_grid_rgba(grid_rgba: np.ndarray, grid_n: int) -> np.ndarray:
    require(
        isinstance(grid_rgba, np.ndarray)
        and grid_rgba.dtype == np.uint8
        and grid_rgba.shape == (grid_n, grid_n, 4),
        f"Expected ({grid_n}, {grid_n}, 4) uint8 grid_rgba",
    )
    grid = np.ascontiguousarray(grid_rgba)
    w_sum = grid[..., 0].astype(np.int32) + grid[..., 1].astype(np.int32)
    require(int(w_sum.max()) <= 255, "Area weights w_a + w_b must not exceed 255")
    require(int(grid[..., 2].max()) < LADDER_STEPS and int(grid[..., 3].max()) < LADDER_STEPS,
            f"Carrier ladder index must be < {LADDER_STEPS}")
    return grid


def synthesize_batch(
    spec: SpiralSpec,
    grid_rgba: np.ndarray,
    rub_start: int,
    rub_count: int,
    *,
    threads: int = 1,
    validate_grid: bool = True,
) -> tuple[bytes, int]:
    require(isinstance(rub_start, int) and rub_start >= 0, "Invalid rub_start")
    require(isinstance(rub_count, int) and rub_count >= 0, "Invalid rub_count")
    require(BASE + (rub_start + rub_count) * 32 <= 0xFFFFFFFF, "PSN range overflow")
    require(isinstance(threads, int) and threads >= 1, "threads must be >= 1")
    grid = validate_grid_rgba(grid_rgba, spec.grid_n) if validate_grid else np.ascontiguousarray(grid_rgba, np.uint8)
    if rub_count == 0:
        return b"", 0
    dll = _lib()
    cs = spec._to_c()
    out = np.empty(rub_count * SIZE, dtype=np.uint8)
    active = ct.c_uint32(0)
    ok = dll.c06_synthesize_batch(
        ct.byref(cs),
        grid.ctypes.data_as(ct.POINTER(ct.c_uint8)),
        ct.c_uint32(rub_start),
        ct.c_uint32(rub_count),
        ct.c_int32(threads),
        out.ctypes.data_as(ct.POINTER(ct.c_uint8)),
        ct.byref(active),
    )
    require(ok == 1, f"Batch trellis synthesis failed in RUB range [{rub_start}, {rub_start + rub_count})")
    return out.tobytes(), int(active.value)


def analyze_cluster(user_65536: bytes | np.ndarray, psn: int, target_period_um: float = 0.0) -> dict:
    raw = np.frombuffer(user_65536, dtype=np.uint8)
    require(len(raw) == SIZE, f"Expected {SIZE} user bytes")
    require(isinstance(psn, int) and 0 <= psn <= 0xFFFFFFFF and psn % 32 == 0, "Invalid cluster PSN")
    buf = np.ascontiguousarray(raw)
    rep = _lib().c06_analyze_cluster(
        buf.ctypes.data_as(ct.POINTER(ct.c_uint8)),
        ct.c_uint32(psn),
        float(target_period_um),
    )
    return {
        "rll_valid": bool(rep.rll_valid),
        "max_end_pre_diffs": int(rep.max_end_pre_diffs),
        "max_peak_sumsq_diffs": int(rep.max_peak_sumsq_diffs),
        "total_checked_bits": int(rep.total_checked_bits),
        "fourier_eff": float(rep.fourier_eff),
    }


def ecc_cluster(user_65536: bytes | np.ndarray, psn: int, flags: int = 0) -> np.ndarray:
    raw = np.ascontiguousarray(np.frombuffer(user_65536, dtype=np.uint8))
    require(len(raw) == SIZE, f"Expected {SIZE} user bytes")
    rows = np.empty((496, 155), dtype=np.uint8)
    _lib().bd_ecc_cluster(
        raw.ctypes.data_as(ct.POINTER(ct.c_uint8)),
        ct.c_uint32(psn),
        ct.c_uint8(flags),
        rows.ctypes.data_as(ct.POINTER(ct.c_uint8)),
    )
    return rows


def modulate_cluster_transitions(rows_496x155: np.ndarray, strategy_code: int = 0) -> np.ndarray:
    rows = np.ascontiguousarray(rows_496x155, dtype=np.uint8)
    require(rows.shape == (496, 155), "Expected (496, 155) ECC rows")
    require(0 <= strategy_code < 16, "strategy_code must be in 0..15")
    dll = _lib()
    st = dll.bd_initial_state()
    cbs = np.empty(UNIT, dtype=np.uint8)
    written = dll.bd_modulate_cluster(
        rows.ctypes.data_as(ct.POINTER(ct.c_uint8)),
        ct.byref(st),
        ct.c_uint32(strategy_code),
        cbs.ctypes.data_as(ct.POINTER(ct.c_uint8)),
        None,
    )
    require(int(written) == UNIT, "Unexpected modulated cluster bit length")
    return cbs


def modulate_physical_nrzi(user_65536: bytes | np.ndarray, psn: int, strategy_code: int = 0) -> np.ndarray:
    raw = np.ascontiguousarray(np.frombuffer(user_65536, dtype=np.uint8))
    require(len(raw) == SIZE, f"Expected {SIZE} user bytes")
    require(0 <= strategy_code < 16, "strategy_code must be in 0..15")
    levels = np.empty(UNIT, dtype=np.int8)
    _lib().c06_modulate_physical_nrzi(
        raw.ctypes.data_as(ct.POINTER(ct.c_uint8)),
        ct.c_uint32(psn),
        ct.c_uint32(strategy_code),
        levels.ctypes.data_as(ct.POINTER(ct.c_int8)),
    )
    return levels


def project_triangles(
    width: int,
    height: int,
    view_z_mm: float,
    verts_8: np.ndarray,
    tris_3: np.ndarray,
) -> np.ndarray:
    v = np.ascontiguousarray(verts_8, dtype=np.float64)
    t = np.ascontiguousarray(tris_3, dtype=np.uint32)
    require(v.ndim == 2 and v.shape[1] == 8, "Expected (N, 8) float64 vertices")
    require(t.ndim == 2 and t.shape[1] == 3, "Expected (M, 3) uint32 triangles")
    if len(t):
        require(int(t.max()) < len(v), "Triangle index out of bounds")
    out = np.zeros((height, width, 6), dtype=np.float32)
    out[..., 0] = -1e9
    _lib().c06_project_triangles(
        int(width),
        int(height),
        int(len(t)),
        float(view_z_mm),
        v.ctypes.data_as(ct.POINTER(ct.c_double)),
        t.ctypes.data_as(ct.POINTER(ct.c_uint32)),
        out.ctypes.data_as(ct.POINTER(ct.c_float)),
    )
    return out


def white_led_cie_rgb_weights(wavelengths_um: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """White phosphor LED emission * approximate CIE 1931 photopic V(lambda) and linear sRGB curves."""
    wl = np.asarray(wavelengths_um, dtype=np.float64)
    # Cool-white InGaN + YAG:Ce LED: narrow 450 nm pump + broad 555 nm phosphor dome
    led = 0.55 * np.exp(-0.5 * ((wl - 0.450) / 0.013) ** 2) + 1.00 * np.exp(-0.5 * ((wl - 0.560) / 0.062) ** 2)
    # Photopic luminous efficiency V(lambda) peaking at 555 nm
    photopic = np.exp(-0.5 * ((wl - 0.555) / np.where(wl < 0.555, 0.044, 0.052)) ** 2)
    v_weights = led * photopic
    v_weights /= np.maximum(1e-12, v_weights.sum())

    # Smooth 3-channel spectral-to-linear-RGB response for realistic color replay proofs
    r = led * (np.exp(-0.5 * ((wl - 0.605) / 0.038) ** 2) + 0.16 * np.exp(-0.5 * ((wl - 0.445) / 0.018) ** 2))
    g = led * np.exp(-0.5 * ((wl - 0.542) / 0.038) ** 2)
    b = led * np.exp(-0.5 * ((wl - 0.458) / 0.026) ** 2)
    rgb_w = np.stack([r, g, b], axis=-1)
    rgb_w /= np.maximum(1e-12, rgb_w.sum(axis=0, keepdims=True))
    return v_weights, rgb_w


def replay_nrzi_patch(
    levels_2d: np.ndarray,
    delta_t: float,
    *,
    delta_r: float = -0.26,
    step_um: float = T_UM,
    pitch_um: float = 0.319717,
    acceptance_half_sin: float = 0.016,
    n_waves: int = 31,
) -> tuple[float, np.ndarray]:
    """Independent 2D Fourier white-light photopic & linear-RGB replay of an NRZI pit patch."""
    patch = np.asarray(levels_2d, dtype=np.float64)
    require(patch.ndim == 2 and patch.size > 0, "Expected 2D NRZI patch")
    n_trk, n_cb = patch.shape
    power = np.abs(np.fft.fftshift(np.fft.fft2(patch - patch.mean()))) ** 2 / (patch.size ** 2)
    ft = np.fft.fftshift(np.fft.fftfreq(n_cb, d=step_um))
    fr = np.fft.fftshift(np.fft.fftfreq(n_trk, d=pitch_um))

    waves = np.linspace(0.405, 0.695, n_waves)
    v_w, rgb_w = white_led_cie_rgb_weights(waves)

    photopic_sum = 0.0
    rgb_sum = np.zeros(3, dtype=np.float64)
    for wi, lam in enumerate(waves):
        df = acceptance_half_sin / lam
        r_mask = np.abs(fr - (delta_r / lam)) <= max(df, 0.5 / (n_trk * pitch_um) * 1.5)
        if not r_mask.any():
            r_idx = int(np.argmin(np.abs(fr - (delta_r / lam))))
            r_mask[r_idx] = True
        # Both +1 and -1 tangential diffraction orders contribute when |ft| == |delta_t| / lam
        t_target = abs(delta_t) / lam
        t_mask = (np.abs(ft - t_target) <= df) | (np.abs(ft + t_target) <= df)
        if not t_mask.any():
            continue
        # Integrate total Parseval diffracted energy inside the pupil+emitter acceptance cone
        # (normalized perradial mode so result is invariant to patch N_trk / N_cb size).
        e_lam = float(power[np.ix_(r_mask, t_mask)].sum()) * (n_trk / max(1, int(r_mask.sum())))
        photopic_sum += v_w[wi] * e_lam
        rgb_sum += rgb_w[wi] * e_lam
    return photopic_sum, rgb_sum
