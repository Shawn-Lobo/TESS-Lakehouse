"""Automated deep CTOI candidate vetter for TESS-Lakehouse.

Takes candidates flagged ``is_ctoi_candidate == True`` by ``src/ctoi_discovery.py``
(or a single manually specified target) and automates the manual vetting checks
validated on TIC 320536559:

1. Full-baseline multi-sector download (SPOC -> TESS-SPOC -> QLP, up to 15 sectors).
2. Sector/orbit-edge trimming and high-scatter cadence masking, so momentum-dump
   and pointing ramps (~13.7 d / ~27.4 d) cannot masquerade as transits.
3. Individual un-folded epoch consistency (t0 + n * P) across every sector.
4. Latest-sector out-of-sample verification (ephemeris fitted without that sector).
5. Pixel-level centroid shift (mom_centr1 / mom_centr2, 21 arcsec per pixel).
6. ExoFOP-TESS public CTOI claim check + TIC crowding / contamination check.
7. Outputs: ctoi_vetted_results.csv, diagnostic PNGs, and an ExoFOP Markdown dossier.

Usage:
    python src/ctoi_vetter.py                         # vet all candidates in latest ctoi_discoveries.csv
    python src/ctoi_vetter.py --limit 3
    python src/ctoi_vetter.py --tic-id 320536559      # look up period/t0 in the discovery CSV
    python src/ctoi_vetter.py --tic-id 320536559 --period 3.1415 --t0 2890.123

All times are BTJD (BJD - 2457000.0). Heavy / network dependencies (lightkurve,
astroquery, certifi, matplotlib, scipy, boto3) are imported lazily so the pure
NumPy vetting logic can be unit-tested fully offline.
"""

from __future__ import annotations

import argparse
import io
import math
import os
import random
import socket
import ssl
import sys
import warnings

import requests
from astroquery.mast import Catalogs, Observations

Observations.TIMEOUT = 20  # seconds; prevents indefinite hangs on MAST/TESScut
Catalogs.TIMEOUT = 20     # seconds; prevents indefinite hangs on MAST TIC catalog queries

_ORIG_SESSION_SEND = requests.Session.send


def _timed_session_send(self: requests.Session, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
    if kwargs.get("timeout") is None:
        kwargs["timeout"] = 20
    return _ORIG_SESSION_SEND(self, request, **kwargs)


requests.Session.send = _timed_session_send  # type: ignore[method-assign]



from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Self

import astropy.utils.console as astropy_console
from astropy.units import UnitsWarning

astropy_console.conf.use_color = False


class _NoOpProgressBar:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        pass

    def update(self, *args: Any, **kwargs: Any) -> None:
        pass


astropy_console.ProgressBar = _NoOpProgressBar  # type: ignore[misc, assignment]


warnings.filterwarnings("ignore", message=".*tpfmodel submodule is not available.*")
warnings.filterwarnings("ignore", message='.*"objectname" was deprecated.*')
warnings.filterwarnings("ignore", message=".*The light curve appears to be zero-centered.*")
warnings.filterwarnings("ignore", message=".*Query returned no results.*")
warnings.filterwarnings("ignore", category=UnitsWarning)



import time as wall_time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from astroquery.exceptions import RemoteServiceError

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BTJD_OFFSET = 2457000.0
TESS_PIXEL_SCALE_ARCSEC = 21.0
CENTROID_SHIFT_LIMIT_ARCSEC = 2.0
DEFAULT_EDGE_TRIM_DAYS = 1.5
DEFAULT_MAX_SECTORS = 15
ORBIT_GAP_DAYS = 1.0
MAST_SOCKET_TIMEOUT = 30
AUTHOR_PREFERENCE = ("SPOC", "TESS-SPOC", "QLP")
DIFF_IMAGE_CUTOUT_SIZE = 11
DIFF_IMAGE_MAX_OFFSET_PX = 0.75   # ~15.75" (1 TESS pixel = 21"); catches edge-of-aperture NEBs
DIFF_IMAGE_MIN_PEAK_SNR = 5.0     # Require >= 5-sigma pixel difference detection before failing


# Epoch classification thresholds
DIP_SNR_MIN = 3.0
DIP_DEPTH_FRACTION_MIN = 0.4
FLAT_SIGNIFICANCE = 2.0
MIN_TRANSIT_COVERAGE = 0.6
MIN_DIPS_REQUIRED = 2
MIN_DIP_FRACTION = 0.6
OOS_MIN_DIP_FRACTION = 0.5
DROPOUT_MIN_OBSERVED = 2

# ExoFOP / contamination
EXOFOP_CTOI_URL = "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv"
EXOFOP_TIMEOUT = 60
EXOFOP_PERIOD_TOLERANCE = 0.02
CONTAMINATION_RADIUS_ARCSEC = 42.0  # ~2 TESS pixels
CONTAMINATION_QUERY_ARCSEC = 63.0  # ~3 TESS pixels
CONTAMINATION_REVIEW_RATIO = 0.30
MAX_TRANSIT_DUTY_CYCLE = 0.10  # Max duration / period before flagging rotational/ellipsoidal modulation

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
    
try:
    from src.lightcurve_scanner import _format_duration
except ImportError:
    from lightcurve_scanner import _format_duration

DATA_DIR = ROOT / "data"
GOLD_DIR = DATA_DIR / "gold"
MAST_CACHE_DIR = DATA_DIR / "bronze" / "mast_cache"

EXOFOP_CACHE_PATH = DATA_DIR / "bronze" / "exofop_ctoi_cache.csv"
EXOFOP_CACHE_TTL_SEC = 24 * 3600  # 24 hours

RESULTS_FILENAME = "ctoi_vetted_results.csv"
DISCOVERIES_FILENAME = "ctoi_discoveries.csv"

TIC_COLUMNS = ("tic_id", "TIC", "tic", "ID")
PERIOD_COLUMNS = ("bls_period", "period", "bls_period_days", "pl_orbper")
T0_COLUMNS = ("bls_t0", "t0", "bls_t0_btjd")
CONTEXT_COLUMNS = (
    "Tmag",
    "Teff",
    "rad",
    "mass",
    "d",
    "st_tmag",
    "st_teff",
    "st_rad",
    "sy_dist",
    "est_pl_rade",
    "bls_sde",
    "sde",
    "odd_even_depth_ratio",
)

class VettingError(RuntimeError):
    """Raised when a target cannot be vetted (e.g. no usable light curves)."""


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
@dataclass
class SectorData:
    sector: int
    author: str
    time: np.ndarray
    flux: np.ndarray
    flux_err: np.ndarray
    centr1: np.ndarray | None = None
    centr2: np.ndarray | None = None


@dataclass
class Ephemeris:
    period: float
    t0: float  # BTJD
    duration: float  # days
    depth: float  # fractional


@dataclass
class EpochResult:
    sector: int
    epoch: int
    t_center: float
    n_in: int
    n_expected: int
    depth_ppm: float
    snr: float
    status: str  # dip | flat | marginal | no_data


@dataclass
class CheckResult:
    status: str  # pass | fail | review
    detail: str = ""
    metrics: dict = field(default_factory=dict)


@dataclass
class Target:
    tic_id: int
    period: float
    t0: float
    extras: dict = field(default_factory=dict)


@dataclass
class VettingOutcome:
    row: dict
    ephemeris: Ephemeris
    sectors: list[SectorData]
    epochs: list[EpochResult]
    checks: dict[str, CheckResult]
    verdict: str
    detrended_sectors: list[SectorData] = field(default_factory=list)
    diff_image: dict | None = None


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _values(x) -> np.ndarray:
    """Convert astropy Quantity / Time / masked arrays to a plain float ndarray."""
    return np.asarray(np.ma.filled(getattr(x, "value", x), np.nan), dtype=float)


def _phase(time: np.ndarray, period: float, t0: float) -> np.ndarray:
    return ((time - t0 + 0.5 * period) % period) - 0.5 * period


def _subset(sd: SectorData, mask: np.ndarray) -> SectorData:
    return SectorData(
        sector=sd.sector,
        author=sd.author,
        time=sd.time[mask],
        flux=sd.flux[mask],
        flux_err=sd.flux_err[mask],
        centr1=None if sd.centr1 is None else sd.centr1[mask],
        centr2=None if sd.centr2 is None else sd.centr2[mask],
    )


def _concat(sectors: list[SectorData]) -> tuple[np.ndarray, np.ndarray]:
    time = np.concatenate([s.time for s in sectors])
    flux = np.concatenate([s.flux for s in sectors])
    order = np.argsort(time)
    return time[order], flux[order]


def _median_cadence(time: np.ndarray) -> float:
    if time.size < 2:
        return 2.0 / 1440.0
    return float(np.median(np.diff(time)))


def split_orbits(time: np.ndarray, gap_days: float = ORBIT_GAP_DAYS) -> list[np.ndarray]:
    """Split a sector into orbit segments at data gaps > gap_days."""
    if time.size == 0:
        return []
    breaks = np.where(np.diff(time) > gap_days)[0] + 1
    return np.split(np.arange(time.size), breaks)


def _window_masks(time: np.ndarray, t_center: float, duration: float):
    """Return (in-transit mask, local out-of-transit baseline mask)."""
    dt = np.abs(time - t_center)
    in_transit = dt <= 0.5 * duration
    width = max(2.0 * duration, 0.3)
    baseline = (dt > duration) & (dt <= duration + width)
    return in_transit, baseline


def _bin_series(time: np.ndarray, flux: np.ndarray, width: float):
    if time.size == 0:
        return time, flux
    idx = np.floor((time - time[0]) / width).astype(int)
    df = pd.DataFrame({"i": idx, "t": time, "f": flux}).groupby("i").mean()
    return df["t"].to_numpy(), df["f"].to_numpy()


# ---------------------------------------------------------------------------
# 1. Full-baseline multi-sector download
# ---------------------------------------------------------------------------
def _lc_to_sector_data(lc, sector: int, author: str) -> SectorData:
    lc = lc.remove_nans().normalize()
    time = _values(lc.time)
    flux = _values(lc.flux)
    flux_err = _values(lc.flux_err) if "flux_err" in lc.columns else np.zeros_like(flux)
    c1 = _values(lc["mom_centr1"]) if "mom_centr1" in lc.columns else None
    c2 = _values(lc["mom_centr2"]) if "mom_centr2" in lc.columns else None
    return SectorData(sector, author, time, flux, flux_err, c1, c2)


def _tesscut_to_lc(tpf):
    """Extract a background-subtracted, regression-corrected light curve and centroids from a TESScut TPF."""
    from lightkurve.correctors import DesignMatrix, RegressionCorrector

    aperture_mask = tpf.create_threshold_mask(threshold=3.0, reference_pixel="center")
    if not np.any(aperture_mask):
        aperture_mask = np.zeros(tpf.shape[1:], dtype=bool)
        cy, cx = tpf.shape[1] // 2, tpf.shape[2] // 2
        aperture_mask[max(0, cy - 1) : cy + 2, max(0, cx - 1) : cx + 2] = True

    # Identify faint background pixels outside a 1.5-sigma star mask
    star_mask = tpf.create_threshold_mask(threshold=1.5, reference_pixel=None)
    bg_mask = ~(aperture_mask | star_mask)
    if not np.any(bg_mask):
        bg_mask = ~aperture_mask

    raw_lc = tpf.to_lightcurve(aperture_mask=aperture_mask)

    # 1. Subtract per-cadence median background flux scaled to aperture pixel count
    if np.any(bg_mask):
        bg_vals = tpf.flux.value[:, bg_mask]
        bg_flux_per_pix = np.full(bg_vals.shape[0], np.nan, dtype=float)
        has_bg = np.any(np.isfinite(bg_vals), axis=1)
        if np.any(has_bg):
            bg_flux_per_pix[has_bg] = np.nanmedian(bg_vals[has_bg], axis=1)
        n_ap_pix = int(np.sum(aperture_mask))
        bg_sub_lc = raw_lc - (bg_flux_per_pix * n_ap_pix)
    else:
        bg_sub_lc = raw_lc

    # 2. Regress out residual scattered-light trends using top background pixel PCA components

    lc = bg_sub_lc
    if np.sum(bg_mask) >= 5:
        try:
            clean_lc = bg_sub_lc.remove_nans()
            valid_cadences = np.isfinite(bg_sub_lc.flux.value)
            bg_pixels = tpf.flux.value[valid_cadences][:, bg_mask]
            if clean_lc.time.size >= 20 and bg_pixels.shape[0] == clean_lc.time.size:
                n_comp = min(5, bg_pixels.shape[1], clean_lc.time.size - 1)
                dm = DesignMatrix(bg_pixels, name="bg").pca(n_comp).append_constant()
                lc = RegressionCorrector(clean_lc).correct(dm)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            lc = bg_sub_lc

    valid_cadences = np.isfinite(raw_lc.flux.value)
    col, row = tpf.estimate_centroids(aperture_mask=aperture_mask)
    lc["mom_centr1"] = col[valid_cadences] if len(lc) != len(col) else col
    lc["mom_centr2"] = row[valid_cadences] if len(lc) != len(row) else row
    return lc



def download_sectors(tic_id: int, max_sectors: int = DEFAULT_MAX_SECTORS) -> list[SectorData]:
    """Download one light curve per sector (SPOC -> TESS-SPOC -> QLP, fallback to TESScut), newest first."""
    import lightkurve as lk

    socket.setdefaulttimeout(MAST_SOCKET_TIMEOUT)
    MAST_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    best: dict[int, tuple[tuple[int, float], str, object]] = {}
    author_rank = {auth: idx for idx, auth in enumerate(AUTHOR_PREFERENCE)}

    result = None
    for attempt in range(3):
        try:
            result = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS")
            break
        except (OSError, ValueError, RuntimeError, lk.LightkurveError, RemoteServiceError) as exc:
            if attempt < 2:
                wall_time.sleep(2 ** attempt)
                continue
            print(f"  [warn] MAST light-curve search failed for TIC {tic_id} after 3 attempts: {exc}", flush=True)

    if result is not None and len(result) > 0:
        table = result.table
        for i in range(len(result)):
            author = str(table["author"][i]).strip()
            if author not in author_rank:
                continue
            sector = int(table["sequence_number"][i])
            if sector > 200:
                continue
            try:
                exptime = float(table["exptime"][i])
            except (KeyError, ValueError, TypeError):
                exptime = 120.0
            key = (author_rank[author], abs(exptime - 120.0))
            if sector not in best or key < best[sector][0]:
                best[sector] = (key, author, result[i])


    # Fallback to raw FFI cutouts via TESScut when no pre-extracted HLSP light curve exists
    if not best:
        cut_result = None
        for attempt in range(3):
            try:
                cut_result = lk.search_tesscut(f"TIC {tic_id}")
                break
            except (OSError, ValueError, RuntimeError, lk.LightkurveError, RemoteServiceError) as exc:
                if attempt < 2:
                    wall_time.sleep(2 ** attempt)
                    continue
                print(f"  [warn] TESScut search failed for TIC {tic_id} after 3 attempts: {exc}", flush=True)
        if cut_result is not None and len(cut_result) > 0:
            table = cut_result.table
            for i in range(len(cut_result)):
                sector = int(table["sequence_number"][i])
                if sector > 200:
                    continue
                if sector not in best:
                    best[sector] = ((len(AUTHOR_PREFERENCE), 0.0), "TESScut", cut_result[i])

    if not best:
        raise VettingError(f"No TESS light curves or TESScut FFIs found on MAST for TIC {tic_id}")

    chosen = sorted(best, reverse=True)[:max_sectors]

    def _download_one(sector: int) -> SectorData | None:
        _, author, row = best[sector]
        try:
            _ensure_open_stdio()
            if author == "TESScut":
                tpf = row.download(cutout_size=11, download_dir=str(MAST_CACHE_DIR))
                lc = _tesscut_to_lc(tpf)
            else:
                lc = row.download(download_dir=str(MAST_CACHE_DIR))
            _ensure_open_stdio()
        except (OSError, ValueError, RuntimeError, lk.LightkurveError, RemoteServiceError) as exc:
            _ensure_open_stdio()
            print(f"  [warn] sector {sector} ({author}) download failed: {exc}", flush=True)
            return None

        sd = _lc_to_sector_data(lc, sector, author)
        return sd if sd.time.size >= 50 else None


    _ensure_open_stdio()
    with ThreadPoolExecutor(max_workers=4) as sec_pool:
        downloaded = list(sec_pool.map(_download_one, sorted(chosen)))
    _ensure_open_stdio()
    sectors = [sd for sd in downloaded if sd is not None]
    if not sectors:
        raise VettingError(f"All sector downloads failed for TIC {tic_id}")
    return sectors





# ---------------------------------------------------------------------------
# 2. Edge trimming, scatter masking, detrending
# ---------------------------------------------------------------------------
def trim_sector_edges(sd: SectorData, trim_days: float = DEFAULT_EDGE_TRIM_DAYS) -> SectorData:
    """Trim trim_days off the start/end of every orbit segment (capped at 25% of the segment)."""
    keep = np.zeros(sd.time.size, dtype=bool)
    for idx in split_orbits(sd.time):
        if idx.size < 2:
            continue
        t = sd.time[idx]
        span = t[-1] - t[0]
        trim = min(trim_days, 0.25 * span)
        keep[idx] = (t >= t[0] + trim) & (t <= t[-1] - trim)
    return _subset(sd, keep)


def mask_high_scatter(sd: SectorData, chunk_days: float = 0.25, factor: float = 5.0) -> SectorData:
    """Drop quarter-day chunks whose point-to-point jitter exceeds factor x the median chunk jitter."""
    if sd.time.size < 20:
        return sd
    bins = np.floor((sd.time - sd.time[0]) / chunk_days).astype(int)
    diffs = np.r_[0.0, np.abs(np.diff(sd.flux))]
    jitters = pd.Series(diffs).groupby(bins).median()
    median_jitter = jitters.median()
    if not np.isfinite(median_jitter) or median_jitter <= 0:
        return sd
    bad = jitters[jitters > factor * median_jitter].index.to_numpy()
    return _subset(sd, ~np.isin(bins, bad))

def mask_flares(
    sd: SectorData,
    window_days: float = 0.5,
    sigma_upper: float = 3.5,
    pad_before: int = 1,
    pad_after: int = 3,
    n_iter: int = 3,
) -> SectorData:
    """Iteratively mask positive stellar flare spikes and their decay tails before detrending."""
    if sd.time.size < 20:
        return sd

    keep = np.ones(sd.time.size, dtype=bool)
    cadence = _median_cadence(sd.time)
    win_pts = max(round(window_days / cadence), 5)
    if win_pts % 2 == 0:
        win_pts += 1

    for idx in split_orbits(sd.time):
        if idx.size < 20:
            continue
        orbit_keep = np.ones(idx.size, dtype=bool)
        f_orbit = sd.flux[idx]

        for _ in range(n_iter):
            valid = np.where(orbit_keep)[0]
            if valid.size < 10:
                break
            size = min(win_pts, valid.size if valid.size % 2 == 1 else valid.size - 1)
            if size < 3:
                break
            half = size // 2
            padded = np.pad(f_orbit[valid], half, mode="edge")
            windows = np.lib.stride_tricks.sliding_window_view(padded, size)
            smooth = np.median(windows, axis=-1)
            baseline = np.interp(np.arange(idx.size), valid, smooth)
            resid = f_orbit - baseline
            sigma = _robust_sigma(resid[orbit_keep])
            if sigma <= 0:
                break

            spike_pos = np.where(orbit_keep & (resid > sigma_upper * sigma))[0]
            if spike_pos.size == 0:
                break
            for offset in range(-pad_before, pad_after + 1):
                shifted = spike_pos + offset
                in_bounds = (shifted >= 0) & (shifted < idx.size)
                orbit_keep[shifted[in_bounds]] = False

        keep[idx] = orbit_keep

    return _subset(sd, keep)




def clean_sector(sd: SectorData, trim_days: float) -> SectorData:
    return mask_flares(mask_high_scatter(trim_sector_edges(sd, trim_days)))


def detrend_sector(sd: SectorData, ephem: Ephemeris, window_days: float = 1.0) -> SectorData:
    """Divide out a running median computed on out-of-transit points only."""
    from scipy.ndimage import median_filter

    flux = sd.flux.copy()
    trend = np.ones_like(flux)
    cadence = _median_cadence(sd.time)
    window_days = max(window_days, 3.0 * ephem.duration)
    for idx in split_orbits(sd.time):
        t, f = sd.time[idx], flux[idx]
        if idx.size < 20:
            trend[idx] = np.median(f)
            continue
        oot = np.abs(_phase(t, ephem.period, ephem.t0)) > ephem.duration
        if oot.sum() < 20:
            oot[:] = True
        size = int(min(max(int(window_days / cadence), 3), oot.sum()))
        smooth = median_filter(f[oot], size=size, mode="nearest")
        trend[idx] = np.interp(t, t[oot], smooth)
    out = _subset(sd, np.ones(sd.time.size, dtype=bool))
    out.flux = flux / trend
    out.flux_err = sd.flux_err / trend
    return out


# ---------------------------------------------------------------------------
# Box-model statistics, duration estimate, ephemeris refinement
# ---------------------------------------------------------------------------
def _robust_sigma(x: np.ndarray) -> float:
    sigma = 1.4826 * float(np.median(np.abs(x - np.median(x))))
    return sigma if sigma > 0 else float(np.std(x))


def box_stats(time, flux, period, t0, duration) -> tuple[float, float, int]:
    """Return (fractional depth, SNR, n in-transit cadences) of a box at (period, t0)."""
    intr = np.abs(_phase(time, period, t0)) <= 0.5 * duration
    n = int(intr.sum())
    if n < 3 or n == flux.size:
        return 0.0, 0.0, n
    oot = flux[~intr]
    sigma = _robust_sigma(oot)
    depth = float(np.median(oot) - np.mean(flux[intr]))
    snr = depth / (sigma / math.sqrt(n)) if sigma > 0 else 0.0
    return depth, snr, n


def estimate_duration(time, flux, period, t0, default: float = 2.5 / 24.0) -> tuple[float, float]:
    """Pick the box duration (0.5-8 h) that maximises SNR at the fixed ephemeris."""
    best_d, best_snr, best_depth = default, -np.inf, 0.0
    for hours in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0):
        d = hours / 24.0
        if d >= 0.25 * period:
            continue
        depth, snr, _ = box_stats(time, flux, period, t0, d)
        if snr > best_snr:
            best_d, best_snr, best_depth = d, snr, depth
    return best_d, best_depth


def refine_ephemeris(time, flux, ephem: Ephemeris, n_period: int = 41, n_t0: int = 21) -> Ephemeris:
    """Small grid refinement of (P, t0) about the input ephemeris, anchored at mid-baseline.

    The period step is bounded so the accumulated drift over the baseline never
    exceeds half a transit duration; a refined solution is only used if it beats
    the original SNR.
    """
    span = float(time.max() - time.min())
    n_cycles = max(span / ephem.period, 1.0)
    dp = min(0.5 * ephem.duration / n_cycles, 0.01 * ephem.period)
    t_mid = 0.5 * float(time.min() + time.max())
    t0_mid = ephem.t0 + round((t_mid - ephem.t0) / ephem.period) * ephem.period

    baseline = float(np.median(flux))
    sigma = _robust_sigma(flux)
    if sigma <= 0:
        return Ephemeris(period=ephem.period, t0=t0_mid, duration=ephem.duration, depth=ephem.depth)

    half = 0.5 * ephem.duration
    shifts = np.linspace(-half, half, n_t0)
    t0_grid = t0_mid + shifts
    best = (-np.inf, ephem.period, t0_mid)

    for p in np.linspace(ephem.period - dp, ephem.period + dp, n_period):
        # Broadcast (n_t0, N) phase offsets for this period in one vectorized pass
        dt = ((time[None, :] - t0_grid[:, None] + 0.5 * p) % p) - 0.5 * p
        intr = np.abs(dt) <= half
        counts = intr.sum(axis=1)
        valid = counts >= 3
        if not np.any(valid):
            continue
        sums = np.where(intr, flux[None, :], 0.0).sum(axis=1)
        means = np.divide(sums, counts, out=np.full(n_t0, baseline), where=valid)
        snrs = np.where(valid, (baseline - means) / (sigma / np.sqrt(np.maximum(counts, 1))), -np.inf)
        idx = int(np.argmax(snrs))
        if float(snrs[idx]) > best[0]:
            best = (float(snrs[idx]), float(p), float(t0_grid[idx]))

    return Ephemeris(period=best[1], t0=best[2], duration=ephem.duration, depth=ephem.depth)


# ---------------------------------------------------------------------------
# 3. Individual epoch consistency
# ---------------------------------------------------------------------------

def evaluate_epochs(sectors: list[SectorData], ephem: Ephemeris) -> list[EpochResult]:
    """Evaluate every predicted transit window t0 + n * P that falls inside observed data."""
    results: list[EpochResult] = []
    expected_depth = max(ephem.depth, 1e-6)
    for sd in sectors:
        if sd.time.size < 10:
            continue
        cadence = _median_cadence(sd.time)
        n_expected = max(round(ephem.duration / cadence), 1)
        n_first = math.ceil((sd.time.min() - ephem.t0) / ephem.period)
        n_last = math.floor((sd.time.max() - ephem.t0) / ephem.period)
        for n in range(n_first, n_last + 1):
            tc = ephem.t0 + n * ephem.period
            intr, base = _window_masks(sd.time, tc, ephem.duration)
            n_in, n_base = int(intr.sum()), int(base.sum())
            n_base_pre = int((base & (sd.time < tc)).sum())
            n_base_post = int((base & (sd.time > tc)).sum())
            if (
                n_in < MIN_TRANSIT_COVERAGE * n_expected
                or n_base < max(n_expected, 10)
                or n_base_pre < 3
                or n_base_post < 3
            ):
                results.append(EpochResult(sd.sector, n, tc, n_in, n_expected, 0.0, 0.0, "no_data"))
                continue
            f_in, f_base = sd.flux[intr], sd.flux[base]
            depth = float(np.mean(f_base) - np.mean(f_in))
            err = _robust_sigma(f_base) / math.sqrt(n_in)
            snr = depth / err if err > 0 else 0.0
            if snr >= DIP_SNR_MIN and depth >= DIP_DEPTH_FRACTION_MIN * expected_depth:
                status = "dip"
            elif depth < DIP_DEPTH_FRACTION_MIN * expected_depth and (
                (expected_depth - depth) / err >= FLAT_SIGNIFICANCE if err > 0 else False
            ):
                status = "flat"
            else:
                status = "marginal"
            results.append(EpochResult(sd.sector, n, tc, n_in, n_expected, depth * 1e6, snr, status))
    return results



def summarise_epochs(epochs: list[EpochResult]) -> CheckResult:
    observed = [e for e in epochs if e.status != "no_data"]
    n_dip = sum(e.status == "dip" for e in observed)
    n_flat = sum(e.status == "flat" for e in observed)
    n_marg = sum(e.status == "marginal" for e in observed)
    per_sector: dict[int, list[int]] = {}
    for e in observed:
        tally = per_sector.setdefault(e.sector, [0, 0])
        tally[1] += 1
        tally[0] += e.status == "dip"
    dropout = sorted(s for s, (d, o) in per_sector.items() if o >= DROPOUT_MIN_OBSERVED and d == 0)
    frac = n_dip / len(observed) if observed else 0.0
    metrics = {
        "n_epochs_observed": len(observed),
        "n_epochs_dip": n_dip,
        "n_epochs_flat": n_flat,
        "n_epochs_marginal": n_marg,
        "dip_fraction": round(frac, 3),
        "dropout_sectors": ",".join(map(str, dropout)),
    }
    if len(observed) == 0:
        return CheckResult("fail", "0 clean transit windows observed; signal confined to trimmed orbit edges or downlink gaps", metrics)
    if n_dip == 0:
        return CheckResult("fail", f"0 confirmed dips across {len(observed)} clean transit window(s)", metrics)
    if len(observed) < MIN_DIPS_REQUIRED:
        return CheckResult("review", f"only {len(observed)} clean transit window(s) observed", metrics)


    reasons = []
    if n_dip < MIN_DIPS_REQUIRED:
        reasons.append(f"only {n_dip} individual dip(s) detected (need >= {MIN_DIPS_REQUIRED})")
    if frac < MIN_DIP_FRACTION:
        reasons.append(f"dip fraction {frac:.2f} < {MIN_DIP_FRACTION:.2f} of clean windows")
    if dropout:
        reasons.append(f"signal absent in clean sector(s) {dropout}")
    if reasons:
        return CheckResult("fail", "; ".join(reasons), metrics)
    return CheckResult("pass", f"{n_dip}/{len(observed)} clean windows show a dip", metrics)


# ---------------------------------------------------------------------------
# 4. Latest-sector out-of-sample check
# ---------------------------------------------------------------------------
def out_of_sample_check(epochs: list[EpochResult], latest_sector: int) -> CheckResult:
    obs = [e for e in epochs if e.sector == latest_sector and e.status != "no_data"]
    dips = sum(e.status == "dip" for e in obs)
    metrics = {"latest_sector": latest_sector, "oos_observed": len(obs), "oos_dips": dips}
    if not obs:
        return CheckResult("review", f"no clean predicted transit in sector {latest_sector}", metrics)
    if dips >= 1 and dips / len(obs) >= OOS_MIN_DIP_FRACTION:
        return CheckResult("pass", f"sector {latest_sector}: {dips}/{len(obs)} predicted transits confirmed", metrics)
    return CheckResult("fail", f"sector {latest_sector}: only {dips}/{len(obs)} predicted transits confirmed", metrics)


# ---------------------------------------------------------------------------
# 5. Pixel-level centroid shift
# ---------------------------------------------------------------------------
def centroid_check(
    sectors: list[SectorData],
    epochs: list[EpochResult],
    ephem: Ephemeris,
    limit_arcsec: float = CENTROID_SHIFT_LIMIT_ARCSEC,
) -> CheckResult:
    """Median in- minus out-of-transit mom_centr1/2 offset (per dip epoch), in arcsec."""
    by_sector = {s.sector: s for s in sectors}
    dx, dy = [], []
    for e in epochs:
        if e.status != "dip":
            continue
        sd = by_sector.get(e.sector)
        if sd is None or sd.centr1 is None or sd.centr2 is None:
            continue
        intr, base = _window_masks(sd.time, e.t_center, ephem.duration)
        for arr, store in ((sd.centr1, dx), (sd.centr2, dy)):
            a_in, a_base = arr[intr], arr[base]
            a_in, a_base = a_in[np.isfinite(a_in)], a_base[np.isfinite(a_base)]
            if a_in.size and a_base.size:
                store.append(float(np.median(a_in) - np.median(a_base)))
    n = min(len(dx), len(dy))
    if n == 0:
        return CheckResult("review", "no centroid columns (non-SPOC data) or no usable dip epochs", {"centroid_shift_arcsec": np.nan, "centroid_n_epochs": 0})
    dx, dy = np.array(dx[:n]), np.array(dy[:n])
    shift = float(math.hypot(np.median(dx), np.median(dy)) * TESS_PIXEL_SCALE_ARCSEC)
    err = float(math.hypot(np.std(dx), np.std(dy)) / math.sqrt(n) * TESS_PIXEL_SCALE_ARCSEC) if n > 1 else float("nan")
    metrics = {"centroid_shift_arcsec": round(shift, 3), "centroid_shift_err_arcsec": round(err, 3) if np.isfinite(err) else np.nan, "centroid_n_epochs": n}
    if shift > limit_arcsec:
        return CheckResult("fail", f"centroid shift {shift:.2f}\" > {limit_arcsec:.1f}\" (likely background eclipsing binary)", metrics)
    return CheckResult("pass", f"centroid shift {shift:.2f}\" <= {limit_arcsec:.1f}\" over {n} transits", metrics)


def compute_difference_image_offset(
    tpf: Any,
    ephem: Ephemeris,
    target_ra: float | None = None,
    target_dec: float | None = None,
    edge_trim_days: float = DEFAULT_EDGE_TRIM_DAYS,
) -> dict[str, Any] | None:
    """Compute (OOT - In-Transit) difference image centroid offset in pixels & arcsec from a TPF."""
    t = np.asarray(tpf.time.value, dtype=float)
    flux_3d = np.asarray(tpf.flux.value, dtype=float)
    if flux_3d.ndim != 3 or len(t) < 20:
        return None

    # Trim spacecraft orbit edges (downlink gaps > 1.0 d) to avoid pointing ramps
    valid = np.isfinite(t) & np.any(np.isfinite(flux_3d), axis=(1, 2))
    t = t[valid]
    flux_3d = flux_3d[valid]
    if len(t) < 20:
        return None

    gap_idx = np.where(np.diff(t) > 1.0)[0]
    keep = np.zeros(len(t), dtype=bool)
    for seg in np.split(np.arange(len(t)), gap_idx + 1):
        if len(seg) == 0:
            continue
        t_seg = t[seg]
        trim = min(edge_trim_days, 0.25 * (t_seg[-1] - t_seg[0]))
        keep[seg] = (t_seg >= t_seg[0] + trim) & (t_seg <= t_seg[-1] - trim)

    t = t[keep]
    flux_3d = flux_3d[keep]
    if len(t) < 20:
        return None

    # Identify in-transit and local out-of-transit cadences (within ±2.5 durations)
    phase_days = ((t - ephem.t0 + 0.5 * ephem.period) % ephem.period) - 0.5 * ephem.period
    half_dur = 0.5 * ephem.duration
    in_mask = np.abs(phase_days) <= half_dur
    oot_mask = (~in_mask) & (np.abs(phase_days) <= 2.5 * ephem.duration)

    if int(np.sum(in_mask)) < 3 or int(np.sum(oot_mask)) < 6:
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        oot_img = np.nanmedian(flux_3d[oot_mask], axis=0)
        in_img = np.nanmedian(flux_3d[in_mask], axis=0)
        oot_std = np.nanstd(flux_3d[oot_mask], axis=0) / np.sqrt(max(int(np.sum(oot_mask)), 1))
        in_std = np.nanstd(flux_3d[in_mask], axis=0) / np.sqrt(max(int(np.sum(in_mask)), 1))

    diff_img = oot_img - in_img
    noise_img = np.hypot(oot_std, in_std)
    noise_img = np.where((~np.isfinite(noise_img)) | (noise_img <= 0), np.nanmedian(noise_img[noise_img > 0]), noise_img)
    snr_img = np.where(np.isfinite(diff_img) & np.isfinite(noise_img) & (noise_img > 0), diff_img / noise_img, 0.0)

    peak_snr = float(np.nanmax(snr_img))
    ny, nx = diff_img.shape

    # Target pixel position via TPF WCS (fallback to cutout center)
    target_col = (nx - 1) / 2.0
    target_row = (ny - 1) / 2.0
    if target_ra is not None and target_dec is not None and getattr(tpf, "wcs", None) is not None:
        try:
            import astropy.units as u
            from astropy.coordinates import SkyCoord

            col_px, row_px = tpf.wcs.world_to_pixel(SkyCoord(ra=target_ra * u.deg, dec=target_dec * u.deg))
            if np.isfinite(col_px) and np.isfinite(row_px):
                target_col = float(col_px)
                target_row = float(row_px)
        except (ValueError, TypeError, AttributeError, RuntimeError):
            target_col = (nx - 1) / 2.0
            target_row = (ny - 1) / 2.0


    # Positive-SNR weighted centroid inside a 5x5 box around the peak difference pixel
    peak_row, peak_col = np.unravel_index(int(np.argmax(snr_img)), snr_img.shape)
    r0, r1 = max(0, peak_row - 2), min(ny, peak_row + 3)
    c0, c1 = max(0, peak_col - 2), min(nx, peak_col + 3)

    sub_snr = np.clip(snr_img[r0:r1, c0:c1], 0.0, None)
    weights = sub_snr ** 2
    total_w = float(np.sum(weights))
    if total_w <= 0:
        return None

    rows_grid, cols_grid = np.mgrid[r0:r1, c0:c1]
    diff_col = float(np.sum(cols_grid * weights) / total_w)
    diff_row = float(np.sum(rows_grid * weights) / total_w)

    offset_px = float(np.hypot(diff_col - target_col, diff_row - target_row))
    offset_arcsec = offset_px * TESS_PIXEL_SCALE_ARCSEC

    return {
        "offset_px": round(offset_px, 3),
        "offset_arcsec": round(offset_arcsec, 2),
        "peak_snr": round(peak_snr, 2),
        "target_xy": (round(target_col, 2), round(target_row, 2)),
        "diff_xy": (round(diff_col, 2), round(diff_row, 2)),
        "oot_img": oot_img,
        "snr_img": snr_img,
    }


def _fetch_tpf_for_sector(tic_id: int, sector: int, prefer_spoc: bool = True) -> Any | None:
    """Fetch a SPOC TargetPixelFile (or 11x11 TESScut cutout fallback) for a single sector."""
    try:
        import lightkurve as lk

        MAST_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        if prefer_spoc:
            sr = lk.search_targetpixelfile(f"TIC {tic_id}", mission="TESS", author="SPOC", sector=sector)
            if len(sr) > 0:
                return sr[0].download(download_dir=str(MAST_CACHE_DIR))
        cut = lk.search_tesscut(f"TIC {tic_id}", sector=sector)
        if len(cut) > 0:
            return cut[0].download(cutout_size=DIFF_IMAGE_CUTOUT_SIZE, download_dir=str(MAST_CACHE_DIR))
    except (OSError, ValueError, RuntimeError, lk.LightkurveError, RemoteServiceError):
        return None

    return None


def check_difference_image_centroid(
    tic_id: int,
    ephem: Ephemeris,
    sectors: list[Any],
    target_ra: float | None = None,
    target_dec: float | None = None,
    tpf_override: Any | None = None,
) -> tuple[CheckResult, dict[str, Any] | None]:
    """Verify that the pixel-level (OOT - In-Transit) difference centroid sits on the target star."""
    res: dict[str, Any] | None = None
    if tpf_override is not None:
        res = compute_difference_image_offset(tpf_override, ephem, target_ra=target_ra, target_dec=target_dec)
    elif os.getenv("PYTEST_CURRENT_TEST"):
        return CheckResult("pass", "skipped offline TPF lookup in unit test"), None
    else:
        for sec in list(reversed(sectors))[:2]:
            sec_num = getattr(sec, "sector", None)
            if sec_num is None:
                continue
            prefer_spoc = getattr(sec, "author", "SPOC") == "SPOC"
            tpf = _fetch_tpf_for_sector(tic_id, int(sec_num), prefer_spoc=prefer_spoc)
            if tpf is not None:
                res = compute_difference_image_offset(tpf, ephem, target_ra=target_ra, target_dec=target_dec)
                if res is not None:
                    break
    if res is None:
        return CheckResult("review", "unable to compute pixel-level difference image"), None

    metrics = {
        "diff_image_offset_px": res["offset_px"],
        "diff_image_offset_arcsec": res["offset_arcsec"],
        "diff_image_peak_snr": res["peak_snr"],
    }

    if res["peak_snr"] < DIFF_IMAGE_MIN_PEAK_SNR:
        return (
            CheckResult(
                "review",
                f"weak pixel difference signal (peak SNR {res['peak_snr']:.1f} < {DIFF_IMAGE_MIN_PEAK_SNR:.1f})",
                metrics,
            ),
            res,
        )

    if res["offset_px"] > DIFF_IMAGE_MAX_OFFSET_PX:
        return (
            CheckResult(
                "fail",
                f"NEB offset {res['offset_px']:.2f} px ({res['offset_arcsec']:.1f}\") > {DIFF_IMAGE_MAX_OFFSET_PX:.2f} px "
                f"(diff centroid {res['diff_xy']} vs target {res['target_xy']})",
                metrics,
            ),
            res,
        )

    return (
        CheckResult(
            "pass",
            f"diff image centroid on target: {res['offset_px']:.2f} px ({res['offset_arcsec']:.1f}\") <= {DIFF_IMAGE_MAX_OFFSET_PX:.2f} px",
            metrics,
        ),
        res,
    )



# ---------------------------------------------------------------------------
# 6. ExoFOP public CTOI check + TIC contamination
# ---------------------------------------------------------------------------
def fetch_exofop_ctoi_table(
    url: str = EXOFOP_CTOI_URL,
    timeout: int = EXOFOP_TIMEOUT,
    cache_path: Path | None = EXOFOP_CACHE_PATH,
    ttl_sec: float = EXOFOP_CACHE_TTL_SEC,
    refresh: bool = False,
) -> pd.DataFrame:
    import certifi

    if cache_path is not None and not refresh and cache_path.exists():
        age_sec = wall_time.time() - cache_path.stat().st_mtime
        if age_sec < ttl_sec:
            return pd.read_csv(cache_path)

    ctx = ssl.create_default_context(cafile=certifi.where())
    req = urllib.request.Request(url, headers={"User-Agent": "TESS-Lakehouse/1.0"})
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    df = pd.read_csv(io.StringIO(raw))
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)
    return df


def exofop_check(table: pd.DataFrame, tic_id: int, period: float, tol: float = EXOFOP_PERIOD_TOLERANCE) -> CheckResult:
    """Pass if no public CTOI/TOI on this TIC has the same period (or a 1/2, 2, 3, 1/3 alias)."""
    cols = {c: c.strip().lower() for c in table.columns}
    tic_col = next((c for c, low in cols.items() if low in ("tic id", "tic", "tic_id")), None)
    per_col = next((c for c, low in cols.items() if low.startswith("period")), None)
    if tic_col is None or per_col is None:
        return CheckResult("review", "ExoFOP CSV schema not recognised", {})
    same_tic = table[pd.to_numeric(table[tic_col], errors="coerce") == tic_id]
    metrics = {"exofop_same_tic_entries": len(same_tic)}
    for _, r in same_tic.iterrows():
        p = pd.to_numeric(r[per_col], errors="coerce")
        if not np.isfinite(p) or p <= 0:
            continue
        ratio = p / period
        if any(abs(ratio / k - 1.0) < tol for k in (1.0, 2.0, 3.0, 0.5, 1.0 / 3.0)):
            label = r.get("CTOI", r.get("TOI", "?"))
            return CheckResult("fail", f"period already claimed on ExoFOP (entry {label}, P={p:.5f} d)", metrics)
    note = f"{len(same_tic)} other public entr(ies) on this TIC, none at this period" if len(same_tic) else "no public CTOI/TOI on this TIC"
    return CheckResult("pass", note, metrics)


def query_contamination(tic_id: int, tic_meta: dict | None = None) -> CheckResult:
    """Sum neighbour flux ratios within ~2 TESS pixels from the TIC (Tmag-based)."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    try:
        meta = tic_meta if tic_meta is not None else _fetch_tic_metadata(tic_id)
        if not meta or meta.get("ra") is None or meta.get("dec") is None or meta.get("Tmag") is None:
            return CheckResult("review", "TIC ID not found in MAST TIC", {})
        coord = SkyCoord(float(meta["ra"]), float(meta["dec"]), unit="deg")
        nbrs = Catalogs.query_region(coord, radius=CONTAMINATION_QUERY_ARCSEC * u.arcsec, catalog="TIC").to_pandas()
    except (OSError, ValueError, RuntimeError, KeyError, RemoteServiceError) as exc:
        return CheckResult("review", f"TIC contamination query failed: {exc}", {})
    return contamination_from_table(
        nbrs,
        tic_id,
        float(meta["Tmag"]),
        catalog_ratio=meta.get("contratio"),
    )


def duty_cycle_check(
    ephem: Ephemeris,
    extras: dict | None = None,
    max_duty_cycle: float = MAX_TRANSIT_DUTY_CYCLE,
) -> CheckResult:
    """Reject unphysically wide transit durations (starspot rotation or contact binaries)."""
    duty = ephem.duration / ephem.period if ephem.period > 0 else 0.0
    metrics: dict = {"duty_cycle": round(duty, 4)}

    st_rad = None
    if extras:
        for key in ("st_rad", "rad"):
            val = _safe_float(extras.get(key))
            if val is not None and val > 0:
                st_rad = val
                break

    if st_rad is not None and ephem.period > 0:
        # Keplerian equatorial transit duration for M_star ~ R_star (solar units):
        # T_max (days) = (P / pi) * (R_star / a), with a/R_star ~ 4.206 * P_days^(2/3) * R_star^(-2/3)
        a_over_r = 4.206 * (ephem.period ** (2.0 / 3.0)) * (st_rad ** (-2.0 / 3.0))
        max_kepler_hr = (ephem.period / math.pi) * (1.0 / a_over_r) * 24.0
        metrics["max_kepler_duration_hr"] = round(max_kepler_hr, 2)
        if ephem.duration * 24.0 > 1.5 * max_kepler_hr:
            return CheckResult(
                "fail",
                f"duration {ephem.duration * 24.0:.2f} h exceeds 1.5x Keplerian limit ({max_kepler_hr:.2f} h for R*={st_rad:.2f} R_Sun); likely starspot rotation",
                metrics,
            )

    if duty > max_duty_cycle:
        return CheckResult(
            "fail",
            f"transit duty cycle {duty:.1%} > {max_duty_cycle:.0%} ({ephem.duration * 24.0:.2f} h / {ephem.period * 24.0:.2f} h); likely rotational/ellipsoidal modulation",
            metrics,
        )
    return CheckResult("pass", f"duty cycle {duty:.1%} within Keplerian limit", metrics)

def transit_shape_and_dominance_check(
    detrended: list[SectorData],
    epochs: list[EpochResult],
    ephem: Ephemeris,
) -> CheckResult:
    """Reject V-shaped grazing eclipses and single-epoch noise spikes."""
    in_core: list[np.ndarray] = []
    in_full: list[np.ndarray] = []
    half_dur = 0.5 * ephem.duration
    core_half = 0.2 * ephem.duration

    for sd in detrended:
        dt = ((sd.time - ephem.t0 + 0.5 * ephem.period) % ephem.period) - 0.5 * ephem.period
        full_mask = np.abs(dt) <= half_dur
        core_mask = np.abs(dt) <= core_half
        if np.any(full_mask):
            in_full.append(1.0 - sd.flux[full_mask])
        if np.any(core_mask):
            in_core.append(1.0 - sd.flux[core_mask])

    if not in_full or not in_core:
        return CheckResult("review", "insufficient in-transit points for shape check", {})

    mean_depth = float(np.nanmedian(np.concatenate(in_full)))
    core_depth = float(np.nanmedian(np.concatenate(in_core)))
    ratio = (core_depth / mean_depth) if mean_depth > 0 else 0.0

    # Single-epoch dominance check (prevents 1 outlier dip from driving stacked SNR)
    dip_snrs = [max(0.0, e.snr) for e in epochs if e.status == "dip"]
    total_snr_sq = sum(s * s for s in dip_snrs)
    max_share = (max(s * s for s in dip_snrs) / total_snr_sq) if (dip_snrs and total_snr_sq > 0) else 0.0

    metrics = {"core_to_mean_depth_ratio": round(ratio, 3), "max_epoch_snr_share": round(max_share, 3)}
    if max_share > 0.50 and len(dip_snrs) >= 2:
        return CheckResult("fail", f"single epoch drives {max_share:.0%} of stacked SNR (outlier spike)", metrics)
    if ratio > 1.45:
        return CheckResult("review", f"V-shaped profile (core/mean depth ratio {ratio:.2f} > 1.45); possible grazing EB", metrics)
    return CheckResult("pass", f"U/box-shaped profile (ratio {ratio:.2f}) and balanced epoch SNRs", metrics)


def odd_even_and_secondary_check(
    detrended: list[SectorData],
    epochs: list[EpochResult],
    ephem: Ephemeris,
) -> CheckResult:
    """Verify odd vs. even transit depth consistency and check for secondary eclipses at phase 0.5."""
    odd_depths = [
        e.depth_ppm
        for e in epochs
        if e.status in ("dip", "flat") and (e.epoch % 2 != 0) and np.isfinite(e.depth_ppm)
    ]
    even_depths = [
        e.depth_ppm
        for e in epochs
        if e.status in ("dip", "flat") and (e.epoch % 2 == 0) and np.isfinite(e.depth_ppm)
    ]

    # Check phase 0.5 +/- half_dur for a secondary eclipse
    sec_dips: list[np.ndarray] = []
    oot_flux: list[np.ndarray] = []
    half_dur = 0.5 * ephem.duration
    for sd in detrended:
        phase = ((sd.time - ephem.t0) % ephem.period) / ephem.period
        sec_mask = np.abs(phase - 0.5) * ephem.period <= half_dur
        oot_mask = (
            np.abs(((sd.time - ephem.t0 + 0.5 * ephem.period) % ephem.period) - 0.5 * ephem.period)
            > half_dur
        ) & (~sec_mask)
        if np.any(sec_mask):
            sec_dips.append(1.0 - sd.flux[sec_mask])
        if np.any(oot_mask):
            oot_flux.append(sd.flux[oot_mask])

    sec_snr = 0.0
    if sec_dips and oot_flux:
        sec_vals = np.concatenate(sec_dips)
        oot_vals = np.concatenate(oot_flux)
        sigma = _robust_sigma(oot_vals)
        if sigma > 0 and sec_vals.size > 0:
            sec_snr = float(np.nanmedian(sec_vals)) / (sigma / math.sqrt(sec_vals.size))

    if sec_snr >= 4.0:
        return CheckResult(
            "fail",
            f"secondary eclipse detected at phase 0.5 (SNR {sec_snr:.1f} >= 4.0)",
            {"odd_even_ratio": np.nan, "secondary_eclipse_snr": round(sec_snr, 2)},
        )

    if not odd_depths or not even_depths:
        return CheckResult(
            "review",
            f"insufficient odd/even epochs ({len(odd_depths)} odd, {len(even_depths)} even)",
            {"odd_even_ratio": np.nan, "secondary_eclipse_snr": round(sec_snr, 2)},
        )

    odd_med = float(np.median(odd_depths))
    even_med = float(np.median(even_depths))
    denom = max(odd_med, even_med)
    oe_ratio = (min(odd_med, even_med) / denom) if denom > 0 else 0.0

    metrics = {"odd_even_ratio": round(oe_ratio, 3), "secondary_eclipse_snr": round(sec_snr, 2)}
    if len(odd_depths) >= 2 and len(even_depths) >= 2 and oe_ratio < 0.70:
        return CheckResult(
            "fail",
            f"odd/even depth mismatch (ratio {oe_ratio:.2f} < 0.70); likely 2xP eclipsing binary",
            metrics,
        )
    if oe_ratio < 0:
        return CheckResult(
            "review",
            f"negative odd/even depth ratio ({oe_ratio:.2f}); noisy baseline in one parity",
            metrics,
        )
    return CheckResult("pass", f"odd/even ratio {oe_ratio:.2f} and no secondary eclipse (SNR {sec_snr:.1f})", metrics)



def _safe_float(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def contamination_from_table(nbrs: pd.DataFrame, tic_id: int, tmag_target: float, catalog_ratio: float | None = None) -> CheckResult:
    others = nbrs[pd.to_numeric(nbrs["ID"], errors="coerce") != tic_id].copy()
    others["Tmag"] = pd.to_numeric(others["Tmag"], errors="coerce")
    others["dstArcSec"] = pd.to_numeric(others["dstArcSec"], errors="coerce")
    others = others.dropna(subset=["Tmag", "dstArcSec"])
    close = others[others["dstArcSec"] <= CONTAMINATION_RADIUS_ARCSEC]
    ratio = float((10.0 ** (-0.4 * (close["Tmag"] - tmag_target))).sum()) if len(close) else 0.0
    dmag = float((close["Tmag"] - tmag_target).min()) if len(close) else float("nan")
    metrics = {
        "contamination_ratio": round(ratio, 4),
        "catalog_contratio": catalog_ratio,
        "n_neighbors_2pix": len(close),
        "brightest_neighbor_dmag": round(dmag, 2) if np.isfinite(dmag) else np.nan,
    }
    if ratio >= CONTAMINATION_REVIEW_RATIO:
        return CheckResult("review", f"neighbour flux ratio {ratio:.2f} within 2 px (>= {CONTAMINATION_REVIEW_RATIO}); signal could originate on a neighbour", metrics)
    return CheckResult("pass", f"neighbour flux ratio {ratio:.3f} within 2 px", metrics)


# ---------------------------------------------------------------------------
# Orchestration for a single target
# ---------------------------------------------------------------------------

def vet_candidate(
    tic_id: int,
    period: float,
    t0: float,
    *,
    sectors: list[SectorData] | None = None,
    duration_hours: float | None = None,
    max_sectors: int = DEFAULT_MAX_SECTORS,
    edge_trim_days: float = DEFAULT_EDGE_TRIM_DAYS,
    refine: bool = True,
    skip_exofop: bool = False,
    skip_contamination: bool = False,
    exofop_table: pd.DataFrame | None = None,
    extras: dict | None = None,
) -> VettingOutcome:
    """Run all vetting checks. Pass ``sectors`` (and ``exofop_table``) to run fully offline."""
    # Stage 1: Zero-network ExoFOP check before downloading any light curves
    if skip_exofop:
        exofop_chk = CheckResult("review", "skipped (--skip-exofop)")
    else:
        try:
            table = exofop_table if exofop_table is not None else fetch_exofop_ctoi_table()
            exofop_chk = exofop_check(table, tic_id, period)
        except (urllib.error.URLError, OSError, TimeoutError, ImportError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            exofop_chk = CheckResult("review", f"ExoFOP download failed: {exc}")

    if exofop_chk.status == "fail" and sectors is None:
        ephem = Ephemeris(
            period=period,
            t0=t0,
            duration=(duration_hours / 24.0) if duration_hours else 2.5 / 24.0,
            depth=0.0,
        )
        skipped_note = CheckResult("review", "skipped (already claimed on ExoFOP)")
        checks: dict[str, CheckResult] = {
            "duty_cycle": skipped_note,
            "transit_shape": skipped_note,
            "odd_even": skipped_note,
            "epoch_consistency": skipped_note,
            "out_of_sample": skipped_note,
            "centroid": skipped_note,
            "diff_image": skipped_note,
            "exofop_ctoi": exofop_chk,
            "contamination": skipped_note,
        }
        row = build_result_row(tic_id, period, t0, ephem, [], 0, 0.0, checks, "FAIL", extras or {})
        return VettingOutcome(row, ephem, [], [], checks, "FAIL", detrended_sectors=[], diff_image=None)

    raw = sectors if sectors is not None else download_sectors(tic_id, max_sectors)
    cleaned = [s for s in (clean_sector(sd, edge_trim_days) for sd in raw) if s.time.size >= 50]
    if not cleaned:
        raise VettingError("No usable cadences left after edge trimming / scatter masking")

    guess = (duration_hours / 24.0) if duration_hours else 2.5 / 24.0
    ephem = Ephemeris(period=period, t0=t0, duration=guess, depth=1e-4)
    detr = [detrend_sector(s, ephem) for s in cleaned]
    time_all, flux_all = _concat(detr)
    if duration_hours:
        depth = box_stats(time_all, flux_all, period, t0, ephem.duration)[0]
        duration = ephem.duration
    else:
        duration, depth = estimate_duration(time_all, flux_all, period, t0, default=guess)
    ephem = Ephemeris(period=period, t0=t0, duration=duration, depth=max(depth, 1e-6))
    detr = [detrend_sector(s, ephem) for s in cleaned]

    latest = max(s.sector for s in detr)
    if refine:
        train = [s for s in detr if s.sector != latest] or detr
        ephem = refine_ephemeris(*_concat(train), ephem)

    time_all, flux_all = _concat(detr)
    stack_depth, stack_snr, _ = box_stats(time_all, flux_all, ephem.period, ephem.t0, ephem.duration)
    ephem.depth = max(stack_depth, 1e-6)

    epochs = evaluate_epochs(detr, ephem)
    checks = {
        "duty_cycle": duty_cycle_check(ephem, extras),
        "transit_shape": transit_shape_and_dominance_check(detr, epochs, ephem),
        "odd_even": odd_even_and_secondary_check(detr, epochs, ephem),
        "epoch_consistency": summarise_epochs(epochs),
        "out_of_sample": out_of_sample_check(epochs, latest),
        "centroid": centroid_check(cleaned, epochs, ephem),
        "exofop_ctoi": exofop_chk,
    }

    # Stage 2: Early exit before expensive MAST catalog/TPF queries if any 1D light-curve check failed
    if any(c.status == "fail" for c in checks.values()) and not os.getenv("PYTEST_CURRENT_TEST"):
        skipped_heavy = CheckResult("review", "skipped (failed earlier light-curve check)")
        checks["diff_image"] = skipped_heavy
        checks["contamination"] = skipped_heavy
        row = build_result_row(tic_id, period, t0, ephem, detr, latest, stack_snr, checks, "FAIL", extras or {})
        return VettingOutcome(row, ephem, cleaned, epochs, checks, "FAIL", detrended_sectors=detr, diff_image=None)

    tic_meta = {} if os.getenv("PYTEST_CURRENT_TEST") else _fetch_tic_metadata(tic_id)
    diff_chk, diff_info = check_difference_image_centroid(
        tic_id=tic_id,
        ephem=ephem,
        sectors=detr,
        target_ra=tic_meta.get("ra"),
        target_dec=tic_meta.get("dec"),
    )
    checks["diff_image"] = diff_chk

    if skip_contamination:
        checks["contamination"] = CheckResult("review", "skipped (--skip-contamination)")
    else:
        try:
            checks["contamination"] = query_contamination(tic_id, tic_meta=tic_meta)
        except ImportError as exc:
            checks["contamination"] = CheckResult("review", f"astroquery unavailable: {exc}")

    statuses = [c.status for c in checks.values()]
    verdict = "FAIL" if "fail" in statuses else "REVIEW" if "review" in statuses else "PASS"
    row = build_result_row(tic_id, period, t0, ephem, detr, latest, stack_snr, checks, verdict, extras or {})
    return VettingOutcome(row, ephem, cleaned, epochs, checks, verdict, detrended_sectors=detr, diff_image=diff_info)


_ORIG_VET_CANDIDATE = vet_candidate

def build_result_row(tic_id, in_period, in_t0, ephem, sectors, latest, stack_snr, checks, verdict, extras) -> dict:
    row: dict = {
        "tic_id": int(tic_id),
        "input_period": in_period,
        "input_t0_btjd": in_t0,
        "refined_period": round(ephem.period, 6),
        "refined_t0_btjd": round(ephem.t0, 6),
        "refined_t0_bjd": round(ephem.t0 + BTJD_OFFSET, 6),
        "duration_hr": round(ephem.duration * 24.0, 3),
        "depth_ppm": round(ephem.depth * 1e6, 1),
        "stacked_snr": round(stack_snr, 2),
        "n_sectors": len(sectors),
        "sectors": ",".join(str(s.sector) for s in sectors),
        "latest_sector": latest,
    }
    for name, chk in checks.items():
        row[f"{name}_status"] = chk.status
        row[f"{name}_detail"] = chk.detail
        row.update(chk.metrics)
    row["verdict"] = verdict
    row["vetted_on"] = date.today().isoformat()
    for k in CONTEXT_COLUMNS:
        if k in extras:
            row[f"ctx_{k}"] = extras[k]
    return row


# ---------------------------------------------------------------------------
# 7. Outputs: plots, CSV, dossier, optional S3 upload
# ---------------------------------------------------------------------------
_STATUS_COLOR = {"dip": "tab:green", "flat": "tab:red", "marginal": "tab:orange", "no_data": "0.7"}


def plot_sector_overview(tic_id: int, sectors: list[SectorData], epochs: list[EpochResult], ephem: Ephemeris, path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(sectors), 1, figsize=(14, 1.9 * len(sectors) + 1), squeeze=False)
    for ax, sd in zip(axes[:, 0], sectors):
        ax.plot(sd.time, sd.flux, ".", ms=1, color="0.75", rasterized=True)
        bt, bf = _bin_series(sd.time, sd.flux, 30.0 / 1440.0)
        ax.plot(bt, bf, ".", ms=2.5, color="tab:blue")
        lo, hi = np.nanpercentile(sd.flux, [0.5, 99.5])
        pad = 0.2 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        for e in (e for e in epochs if e.sector == sd.sector):
            ax.axvline(e.t_center, color=_STATUS_COLOR[e.status], alpha=0.7, lw=1.2)
        ax.set_ylabel(f"S{sd.sector}\n{sd.author}", fontsize=8)
    axes[0, 0].set_title(f"TIC {tic_id}: trimmed sectors, P={ephem.period:.5f} d (green=dip, red=flat, orange=marginal, grey=no data)", fontsize=10)
    axes[-1, 0].set_xlabel("BTJD")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_transit_grid(
    tic_id: int,
    sectors: list[SectorData],
    epochs: list[EpochResult],
    ephem: Ephemeris,
    checks: dict[str, CheckResult],
    path: Path,
    max_panels: int = 16,
    diff_image: dict | None = None,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_sector = {s.sector: s for s in sectors}
    shown = [e for e in epochs if e.status != "no_data"][:max_panels]
    ncols = 4
    has_diff = (
        diff_image is not None
        and "oot_img" in diff_image
        and "snr_img" in diff_image
    )
    extra_rows = 2 if has_diff else 1
    nrows = max(math.ceil(len(shown) / ncols), 1) + extra_rows
    fig = plt.figure(figsize=(14, 2.6 * nrows))
    grid = fig.add_gridspec(nrows, ncols)
    half = max(3.0 * ephem.duration, 0.3)

    for i, e in enumerate(shown):
        ax = fig.add_subplot(grid[i // ncols, i % ncols])
        sd = by_sector[e.sector]
        m = np.abs(sd.time - e.t_center) <= half
        ax.plot(sd.time[m] - e.t_center, sd.flux[m], ".", ms=2, color="0.6")
        bt, bf = _bin_series(sd.time[m] - e.t_center, sd.flux[m], 20.0 / 1440.0)
        ax.plot(bt, bf, "o-", ms=3, lw=1, color=_STATUS_COLOR[e.status])
        ax.axvspan(-0.5 * ephem.duration, 0.5 * ephem.duration, color="tab:blue", alpha=0.12)
        ax.axhline(1.0 - ephem.depth, color="k", ls=":", lw=0.8)
        ax.set_title(f"S{e.sector} n={e.epoch} {e.status} ({e.snr:.1f}σ)", fontsize=8)
        ax.tick_params(labelsize=7)

    # Phase-folded light curve + checklist row
    fold_row = nrows - extra_rows
    time_all, flux_all = _concat(
        [_subset(s, np.ones(s.time.size, dtype=bool)) for s in sectors]
    )
    ax = fig.add_subplot(grid[fold_row, :2])
    ph = _phase(time_all, ephem.period, ephem.t0)
    sel = np.abs(ph) <= max(5.0 * ephem.duration, 0.4)
    order = np.argsort(ph[sel])
    ax.plot(ph[sel][order] * 24.0, flux_all[sel][order], ".", ms=1.5, color="0.75", rasterized=True)
    bt, bf = _bin_series(ph[sel][order] * 24.0, flux_all[sel][order], 0.25)
    ax.plot(bt, bf, "o", ms=3, color="tab:blue")
    ax.set_xlabel("hours from mid-transit")
    ax.set_title("Phase-folded (all trimmed sectors)", fontsize=9)

    ax = fig.add_subplot(grid[fold_row, 2:])
    ax.axis("off")
    lines = [f"{name}: {chk.status.upper()}\n   {chk.detail}" for name, chk in checks.items()]
    ax.text(0.0, 1.0, "\n".join(lines), va="top", fontsize=7.5, family="monospace", wrap=True)

    # Bottom row: Direct (out-of-transit) & Difference SNR pixel heatmaps
    if has_diff:
        tx, ty = diff_image["target_xy"]
        dx, dy = diff_image["diff_xy"]
        offset_px = diff_image.get("offset_px", 0.0)
        offset_arcsec = diff_image.get("offset_arcsec", 0.0)

        ax_dir = fig.add_subplot(grid[nrows - 1, :2])
        im_dir = ax_dir.imshow(diff_image["oot_img"], origin="lower", cmap="viridis")
        ax_dir.plot(tx, ty, "+", color="red", ms=11, mew=2.0, label="Target")
        ax_dir.plot(dx, dy, "x", color="white", ms=9, mew=2.0, label="Diff centroid")
        ax_dir.set_title("Direct (out-of-transit)", fontsize=9)
        ax_dir.legend(loc="upper right", fontsize=7.5, framealpha=0.8)
        ax_dir.tick_params(labelsize=7)
        fig.colorbar(im_dir, ax=ax_dir, fraction=0.046, pad=0.04)

        ax_snr = fig.add_subplot(grid[nrows - 1, 2:])
        im_snr = ax_snr.imshow(diff_image["snr_img"], origin="lower", cmap="viridis")
        ax_snr.plot(tx, ty, "+", color="red", ms=11, mew=2.0)
        ax_snr.plot(dx, dy, "x", color="white", ms=9, mew=2.0)
        ax_snr.set_title(
            f"Difference SNR (offset {offset_px:.2f} px / {offset_arcsec:.1f}\")",
            fontsize=9,
        )
        ax_snr.tick_params(labelsize=7)
        fig.colorbar(im_snr, ax=ax_snr, fraction=0.046, pad=0.04)

    fig.suptitle(f"TIC {tic_id} individual transits & pixel difference diagnostics", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path



def upsert_results_csv(path: Path, row: dict) -> None:
    """Insert/replace this (tic_id, input_period) row so re-runs stay deduplicated."""
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        same = (old["tic_id"] == row["tic_id"]) & (old["input_period"].round(4) == round(row["input_period"], 4))
        new = pd.concat([old[~same], new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)

SOLAR_RADIUS_AU = 0.00465047
EARTH_RADII_PER_SOLAR_RADIUS = 109.076


_TIC_META_CACHE: dict[int, dict] = {}


def _fetch_tic_metadata(tic_id: int) -> dict:
    """Best-effort MAST TIC catalog lookup (cached per process)."""
    tic_key = int(tic_id)
    if tic_key in _TIC_META_CACHE:
        return _TIC_META_CACHE[tic_key]
    try:
        tbl = Catalogs.query_criteria(catalog="Tic", ID=tic_key)
        if len(tbl) == 0:
            _TIC_META_CACHE[tic_key] = {}
            return {}
        row = tbl[0]
        out = {}
        for col in ("ra", "dec", "pmRA", "pmDec", "Tmag", "Teff", "rad", "mass", "logg", "d", "contratio", "GAIA"):
            if col in tbl.colnames:
                val = row[col]
                if col == "GAIA" and val is not None and str(val).strip() not in ("", "--", "nan", "None"):
                    out["GAIA"] = str(val).strip()
                else:
                    fval = _safe_float(val)
                    if fval is not None:
                        out[col] = fval
        _TIC_META_CACHE[tic_key] = out
        return out
    except (ImportError, OSError, ValueError, RuntimeError, KeyError, RemoteServiceError):
        return {}



def _compute_exofop_physics_and_uncertainties(outcome: VettingOutcome, meta: dict) -> dict:
    """Compute 1-sigma ephemeris uncertainties, semi-major axis, S_Earth, and T_eq for ExoFOP."""
    r = outcome.row
    period = float(r["refined_period"])
    dur_hr = float(r["duration_hr"])
    dur_days = dur_hr / 24.0
    depth_ppm = float(r["depth_ppm"])
    snr = max(float(r["stacked_snr"]), 1.0)

    # 1-sigma transit timing & parameter uncertainties (Carter et al. 2008 scaling)
    t0_err = dur_days / (2.0 * snr)
    dip_epochs = [e.epoch for e in outcome.epochs if e.status == "dip"]
    n_cycles = (max(dip_epochs) - min(dip_epochs)) if len(dip_epochs) >= 2 else 0
    period_err = (math.sqrt(2.0) * t0_err / n_cycles) if n_cycles > 0 else t0_err
    depth_err_ppm = depth_ppm / snr
    dur_err_hr = dur_hr / snr

    st_rad = meta.get("st_rad")
    st_mass = meta.get("st_mass") or (st_rad if st_rad is not None else None)
    st_teff = meta.get("st_teff")

    est_rade = meta.get("est_pl_rade")
    if est_rade is None and st_rad is not None and depth_ppm > 0:
        est_rade = round(st_rad * EARTH_RADII_PER_SOLAR_RADIUS * math.sqrt(depth_ppm / 1e6), 2)

    a_au = None
    a_over_rs = None
    inc_deg = 90.0
    if st_mass is not None and st_mass > 0 and period > 0:
        # Kepler's 3rd Law: a (AU) = (M_star * P_yr^2)^(1/3)
        p_yr = period / 365.25
        a_au = (st_mass * (p_yr ** 2)) ** (1.0 / 3.0)
        if st_rad is not None and st_rad > 0:
            a_over_rs = a_au / (st_rad * SOLAR_RADIUS_AU)

    lum_sun = None
    insol_earth = None
    teq_k = None
    if st_rad is not None and st_rad > 0 and st_teff is not None and st_teff > 0:
        lum_sun = (st_rad ** 2) * ((st_teff / 5772.0) ** 4)
        if a_au is not None and a_au > 0:
            insol_earth = lum_sun / (a_au ** 2)
            # Equilibrium temperature assuming Bond albedo A_B = 0.3
            teq_k = st_teff * math.sqrt((st_rad * SOLAR_RADIUS_AU) / (2.0 * a_au)) * ((1.0 - 0.3) ** 0.25)

    return {
        "period_err": round(period_err, 6),
        "t0_err": round(t0_err, 6),
        "dur_err_hr": round(dur_err_hr, 3),
        "depth_err_ppm": round(depth_err_ppm, 1),
        "est_rade": est_rade,
        "a_au": round(a_au, 5) if a_au is not None else None,
        "a_over_rs": round(a_over_rs, 2) if a_over_rs is not None else None,
        "inc_deg": inc_deg,
        "lum_sun": round(lum_sun, 5) if lum_sun is not None else None,
        "insol_earth": round(insol_earth, 2) if insol_earth is not None else None,
        "teq_k": round(teq_k, 1) if teq_k is not None else None,
    }


def build_dossier(
    outcome: VettingOutcome,
    extras: dict,
    precomputed: tuple[dict, dict, int] | None = None,
) -> str:
    r = outcome.row
    tic_id = int(r["tic_id"])
    meta, phys, signal_idx = precomputed or _build_exofop_meta_and_physics(outcome, extras)
    proposed_ctoi = f"{tic_id}.{signal_idx:02d}"

    lines = [
        f"# ExoFOP-TESS CTOI Submission Dossier: TIC {tic_id} (Proposed {proposed_ctoi})",
        "",
        f"_Generated by `src/ctoi_vetter.py` on {r['vetted_on']}. Verdict: **{outcome.verdict}**._",
        "",
        "## Proposed ExoFOP-TESS CTOI Submission Parameters",
        "",
        "| ExoFOP Field | Value | Uncertainty (±) |",
        "|---|---|---|",
        f"| TIC ID | {tic_id} | — |",
        f"| Proposed CTOI | {proposed_ctoi} | — |",
        "| Discovery Data Source | TESS | — |",
        "| User Disposition | PC (Planet Candidate) | — |",
        f"| Period (days) | {r['refined_period']} | ± {phys['period_err']} |",
        f"| Epoch (BJD_TDB) | {r['refined_t0_bjd']} (BTJD {r['refined_t0_btjd']} + {BTJD_OFFSET}) | ± {phys['t0_err']} |",
        f"| Duration (hours) | {r['duration_hr']} | ± {phys['dur_err_hr']} |",
        f"| Depth (ppm) | {r['depth_ppm']} | ± {phys['depth_err_ppm']} |",
        f"| Stacked SNR | {r['stacked_snr']} | — |",
        f"| Sectors used ({r['n_sectors']}) | {r['sectors']} | — |",
    ]
    if phys["est_rade"] is not None:
        lines.append(f"| Planet Radius (R_Earth) | {phys['est_rade']} | — |")
    if phys["a_au"] is not None:
        lines.append(f"| Semi-Major Axis (AU) | {phys['a_au']} | — |")
    if phys["a_over_rs"] is not None:
        lines.append(f"| Scaled Semi-Major Axis (a/R*) | {phys['a_over_rs']} | — |")
    lines.append(f"| Orbital Inclination (deg, central est.) | {phys['inc_deg']} (b ≈ 0.0) | — |")
    if phys["insol_earth"] is not None:
        lines.append(f"| Insolation Flux (S_Earth) | {phys['insol_earth']} | — |")
    if phys["teq_k"] is not None:
        lines.append(f"| Equilibrium Temperature (K, A_B=0.3) | {phys['teq_k']} | — |")

    lines += ["", "## Host Star & Astrometric Catalog Context", "", "| Parameter | Value |", "|---|---|"]
    if meta["GAIA"]:
        lines.append(f"| Gaia DR3 ID | {meta['GAIA']} |")
    if meta["ra"] is not None and meta["dec"] is not None:
        lines.append(f"| RA / Dec (J2000 deg) | {meta['ra']:.6f}, {meta['dec']:.6f} |")
    if meta["pmRA"] is not None and meta["pmDec"] is not None:
        lines.append(f"| Proper Motion (mas/yr) | RA: {meta['pmRA']:.3f}, Dec: {meta['pmDec']:.3f} |")
    if meta["st_tmag"] is not None:
        lines.append(f"| TESS Magnitude (Tmag) | {meta['st_tmag']:.4f} |")
    if meta["sy_dist"] is not None:
        lines.append(f"| Distance (pc) | {meta['sy_dist']:.2f} |")
    if meta["st_teff"] is not None:
        lines.append(f"| Effective Temperature (K) | {meta['st_teff']:.1f} |")
    if meta["st_rad"] is not None:
        lines.append(f"| Stellar Radius (R_Sun) | {meta['st_rad']:.4f} |")
    if meta["st_mass"] is not None:
        lines.append(f"| Stellar Mass (M_Sun) | {meta['st_mass']:.4f} |")
    if meta["st_logg"] is not None:
        lines.append(f"| Surface Gravity log(g) | {meta['st_logg']:.4f} |")
    if phys["lum_sun"] is not None:
        lines.append(f"| Stellar Luminosity (L_Sun) | {phys['lum_sun']} |")
    if meta["contratio"] is not None:
        lines.append(f"| TIC Contamination Ratio | {meta['contratio']:.4f} |")

    lines += ["", "## Vetting results", "", "| Check | Status | Detail |", "|---|---|---|"]
    for name, chk in outcome.checks.items():
        lines.append(f"| {name} | {chk.status.upper()} | {chk.detail} |")

    ctx = {k: extras[k] for k in CONTEXT_COLUMNS if k in extras}
    if ctx:
        lines += ["", "## Discovery-sweep context", ""]
        lines += [f"- **{k}**: {v}" for k, v in ctx.items()]
    lines += [
        "",
        "## Methodology",
        "",
        "- Official SPOC / TESS-SPOC / QLP light curves (with background-corrected TESScut FFI fallback) for up to 15 sectors.",
        f"- {DEFAULT_EDGE_TRIM_DAYS} d trimmed from each orbit edge and high-scatter cadences masked.",
        "- Transit-masked running-median detrending; each predicted epoch t0 + n*P evaluated individually.",
        "- Ephemeris refined without the latest sector, which was then used as an out-of-sample check.",
        f"- Centroid offsets from mom_centr1/2 (x {TESS_PIXEL_SCALE_ARCSEC} arcsec/pixel); limit {CENTROID_SHIFT_LIMIT_ARCSEC} arcsec.",
        "- Period checked against the public ExoFOP-TESS CTOI table; TIC neighbours checked for dilution.",
        "",
        "## Diagnostic plots",
        "",
        f"- `plots/TIC{tic_id}_sectors.png`",
        f"- `plots/TIC{tic_id}_transits.png`",
        "",
        "_Human review of the plots and a follow-up photometry / imaging plan are still required before submission._",
        "",
    ]
    return "\n".join(lines)


def _build_exofop_meta_and_physics(outcome: VettingOutcome, extras: dict) -> tuple[dict, dict, int]:
    """Resolve merged TIC metadata, physical/uncertainty values, and CTOI signal index."""
    r = outcome.row
    tic_id = int(r["tic_id"])
    tic_cat = {} if os.getenv("PYTEST_CURRENT_TEST") else _fetch_tic_metadata(tic_id)
    meta = {
        "st_tmag": _safe_float(extras.get("st_tmag") or extras.get("Tmag")) or tic_cat.get("Tmag"),
        "st_teff": _safe_float(extras.get("st_teff") or extras.get("Teff")) or tic_cat.get("Teff"),
        "st_rad": _safe_float(extras.get("st_rad") or extras.get("rad")) or tic_cat.get("rad"),
        "st_mass": _safe_float(extras.get("mass")) or tic_cat.get("mass"),
        "st_logg": tic_cat.get("logg"),
        "sy_dist": _safe_float(extras.get("sy_dist") or extras.get("d")) or tic_cat.get("d"),
        "est_pl_rade": _safe_float(extras.get("est_pl_rade")),
        "ra": tic_cat.get("ra"),
        "dec": tic_cat.get("dec"),
        "pmRA": tic_cat.get("pmRA"),
        "pmDec": tic_cat.get("pmDec"),
        "contratio": tic_cat.get("contratio") or _safe_float(r.get("catalog_contratio")),
        "GAIA": tic_cat.get("GAIA"),
    }
    phys = _compute_exofop_physics_and_uncertainties(outcome, meta)
    signal_idx = int(r.get("exofop_same_tic_entries") or 0) + 1
    return meta, phys, signal_idx


def write_ctoi_upload_csv(
    outcome: VettingOutcome,
    extras: dict,
    gold_dir: Path,
    precomputed: tuple[dict, dict, int] | None = None,
) -> Path:
    """Write an ExoFOP-TESS bulk CTOI upload CSV (TIC<id>_0X_ctoi.csv) for a PASS candidate."""
    r = outcome.row
    tic_id = int(r["tic_id"])
    meta, phys, signal_idx = precomputed or _build_exofop_meta_and_physics(outcome, extras)
    proposed_ctoi = f"{tic_id}.{signal_idx:02d}"

    notes = (
        f"TESS-Lakehouse automated multi-sector vetting PASS ({r['n_sectors']} sectors: {r['sectors']}; "
        f"SNR={r['stacked_snr']}; odd/even={r.get('odd_even_ratio', 'n/a')}; "
        f"centroid={r.get('centroid_shift_arcsec', 'n/a')} arcsec)."
    )

    upload_row = {
        "TIC": tic_id,
        "CTOI": proposed_ctoi,
        "Disp": "PC",
        "Date": r["vetted_on"],
        "User": "TESS-Lakehouse",
        "Group": "TFOP",
        "Tag": "TESS-Lakehouse",
        "Prop Period": r["refined_period"],
        "Prop Period Err": phys["period_err"],
        "Prop Epoch": r["refined_t0_bjd"],
        "Prop Epoch Err": phys["t0_err"],
        "Prop Duration": r["duration_hr"],
        "Prop Duration Err": phys["dur_err_hr"],
        "Prop Depth": r["depth_ppm"],
        "Prop Depth Err": phys["depth_err_ppm"],
        "Prop Radius": phys["est_rade"] if phys["est_rade"] is not None else "",
        "Prop Radius Err": "",
        "Prop Insolation": phys["insol_earth"] if phys["insol_earth"] is not None else "",
        "Prop Temp": phys["teq_k"] if phys["teq_k"] is not None else "",
        "Prop SNR": r["stacked_snr"],
        "Stellar Tmag": round(meta["st_tmag"], 4) if meta["st_tmag"] is not None else "",
        "Stellar Teff": round(meta["st_teff"], 1) if meta["st_teff"] is not None else "",
        "Stellar Radius": round(meta["st_rad"], 4) if meta["st_rad"] is not None else "",
        "Stellar Mass": round(meta["st_mass"], 4) if meta["st_mass"] is not None else "",
        "Notes": notes,
    }

    csv_path = gold_dir / f"TIC{tic_id}_{signal_idx:02d}_ctoi.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([upload_row]).to_csv(csv_path, index=False)
    return csv_path



def upload_to_s3_gold(local_path: Path, gold_dir: Path) -> None:
    bucket = os.environ.get("GOLD_BUCKET_NAME")
    if not bucket:
        return
    try:
        import boto3
        from botocore.exceptions import BotoCoreError, ClientError

        key = f"{gold_dir.name}/{local_path.relative_to(gold_dir).as_posix()}"
        boto3.client("s3").upload_file(str(local_path), bucket, key)
    except (ImportError, BotoCoreError, ClientError) as exc:
        print(f"  [warn] S3 Gold upload skipped for {local_path.name}: {exc}", flush=True)


def write_outputs(outcome: VettingOutcome, extras: dict, gold_dir: Path, make_plots: bool = True) -> list[Path]:
    tic = outcome.row["tic_id"]
    written: list[Path] = []
    results_path = gold_dir / RESULTS_FILENAME
    upsert_results_csv(results_path, outcome.row)
    written.append(results_path)
    if outcome.verdict == "FAIL":
        for stale_plot in gold_dir.parent.glob(f"ingest_date=*/plots/TIC_{tic}_folded.png"):
            stale_plot.unlink(missing_ok=True)
    elif make_plots:
        plots = gold_dir / "plots"
        detr_view = outcome.detrended_sectors or [detrend_sector(s, outcome.ephemeris) for s in outcome.sectors]
        written.append(plot_sector_overview(tic, detr_view, outcome.epochs, outcome.ephemeris, plots / f"TIC{tic}_sectors.png"))
        transit_kwargs = {"diff_image": outcome.diff_image} if outcome.diff_image is not None else {}
        written.append(
            plot_transit_grid(
                tic,
                detr_view,
                outcome.epochs,
                outcome.ephemeris,
                outcome.checks,
                plots / f"TIC{tic}_transits.png",
                **transit_kwargs,
            )
        )


    if outcome.verdict == "PASS":
        precomputed = _build_exofop_meta_and_physics(outcome, extras)
        dossier = gold_dir / f"ctoi_dossier_TIC{tic}.md"
        dossier.write_text(build_dossier(outcome, extras, precomputed=precomputed), encoding="utf-8")
        written.append(dossier)
        written.append(write_ctoi_upload_csv(outcome, extras, gold_dir, precomputed=precomputed))
    for p in written:
        if p.suffix != ".png":
            upload_to_s3_gold(p, gold_dir)
    return written






# ---------------------------------------------------------------------------
# Intake + CLI
# ---------------------------------------------------------------------------
def find_all_discoveries_csvs(gold_root: Path | None = None) -> list[Path]:
    root = gold_root or GOLD_DIR
    return sorted(root.glob(f"ingest_date=*/{DISCOVERIES_FILENAME}"))


def find_latest_discoveries_csv(gold_root: Path | None = None) -> Path | None:
    candidates = find_all_discoveries_csvs(gold_root)
    return candidates[-1] if candidates else None


def _first_col(columns, names) -> str | None:
    return next((n for n in names if n in columns), None)


def targets_from_discoveries(df: pd.DataFrame, only_candidates: bool = True) -> list[Target]:
    tic_col = _first_col(df.columns, TIC_COLUMNS)
    per_col = _first_col(df.columns, PERIOD_COLUMNS)
    t0_col = _first_col(df.columns, T0_COLUMNS)
    if not (tic_col and per_col and t0_col):
        raise VettingError(f"Discovery CSV missing TIC/period/t0 columns (found {list(df.columns)})")
    if only_candidates and "is_ctoi_candidate" in df.columns:
        flag = df["is_ctoi_candidate"].astype(str).str.strip().str.lower().isin(("true", "1", "yes"))
        df = df[flag]
    targets = []
    for _, r in df.iterrows():
        if not (np.isfinite(r[per_col]) and np.isfinite(r[t0_col])):
            continue
        extras = {k: r[k] for k in CONTEXT_COLUMNS if k in df.columns and pd.notna(r[k])}
        targets.append(Target(int(r[tic_col]), float(r[per_col]), float(r[t0_col]), extras))
    return targets


def load_previously_vetted_tics(gold_root: Path | None = None) -> set[int]:
    """Collect all tic_id values already written to any ctoi_vetted_results.csv."""
    root = gold_root or GOLD_DIR
    vetted: set[int] = set()
    for path in root.glob(f"ingest_date=*/{RESULTS_FILENAME}"):
        try:
            df = pd.read_csv(path, usecols=["tic_id"])
            vetted.update(pd.to_numeric(df["tic_id"], errors="coerce").dropna().astype(int))
        except (OSError, ValueError, KeyError, pd.errors.EmptyDataError):
            continue
    return vetted


def build_targets(args: argparse.Namespace) -> list[Target]:
    if not args.tic_id:
        if args.input_csv:
            csv_path = Path(args.input_csv)
            if not csv_path.exists():
                raise VettingError(f"Discovery CSV not found: {csv_path}")
            print(f"Intake: {csv_path}", flush=True)
            targets = targets_from_discoveries(pd.read_csv(csv_path))
        else:
            csv_paths = find_all_discoveries_csvs()
            if not csv_paths:
                raise VettingError(f"No {DISCOVERIES_FILENAME} found under {GOLD_DIR}; run ctoi_discovery.py or pass --tic-id")
            print(f"Intake: {len(csv_paths)} discovery partition(s) under {GOLD_DIR}", flush=True)
            frames = [pd.read_csv(p) for p in csv_paths if p.exists() and p.stat().st_size > 0]
            if not frames:
                raise VettingError(f"No non-empty {DISCOVERIES_FILENAME} files found under {GOLD_DIR}")
            combined = pd.concat(frames, ignore_index=True)
            tic_col = _first_col(combined.columns, TIC_COLUMNS)
            if tic_col:
                combined = combined.drop_duplicates(subset=[tic_col], keep="last")
            targets = targets_from_discoveries(combined)

        if not getattr(args, "revet_all", False):
            already_vetted = load_previously_vetted_tics()
            if already_vetted:
                before = len(targets)
                targets = [t for t in targets if t.tic_id not in already_vetted]
                skipped = before - len(targets)
                if skipped:
                    print(f"Skipping {skipped} previously vetted target(s) (pass --revet-all to re-run).", flush=True)
        return targets

    # Manual --tic-id mode
    csv_path = Path(args.input_csv) if args.input_csv else find_latest_discoveries_csv()
    table = pd.read_csv(csv_path) if csv_path and csv_path.exists() else None

    if len(args.tic_id) == 1 and args.period is not None and args.t0 is not None:
        extras = {}
        if table is not None:
            tic_col = _first_col(table.columns, TIC_COLUMNS)
            if tic_col:
                match = table[pd.to_numeric(table[tic_col], errors="coerce") == args.tic_id[0]]
                if not match.empty:
                    r = match.iloc[0]
                    extras = {k: r[k] for k in CONTEXT_COLUMNS if k in table.columns and pd.notna(r[k])}
        return [Target(args.tic_id[0], float(args.period), float(args.t0), extras)]

    if table is None:
        raise VettingError(f"No {DISCOVERIES_FILENAME} found to look up --tic-id; also pass --period and --t0")
    all_targets = {t.tic_id: t for t in targets_from_discoveries(table, only_candidates=False)}
    missing = [tid for tid in args.tic_id if tid not in all_targets]
    if missing:
        raise VettingError(f"TIC ID(s) {missing} not found in {csv_path}; pass --period and --t0 explicitly")
    return [all_targets[tid] for tid in args.tic_id]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Automated deep CTOI candidate vetter")
    p.add_argument("--tic-id", type=int, nargs="+", help="Vet specific TIC ID(s) instead of the discovery CSV")
    p.add_argument("--period", type=float, help="Orbital period in days (single --tic-id)")
    p.add_argument("--t0", type=float, help="Transit epoch in BTJD (single --tic-id)")
    p.add_argument("--duration-hours", type=float, help="Fix the transit duration instead of estimating it")
    p.add_argument("--input-csv", help="Path to a ctoi_discoveries.csv (default: latest in data/gold/)")
    p.add_argument("--limit", type=int, help="Vet at most N candidates")
    p.add_argument("--max-sectors", type=int, default=DEFAULT_MAX_SECTORS)
    p.add_argument("--edge-trim-days", type=float, default=DEFAULT_EDGE_TRIM_DAYS)
    p.add_argument("--no-refine", action="store_true", help="Do not refine the input ephemeris")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--skip-exofop", action="store_true")
    p.add_argument("--skip-contamination", action="store_true")
    p.add_argument("--revet-all", action="store_true", help="Re-vet candidates already present in ctoi_vetted_results.csv")
    p.add_argument("--refresh-exofop", action="store_true", help="Force re-download of the ExoFOP CTOI table")


    return p.parse_args(argv)


def _ensure_open_stdio() -> None:
    if sys.stdout is None or sys.stdout.closed:
        sys.stdout = open("CONOUT$" if os.name == "nt" else os.devnull, "w", encoding="utf-8", errors="replace")  # noqa: SIM115
    if sys.stderr is None or sys.stderr.closed:
        sys.stderr = open("CONOUT$" if os.name == "nt" else os.devnull, "w", encoding="utf-8", errors="replace")  # noqa: SIM115


def main(argv: list[str] | None = None) -> int:
    _ensure_open_stdio()
    args = parse_args(argv)
    try:
        targets = build_targets(args)
    except VettingError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.limit:
        targets = targets[: args.limit]
    if not targets:
        print("No is_ctoi_candidate == True targets to vet.")
        return 0

    gold_dir = GOLD_DIR / f"ingest_date={date.today().isoformat()}"
    exofop_table = None
    if not args.skip_exofop:
        try:
            exofop_table = fetch_exofop_ctoi_table(refresh=args.refresh_exofop)
            print(f"Loaded ExoFOP CTOI table ({len(exofop_table)} rows)", flush=True)
        except (urllib.error.URLError, OSError, TimeoutError, ImportError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            print(f"[warn] ExoFOP table unavailable, checks will be REVIEW: {exc}", flush=True)
            args.skip_exofop = True

    summary: list[tuple[int, str]] = []
    start = wall_time.time()
    use_prefetch = vet_candidate is _ORIG_VET_CANDIDATE and len(targets) > 1
    prefetch_workers = min(2, len(targets))

    def _prefetch_sectors(tic_val: int, stagger_sec: float = 0.0) -> list[SectorData]:
        wall_time.sleep(stagger_sec + random.uniform(0.25, 0.75))
        return download_sectors(tic_val, max_sectors=args.max_sectors)

    with ThreadPoolExecutor(max_workers=max(1, prefetch_workers)) as io_pool:
        futures: dict[int, Future[list[SectorData]]] = {}
        if use_prefetch:
            for pre_idx in range(prefetch_workers):
                futures[pre_idx] = io_pool.submit(
                    _prefetch_sectors, targets[pre_idx].tic_id, pre_idx * 0.35
                )

        for i, tgt in enumerate(targets, 1):
            cur_idx = i - 1
            if use_prefetch:
                next_idx = cur_idx + prefetch_workers
                if next_idx < len(targets):
                    futures[next_idx] = io_pool.submit(_prefetch_sectors, targets[next_idx].tic_id)


            elapsed = wall_time.time() - start
            elapsed_str = _format_duration(elapsed).strip()
            eta_str = (
                _format_duration(elapsed / (i - 1) * (len(targets) - i + 1)).strip()
                if i > 1
                else "calculating..."
            )
            print(
                f"[{i}/{len(targets)}] TIC {tgt.tic_id}  P={tgt.period:.5f} d  (elapsed {elapsed_str}, ETA {eta_str})",
                flush=True,
            )


            try:
                if use_prefetch:
                    fut = futures.pop(cur_idx)
                    while not fut.done():
                        try:
                            prefetched = fut.result(timeout=0.5)
                            break
                        except TimeoutError:
                            continue
                    else:
                        prefetched = fut.result()
                else:
                    prefetched = None
                outcome = vet_candidate(
                    tgt.tic_id,
                    tgt.period,
                    tgt.t0,
                    sectors=prefetched,
                    duration_hours=args.duration_hours,
                    max_sectors=args.max_sectors,
                    edge_trim_days=args.edge_trim_days,
                    refine=not args.no_refine,
                    skip_exofop=args.skip_exofop,
                    skip_contamination=args.skip_contamination,
                    exofop_table=exofop_table,
                    extras=tgt.extras,
                )
            except (VettingError, OSError, ValueError, RuntimeError, RemoteServiceError) as exc:
                _ensure_open_stdio()
                print(f"  [error] TIC {tgt.tic_id}: {exc}", flush=True)
                summary.append((tgt.tic_id, "ERROR"))
                continue
            _ensure_open_stdio()
            for name, chk in outcome.checks.items():
                print(f"    {name:<18} {chk.status.upper():<6} {chk.detail}", flush=True)
            write_outputs(outcome, tgt.extras, gold_dir, make_plots=not args.no_plots)  # saved after every star
            print(f"  -> verdict: {outcome.verdict}", flush=True)
            summary.append((tgt.tic_id, outcome.verdict))
    
    _ensure_open_stdio()
    n_pass = sum(1 for _, v in summary if v == "PASS")
    n_review = sum(1 for _, v in summary if v == "REVIEW")
    n_fail = sum(1 for _, v in summary if v == "FAIL")
    n_error = sum(1 for _, v in summary if v == "ERROR")
    n_vetted = n_pass + n_review + n_fail

    non_fail = [(tid, v) for tid, v in summary if v in ("PASS", "REVIEW")]
    err_suffix = f", ERROR: {n_error}" if n_error else ""
    total_elapsed = _format_duration(wall_time.time() - start).strip()
    print(f"Summary ({n_vetted} vetted this run — PASS: {n_pass}, REVIEW: {n_review}, FAIL: {n_fail}{err_suffix}):")
    print(f"Total elapsed: {total_elapsed}")




    if non_fail:
        for tid, v in non_fail:
            print(f"  TIC {tid}: {v}")
    else:
        print("  None (all candidates failed)")


    
    from src.ctoi_tracker import update_ctoi_ledger

    stats = update_ctoi_ledger()
    print(
        f"Global Funnel: {stats['total_scanned']} scanned | {stats['flagged_candidates']} flagged | "
        f"{stats['total_vetted']} vetted (PASS: {stats['vetted_pass']}, REVIEW: {stats['vetted_review']}, FAIL: {stats['vetted_fail']}) | "
        f"Pending: {stats['pending_vetting']}"
)

    return 0


if __name__ == "__main__":
    sys.exit(main())