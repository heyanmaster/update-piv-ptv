# -*- coding: utf-8 -*-
"""
PTV processing wrappers (FFPIV-style) for pyorc.

NOTE
----
Your current `ptv.py` is effectively a copy of `ffpiv.py` (cross-correlation PIV),
so `get_ptv(...)` is not a PTV algorithm.

This module implements a real PTV backend while keeping the same scheduling/shape
conventions as FF-PIV:
- chunked processing with 1-frame overlap
- returns xr.Dataset(time, y, x) with at least: v_x, v_y, corr, s2n

Engines
-------
engine="klt"
    Shi–Tomasi feature detection + pyramidal Lucas–Kanade optical flow (KLT).
engine="classic"
    Threshold/contour centroid detection + nearest-neighbor matching (1-1).
"""

from __future__ import annotations

import gc
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import xarray as xr
from tqdm import tqdm

from ffpiv import window

try:
    import cv2  # type: ignore
except Exception as e:  # pragma: no cover
    raise ImportError("PTV backend requires opencv-python. Install with: pip install opencv-python") from e


# =============================================================================
# 2) Global constants (kept similar to ffpiv.py)
# =============================================================================
CHUNK_SIZE_ERROR = (
    "Chunk size with selected nr of chunks ({chunks}) is 2 or less. If you manually "
    "selected `chunksize={chunksize}` then consider increasing chunk size to at least 2, and preferrably more. If memory "
    "is limited, consider closing memory intensive applications. If pyorc crashes, then this is due to "
    " insufficient memory."
)
CHUNK_SIZE_WARNING = (
    "Memory availability is poor ({avail_mem} GB). Chunk size is automatically set to {chunksize} to avoid "
    "memory issues. If pyorc crashes, then this is due to insufficient memory. Consider to manually set a lower "
    "chunk size e.g using `get_ptv(engine={engine}, chunksize=5)` or close memory intensive applications."
)


# =============================================================================
# 2) Parameter bundles (dataclasses)
# =============================================================================
@dataclass
class KLTParams:
    # Shi–Tomasi (goodFeaturesToTrack)
    max_corners: int = 8000
    quality_level: float = 0.01
    min_distance: float = 4.0
    block_size: int = 7

    # LK optical flow (calcOpticalFlowPyrLK)
    win_size: Tuple[int, int] = (21, 21)
    max_level: int = 3
    iters: int = 30
    eps: float = 0.01

    # filtering
    fb_check: bool = True
    fb_max: float = 2.0        # forward-backward error <= fb_max (px)
    lk_err_max: float = 50.0   # LK err <= lk_err_max (OpenCV units; roughly px)
    max_disp_px: Optional[float] = 25.0  # |disp| <= max_disp_px (px), None disables
    min_tracks_per_cell: int = 1

    # map tracking error -> corr proxy
    corr_mode: Literal["linear", "exp"] = "linear"
    corr_sigma: float = 2.0


@dataclass
class ClassicParams:
    # blob/centroid extraction
    thresh_mode: Literal["otsu", "fixed"] = "otsu"
    thresh_value: int = 0
    min_area: float = 3.0
    max_area: float = 10_000.0

    # matching
    max_disp_px: float = 25.0
    min_tracks_per_cell: int = 1


# =============================================================================
# 3) Helper: safe loading of a frame chunk (same as ffpiv.load_frame_chunk)
# =============================================================================
def load_frame_chunk(da: xr.DataArray) -> xr.DataArray:
    """Load frame chunk into memory. If not successful, try to reduce its size."""
    da_loaded = da.copy(deep=True)
    try:
        da_loaded = da.load()
    except TypeError:
        da_loaded = da[:-1]
        da_loaded = load_frame_chunk(da_loaded)
    return da_loaded


# =============================================================================
# Utility helpers
# =============================================================================
def _to_u8(frame: np.ndarray) -> np.ndarray:
    """Convert arbitrary numeric image to uint8 with robust scaling."""
    f = np.asarray(frame)
    if f.dtype == np.uint8:
        return f
    f = f.astype(np.float32)
    lo, hi = np.nanpercentile(f, [1, 99])
    if (not np.isfinite(lo)) or (not np.isfinite(hi)) or (hi - lo) < 1e-12:
        lo, hi = np.nanmin(f), np.nanmax(f)
        if (not np.isfinite(lo)) or (not np.isfinite(hi)) or (hi - lo) < 1e-12:
            return np.zeros_like(f, dtype=np.uint8)
    u = (f - lo) / (hi - lo)
    u = np.clip(u, 0.0, 1.0)
    return (255.0 * u).astype(np.uint8)


def _to_seconds_scalar(value: Any) -> float:
    """Convert numeric or timedelta-like scalar values to seconds."""
    arr = np.asarray(value)
    if np.issubdtype(arr.dtype, np.timedelta64):
        return float(arr / np.timedelta64(1, "s"))
    return float(arr)


def _coerce_polygon_xy(roi_polygon: Any) -> Optional[Sequence[Sequence[float]]]:
    """
    Accept ROI in multiple forms:
      - list/tuple of (x,y)
      - shapely Polygon (uses exterior coords)
    """
    if roi_polygon is None:
        return None
    # shapely Polygon support
    if hasattr(roi_polygon, "exterior") and hasattr(roi_polygon.exterior, "coords"):
        return [(float(x), float(y)) for x, y in list(roi_polygon.exterior.coords)]
    # already sequence of points
    return roi_polygon


def polygon_to_mask(shape_hw: Tuple[int, int], polygon_xy: Sequence[Sequence[float]], inside: bool = True) -> np.ndarray:
    """Rasterize polygon into uint8 mask (255 inside, 0 outside)."""
    H, W = shape_hw
    poly = np.asarray(polygon_xy, dtype=np.int32).reshape(-1, 1, 2)
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    return mask if inside else (255 - mask).astype(np.uint8)


def _grid_centers_from_window(
    dim_size: Tuple[int, int],
    window_size: Tuple[int, int],
    overlap: Tuple[int, int],
    search_area_size: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    cols_vector, rows_vector = window.get_rect_coordinates(
        dim_size=dim_size,
        window_size=window_size,
        overlap=overlap,
        search_area_size=search_area_size,
    )
    return np.asarray(cols_vector, dtype=np.float32), np.asarray(rows_vector, dtype=np.float32)


def _corr_s2n_from_err(err: np.ndarray, *, mode: str, err_max: float, sigma: float) -> Tuple[np.ndarray, np.ndarray]:
    """Map a tracking error to a [0,1] corr proxy and a monotonic s2n proxy."""
    err = err.astype(np.float32)
    if mode == "exp":
        corr = np.exp(-err / max(float(sigma), 1e-6)).astype(np.float32)
    else:
        corr = np.clip(1.0 - err / max(float(err_max), 1e-6), 0.0, 1.0).astype(np.float32)
    s2n = (1.0 + 4.0 * corr).astype(np.float32)
    return corr, s2n


def _grid_aggregate_sparse(
    x0: np.ndarray,
    y0: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    q: np.ndarray,
    cols_vector: np.ndarray,
    rows_vector: np.ndarray,
    n_cols: int,
    n_rows: int,
    *,
    min_tracks: int = 1,
    extra_field: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate sparse vectors (anchored at pixel x0,y0) onto the PIV grid."""
    sx = float(cols_vector[1] - cols_vector[0]) if len(cols_vector) > 1 else 1.0
    sy = float(rows_vector[1] - rows_vector[0]) if len(rows_vector) > 1 else 1.0
    x0c = float(cols_vector[0])
    y0c = float(rows_vector[0])

    ix = np.rint((x0 - x0c) / sx).astype(np.int32)
    iy = np.rint((y0 - y0c) / sy).astype(np.int32)

    inside = (ix >= 0) & (ix < n_cols) & (iy >= 0) & (iy < n_rows) & np.isfinite(vx) & np.isfinite(vy)
    ix = ix[inside]
    iy = iy[inside]
    vx = vx[inside].astype(np.float32)
    vy = vy[inside].astype(np.float32)
    q = q[inside].astype(np.float32)
    if extra_field is not None:
        extra_field = extra_field[inside].astype(np.float32)

    if ix.size == 0:
        nan = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
        return nan, nan, nan, np.zeros((n_rows, n_cols), np.int16), nan

    w = np.clip(q, 0.0, 1.0).astype(np.float32)
    wsum = np.zeros((n_rows, n_cols), dtype=np.float32)
    vxsum = np.zeros((n_rows, n_cols), dtype=np.float32)
    vysum = np.zeros((n_rows, n_cols), dtype=np.float32)
    qsum = np.zeros((n_rows, n_cols), dtype=np.float32)
    cnt = np.zeros((n_rows, n_cols), dtype=np.int16)

    np.add.at(wsum, (iy, ix), w)
    np.add.at(vxsum, (iy, ix), vx * w)
    np.add.at(vysum, (iy, ix), vy * w)
    np.add.at(qsum, (iy, ix), q)
    np.add.at(cnt, (iy, ix), 1)

    with np.errstate(invalid="ignore", divide="ignore"):
        vxo = vxsum / wsum
        vyo = vysum / wsum
        qo = qsum / np.maximum(cnt.astype(np.float32), 1.0)

    vxo[wsum <= 0] = np.nan
    vyo[wsum <= 0] = np.nan
    qo[cnt <= 0] = np.nan

    if extra_field is not None:
        esum = np.zeros((n_rows, n_cols), dtype=np.float32)
        np.add.at(esum, (iy, ix), extra_field)
        eo = esum / np.maximum(cnt.astype(np.float32), 1.0)
        eo[cnt <= 0] = np.nan
    else:
        eo = np.full((n_rows, n_cols), np.nan, dtype=np.float32)

    if min_tracks > 1:
        bad = cnt < int(min_tracks)
        vxo[bad] = np.nan
        vyo[bad] = np.nan
        qo[bad] = np.nan
        eo[bad] = np.nan

    return vxo, vyo, qo, cnt, eo


# =============================================================================
# 6) Low-level: displacement estimation per frame pair
# =============================================================================
def _klt_pair_displacements(
    img0_u8: np.ndarray,
    img1_u8: np.ndarray,
    mask_u8: Optional[np.ndarray],
    params: KLTParams,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """KLT PTV: return x0,y0,dx,dy,err (all in pixels)."""
    p0 = cv2.goodFeaturesToTrack(
        img0_u8,
        maxCorners=int(params.max_corners),
        qualityLevel=float(params.quality_level),
        minDistance=float(params.min_distance),
        blockSize=int(params.block_size),
        mask=mask_u8,
    )
    if p0 is None or len(p0) == 0:
        return (np.empty((0,), np.float32),) * 5  # type: ignore

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, int(params.iters), float(params.eps))
    p1, st, lk_err = cv2.calcOpticalFlowPyrLK(
        img0_u8, img1_u8, p0, None,
        winSize=tuple(map(int, params.win_size)),
        maxLevel=int(params.max_level),
        criteria=criteria,
    )
    if p1 is None:
        return (np.empty((0,), np.float32),) * 5  # type: ignore

    p0_xy = p0.reshape(-1, 2).astype(np.float32)
    p1_xy = p1.reshape(-1, 2).astype(np.float32)
    st = st.reshape(-1).astype(bool)
    lk_err = lk_err.reshape(-1).astype(np.float32)

    if params.fb_check:
        p0b, _, _ = cv2.calcOpticalFlowPyrLK(
            img1_u8, img0_u8, p1, None,
            winSize=tuple(map(int, params.win_size)),
            maxLevel=int(params.max_level),
            criteria=criteria,
        )
        if p0b is None:
            fb = np.full((len(p0_xy),), np.inf, dtype=np.float32)
        else:
            fb = np.linalg.norm(p0_xy - p0b.reshape(-1, 2).astype(np.float32), axis=1).astype(np.float32)
        err = fb
        ok = st & np.isfinite(err) & (err <= float(params.fb_max))
    else:
        err = lk_err
        ok = st & np.isfinite(err) & (err <= float(params.lk_err_max))

    dxy = (p1_xy - p0_xy).astype(np.float32)
    disp = np.linalg.norm(dxy, axis=1).astype(np.float32)
    if params.max_disp_px is not None:
        ok &= np.isfinite(disp) & (disp <= float(params.max_disp_px))

    p0_ok = p0_xy[ok]
    dxy_ok = dxy[ok]
    err_ok = err[ok]

    if p0_ok.size == 0:
        return (np.empty((0,), np.float32),) * 5  # type: ignore

    x0 = p0_ok[:, 0]
    y0 = p0_ok[:, 1]
    dx = dxy_ok[:, 0]
    dy = dxy_ok[:, 1]
    return x0, y0, dx, dy, err_ok


def _classic_pair_displacements(
    img0_u8: np.ndarray,
    img1_u8: np.ndarray,
    mask_u8: Optional[np.ndarray],
    params: ClassicParams,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Classic PTV: centroid extraction + nearest-neighbor matching. Returns x0,y0,dx,dy,match_dist (px)."""

    def detect_centroids(img_u8: np.ndarray) -> np.ndarray:
        if mask_u8 is not None:
            img_u8 = cv2.bitwise_and(img_u8, mask_u8)

        if params.thresh_mode == "otsu":
            _, bw = cv2.threshold(img_u8, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        else:
            _, bw = cv2.threshold(img_u8, int(params.thresh_value), 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pts = []
        for c in contours:
            a = cv2.contourArea(c)
            if a < float(params.min_area) or a > float(params.max_area):
                continue
            M = cv2.moments(c)
            if M["m00"] <= 1e-12:
                continue
            pts.append((float(M["m10"] / M["m00"]), float(M["m01"] / M["m00"])))
        return np.asarray(pts, dtype=np.float32)

    p0 = detect_centroids(img0_u8)
    p1 = detect_centroids(img1_u8)
    if p0.size == 0 or p1.size == 0:
        return (np.empty((0,), np.float32),) * 5  # type: ignore

    maxd = float(params.max_disp_px)

    # Prefer KDTree if available
    try:
        from scipy.spatial import cKDTree  # type: ignore

        tree = cKDTree(p1)
        dists, idx = tree.query(p0, distance_upper_bound=maxd)

        ok = np.isfinite(dists) & (dists < maxd) & (idx < len(p1))
        i0 = np.where(ok)[0]
        i1 = idx[ok].astype(np.int32)
        dist = dists[ok].astype(np.float32)

        # enforce 1-1 matches by greedy smallest distance
        order = np.argsort(dist)
        used1 = set()
        keep0, keep1, keepd = [], [], []
        for k in order:
            j0 = int(i0[k])
            j1 = int(i1[k])
            if j1 in used1:
                continue
            used1.add(j1)
            keep0.append(j0)
            keep1.append(j1)
            keepd.append(dist[k])

        if len(keep0) == 0:
            return (np.empty((0,), np.float32),) * 5  # type: ignore

        keep0 = np.asarray(keep0, dtype=np.int32)
        keep1 = np.asarray(keep1, dtype=np.int32)
        dist = np.asarray(keepd, dtype=np.float32)

        p0m = p0[keep0]
        p1m = p1[keep1]

    except Exception:
        # fallback O(N0*N1) greedy
        used = np.zeros((len(p1),), dtype=bool)
        p0m, p1m, dist = [], [], []
        for i in range(len(p0)):
            d2 = np.sum((p1 - p0[i]) ** 2, axis=1)
            j = int(np.argmin(d2))
            d = float(np.sqrt(d2[j]))
            if d <= maxd and (not used[j]):
                used[j] = True
                p0m.append(p0[i])
                p1m.append(p1[j])
                dist.append(d)

        if len(p0m) == 0:
            return (np.empty((0,), np.float32),) * 5  # type: ignore

        p0m = np.asarray(p0m, dtype=np.float32)
        p1m = np.asarray(p1m, dtype=np.float32)
        dist = np.asarray(dist, dtype=np.float32)

    dxy = (p1m - p0m).astype(np.float32)
    x0 = p0m[:, 0]
    y0 = p0m[:, 1]
    dx = dxy[:, 0]
    dy = dxy[:, 1]
    return x0, y0, dx, dy, dist


# =============================================================================
# 5) Per-chunk computation (time-resolved)
# =============================================================================
def _get_ptv_timestep_chunk(
    da: xr.DataArray,
    y: np.ndarray,
    x: np.ndarray,
    dt_chunk: xr.DataArray,
    window_size: Tuple[int, int],
    overlap: Tuple[int, int],
    search_area_size: Tuple[int, int],
    res_y: float,
    res_x: float,
    engine: Literal["klt", "classic"],
    *,
    roi_polygon: Optional[Any] = None,
    roi_inside: bool = True,
    extra_mask_u8: Optional[np.ndarray] = None,
    klt_params: Optional[Union[KLTParams, Dict[str, Any]]] = None,
    classic_params: Optional[Union[ClassicParams, Dict[str, Any]]] = None,
    corr_min: float = 0.2,
    s2n_min: float = 3.0,
    quality_count_min: Optional[int] = None,
    quality_err_max: Optional[float] = None,
    quality_match_dist_max: Optional[float] = None,
) -> xr.Dataset:
    if klt_params is None:
        klt_params = KLTParams()
    elif isinstance(klt_params, dict):
        klt_params = KLTParams(**klt_params)

    if classic_params is None:
        classic_params = ClassicParams()
    elif isinstance(classic_params, dict):
        classic_params = ClassicParams(**classic_params)

    dim_size = da[0].shape
    H, W = dim_size
    cols_vector, rows_vector = _grid_centers_from_window(dim_size, window_size, overlap, search_area_size)
    n_rows, n_cols = len(y), len(x)

    # ROI mask
    mask_u8: Optional[np.ndarray] = None
    roi_polygon_xy = _coerce_polygon_xy(roi_polygon)
    if roi_polygon_xy is not None:
        mask_u8 = polygon_to_mask((H, W), roi_polygon_xy, inside=roi_inside)

    if extra_mask_u8 is not None:
        extra_mask_u8 = np.asarray(extra_mask_u8, dtype=np.uint8)
        if extra_mask_u8.shape != (H, W):
            raise ValueError(f"extra_mask_u8 shape must be {(H, W)}, got {extra_mask_u8.shape}")
        mask_u8 = extra_mask_u8 if mask_u8 is None else cv2.bitwise_and(mask_u8, extra_mask_u8)

    time = da.time[1:]
    nt = len(time)

    v_x = np.full((nt, n_rows, n_cols), np.nan, dtype=np.float32)
    v_y = np.full((nt, n_rows, n_cols), np.nan, dtype=np.float32)
    corr = np.full((nt, n_rows, n_cols), np.nan, dtype=np.float32)
    s2n = np.full((nt, n_rows, n_cols), np.nan, dtype=np.float32)
    count = np.zeros((nt, n_rows, n_cols), dtype=np.int16)
    n_valid_pairs = np.zeros((nt, n_rows, n_cols), dtype=np.int16)

    # diagnostics
    err = np.full((nt, n_rows, n_cols), np.nan, dtype=np.float32)           # for klt
    match_dist_px = np.full((nt, n_rows, n_cols), np.nan, dtype=np.float32) # for classic

    for k in range(nt):
        img0 = _to_u8(da.isel(time=k).values)
        img1 = _to_u8(da.isel(time=k + 1).values)
        dt_s = _to_seconds_scalar(dt_chunk.sel(time=time[k]).values)

        if not np.isfinite(dt_s) or dt_s <= 0:
            continue

        if engine == "klt":
            x0, y0, dx, dy, e = _klt_pair_displacements(img0, img1, mask_u8, klt_params)  # type: ignore[arg-type]
            if x0.size == 0:
                continue

            vx = (dx * float(res_x) / dt_s).astype(np.float32)
            vy = (dy * float(res_y) / dt_s).astype(np.float32)

            err_max = float(klt_params.fb_max if klt_params.fb_check else klt_params.lk_err_max)  # type: ignore[union-attr]
            c, _sn = _corr_s2n_from_err(
                e,
                mode=str(klt_params.corr_mode),  # type: ignore[union-attr]
                err_max=err_max,
                sigma=float(klt_params.corr_sigma),  # type: ignore[union-attr]
            )

            vxo, vyo, co, cnt, eo = _grid_aggregate_sparse(
                x0, y0, vx, vy, c,
                cols_vector, rows_vector, n_cols, n_rows,
                min_tracks=int(klt_params.min_tracks_per_cell),  # type: ignore[union-attr]
                extra_field=e,
            )
            v_x[k], v_y[k], corr[k], s2n[k], count[k], err[k] = (
                vxo, vyo, co, (1.0 + 4.0 * co).astype(np.float32), cnt, eo
            )

        else:  # classic
            x0, y0, dx, dy, dist = _classic_pair_displacements(img0, img1, mask_u8, classic_params)  # type: ignore[arg-type]
            if x0.size == 0:
                continue

            vx = (dx * float(res_x) / dt_s).astype(np.float32)
            vy = (dy * float(res_y) / dt_s).astype(np.float32)

            c = np.clip(
                1.0 - dist / max(float(classic_params.max_disp_px), 1e-6),  # type: ignore[union-attr]
                0.0, 1.0
            ).astype(np.float32)

            vxo, vyo, co, cnt, do = _grid_aggregate_sparse(
                x0, y0, vx, vy, c,
                cols_vector, rows_vector, n_cols, n_rows,
                min_tracks=int(classic_params.min_tracks_per_cell),  # type: ignore[union-attr]
                extra_field=dist,
            )
            v_x[k], v_y[k], corr[k], s2n[k], count[k], match_dist_px[k] = (
                vxo, vyo, co, (1.0 + 4.0 * co).astype(np.float32), cnt, do
            )

        # thresholds (same semantics as ffpiv)
        bad = (~np.isfinite(corr[k])) | (corr[k] < float(corr_min)) | (~np.isfinite(s2n[k])) | (s2n[k] < float(s2n_min))
        if quality_count_min is not None:
            bad |= count[k] < int(quality_count_min)
        if engine == "klt" and quality_err_max is not None:
            bad |= (~np.isfinite(err[k])) | (err[k] > float(quality_err_max))
        if engine == "classic" and quality_match_dist_max is not None:
            bad |= (~np.isfinite(match_dist_px[k])) | (match_dist_px[k] > float(quality_match_dist_max))
        v_x[k][bad] = np.nan
        v_y[k][bad] = np.nan
        corr[k][bad] = 0.0
        s2n[k][bad] = 0.0
        err[k][bad] = np.nan
        match_dist_px[k][bad] = np.nan
        n_valid_pairs[k] = (count[k] > 0).astype(np.int16)
        n_valid_pairs[k][bad] = 0

    ds = xr.Dataset(
        {
            "s2n": (["time", "y", "x"], s2n),
            "corr": (["time", "y", "x"], corr),
            "v_x": (["time", "y", "x"], v_x),
            "v_y": (["time", "y", "x"], v_y),
            "count": (["time", "y", "x"], count),
            "n_valid_pairs": (["time", "y", "x"], n_valid_pairs),
            "err": (["time", "y", "x"], err),
            "match_dist_px": (["time", "y", "x"], match_dist_px),
            # aliases
            "u": (["time", "y", "x"], v_x),
            "v": (["time", "y", "x"], v_y),
        },
        coords={"time": time, "y": y, "x": x},
    )
    return ds


# =============================================================================
# 4) Main entry: get_ptv (FFPIV-style scheduling)
# =============================================================================
def get_ptv(
    frames: xr.DataArray,
    y: np.ndarray,
    x: np.ndarray,
    dt: xr.DataArray,
    window_size: Tuple[int, int],
    overlap: Tuple[int, int],
    search_area_size: Tuple[int, int],
    res_y: float,
    res_x: float,
    chunksize: Optional[int] = None,
    memory_factor: float = 2,
    engine: Literal["klt", "classic"] = "klt",
    ensemble_corr: bool = False,
    corr_min: float = 0.2,
    s2n_min: float = 3.0,
    count_min: float = 0.2,
    quality_count_min: Optional[int] = None,
    quality_err_max: Optional[float] = None,
    quality_match_dist_max: Optional[float] = None,
    # PTV extras
    roi_polygon: Optional[Any] = None,
    roi_inside: bool = True,
    extra_mask_u8: Optional[np.ndarray] = None,
    klt_params: Optional[Union[KLTParams, Dict[str, Any]]] = None,
    classic_params: Optional[Union[ClassicParams, Dict[str, Any]]] = None,
    apply_timestep_filter: bool = False,
) -> xr.Dataset:
    """
    Compute time-resolved Particle Tracking Velocimetry (PTV) on a projected frame stack.

    Returns
    -------
    xr.Dataset
        Always includes variables: v_x, v_y, corr, s2n (dims: time,y,x).
        Also includes: count, err, match_dist_px, and aliases u/v.
    """
    if len(frames) < 2:
        raise ValueError("Need at least 2 frames for PTV.")
    if engine not in ("klt", "classic"):
        raise ValueError(f"engine must be 'klt' or 'classic', got {engine}")
    if quality_count_min is not None and int(quality_count_min) < 1:
        raise ValueError("`quality_count_min` must be >= 1 when provided.")
    if quality_err_max is not None and float(quality_err_max) <= 0:
        raise ValueError("`quality_err_max` must be > 0 when provided.")
    if quality_match_dist_max is not None and float(quality_match_dist_max) <= 0:
        raise ValueError("`quality_match_dist_max` must be > 0 when provided.")
    if quality_err_max is not None and engine != "klt":
        raise ValueError("`quality_err_max` can only be used with engine='klt'.")
    if quality_match_dist_max is not None and engine != "classic":
        raise ValueError("`quality_match_dist_max` can only be used with engine='classic'.")

    # keep same "even window" convention as pyorc (through ffpiv.window)
    window_size = window.round_to_even(window_size)

    # memory estimation: reuse ffpiv.window.required_memory for consistency (overestimates for PTV, but safe)
    dim_size = frames[0].shape
    req_mem = window.required_memory(
        n_frames=len(frames),
        dim_size=dim_size,
        window_size=window_size,
        overlap=overlap,
        search_area_size=search_area_size,
    )

    if chunksize is None:
        avail_mem = window.available_memory() / memory_factor
        chunks = int((req_mem // avail_mem) + 1)
        chunksize = int(np.ceil((len(frames)) / chunks))
        if chunksize <= 5:
            warnings.warn(
                CHUNK_SIZE_WARNING.format(avail_mem=avail_mem / 1e9, chunksize=chunksize, engine=engine),
                stacklevel=2,
            )
            chunksize = 5
            chunks = int(np.ceil((len(frames)) / chunksize))

    if chunksize < 2:
        chunks = int(np.ceil((len(frames)) / max(chunksize, 1)))
        raise OverflowError(CHUNK_SIZE_ERROR.format(chunks=chunks, chunksize=chunksize))

    # chunk frames with 1-frame overlap (same as ffpiv)
    chunks = int(np.ceil((len(frames)) / chunksize))
    frames_chunks = [
        frames[np.maximum(chunk * chunksize - 1, 0): (chunk + 1) * chunksize]
        for chunk in range(chunks)
    ]
    frames_chunks = [fc for fc in frames_chunks if len(fc) >= 2]

    n_rows, n_cols = len(y), len(x)

    if ensemble_corr:
        ds = _get_ptv_mean(
            frames_chunks,
            y,
            x,
            dt,
            res_y,
            res_x,
            n_cols,
            n_rows,
            window_size,
            overlap,
            search_area_size,
            engine,
            corr_min,
            s2n_min,
            count_min,
            quality_count_min=quality_count_min,
            quality_err_max=quality_err_max,
            quality_match_dist_max=quality_match_dist_max,
            roi_polygon=roi_polygon,
            roi_inside=roi_inside,
            extra_mask_u8=extra_mask_u8,
            klt_params=klt_params,
            classic_params=classic_params,
        )
    else:
        ds = _get_ptv_timestep(
            frames_chunks,
            y,
            x,
            dt,
            res_y,
            res_x,
            n_cols,
            n_rows,
            window_size,
            overlap,
            search_area_size,
            engine,
            roi_polygon=roi_polygon,
            roi_inside=roi_inside,
            extra_mask_u8=extra_mask_u8,
            klt_params=klt_params,
            classic_params=classic_params,
            corr_min=corr_min,
            s2n_min=s2n_min,
            apply_timestep_filter=apply_timestep_filter,
            quality_count_min=quality_count_min,
            quality_err_max=quality_err_max,
            quality_match_dist_max=quality_match_dist_max,
        )

    ds.attrs.update(
        ptv_engine=engine,
        ptv_n_frames_group=2,
        ptv_temporal_method="2frame_pair_tracking",
        ptv_timestep_filter_applied=bool(apply_timestep_filter and not ensemble_corr),
    )
    ds.attrs["ptv_output_schema"] = "standard_v1"
    if quality_count_min is not None:
        ds.attrs["ptv_quality_count_min"] = int(quality_count_min)
    if quality_err_max is not None:
        ds.attrs["ptv_quality_err_max"] = float(quality_err_max)
    if quality_match_dist_max is not None:
        ds.attrs["ptv_quality_match_dist_max"] = float(quality_match_dist_max)
    return ds


# =============================================================================
# 4.4 A) Ensemble mode: average velocities (PTV does not have cross-corr stacks)
# =============================================================================
def _get_ptv_mean(
    frames_chunks,
    y,
    x,
    dt,
    res_y,
    res_x,
    n_cols,
    n_rows,
    window_size,
    overlap,
    search_area_size,
    engine,
    corr_min,
    s2n_min,
    count_min,
    quality_count_min=None,
    quality_err_max=None,
    quality_match_dist_max=None,
    *,
    roi_polygon=None,
    roi_inside=True,
    extra_mask_u8=None,
    klt_params=None,
    classic_params=None,
):
    pbar = tqdm(range(len(frames_chunks)), position=0, leave=True)
    pbar.set_description("Computing PTV per chunk (ensemble)")

    sum_vx = np.zeros((n_rows, n_cols), dtype=np.float64)
    sum_vy = np.zeros((n_rows, n_cols), dtype=np.float64)
    sum_corr = np.zeros((n_rows, n_cols), dtype=np.float64)
    sum_s2n = np.zeros((n_rows, n_cols), dtype=np.float64)
    sum_count = np.zeros((n_rows, n_cols), dtype=np.float64)
    n_valid = np.zeros((n_rows, n_cols), dtype=np.int32)

    sum_err = np.zeros((n_rows, n_cols), dtype=np.float64)
    sum_mdist = np.zeros((n_rows, n_cols), dtype=np.float64)

    time0 = None
    n_total = int(len(dt.values)) if hasattr(dt, "values") else 1

    for n in pbar:
        da = load_frame_chunk(frames_chunks[n])
        time = da.time[1:]
        if time0 is None and len(time) > 0:
            time0 = time[0:1]

        if len(da) < 2:
            frames_chunks[n] = None
            del da
            gc.collect()
            continue

        dt_chunk = dt.sel(time=time)

        ds = _get_ptv_timestep_chunk(
            da,
            y,
            x,
            dt_chunk,
            window_size=window_size,
            overlap=overlap,
            search_area_size=search_area_size,
            res_y=res_y,
            res_x=res_x,
            engine=engine,
            roi_polygon=roi_polygon,
            roi_inside=roi_inside,
            extra_mask_u8=extra_mask_u8,
            klt_params=klt_params,
            classic_params=classic_params,
            corr_min=corr_min,
            s2n_min=s2n_min,
            quality_count_min=quality_count_min,
            quality_err_max=quality_err_max,
            quality_match_dist_max=quality_match_dist_max,
        )

        vx = ds["v_x"].values.astype(np.float64)
        vy = ds["v_y"].values.astype(np.float64)
        co = ds["corr"].values.astype(np.float64)
        sn = ds["s2n"].values.astype(np.float64)
        cnt = ds["count"].values.astype(np.float64)

        valid = (co > 0.0) & np.isfinite(vx) & np.isfinite(vy)

        sum_vx += np.sum(np.where(valid, vx, 0.0), axis=0)
        sum_vy += np.sum(np.where(valid, vy, 0.0), axis=0)
        sum_corr += np.sum(np.where(valid, co, 0.0), axis=0)
        sum_s2n += np.sum(np.where(valid, sn, 0.0), axis=0)
        sum_count += np.sum(cnt, axis=0)
        n_valid += np.sum(valid.astype(np.int32), axis=0)

        if engine == "klt":
            e = ds["err"].values.astype(np.float64)
            sum_err += np.nansum(np.where(valid, e, np.nan), axis=0)
        else:
            d = ds["match_dist_px"].values.astype(np.float64)
            sum_mdist += np.nansum(np.where(valid, d, np.nan), axis=0)

        frames_chunks[n] = None
        del da, ds
        gc.collect()

    if time0 is None:
        time0 = np.asarray([])

    with np.errstate(invalid="ignore", divide="ignore"):
        vx_m = (sum_vx / n_valid).astype(np.float32)
        vy_m = (sum_vy / n_valid).astype(np.float32)
        co_m = (sum_corr / n_valid).astype(np.float32)
        sn_m = (sum_s2n / n_valid).astype(np.float32)
        cnt_m = (sum_count / max(n_total, 1)).astype(np.float32)

        if engine == "klt":
            err_m = (sum_err / n_valid).astype(np.float32)
            md_m = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
        else:
            md_m = (sum_mdist / n_valid).astype(np.float32)
            err_m = np.full((n_rows, n_cols), np.nan, dtype=np.float32)

    bad = n_valid < float(count_min) * float(max(n_total, 1))
    vx_m[bad] = np.nan
    vy_m[bad] = np.nan
    co_m[bad] = 0.0
    sn_m[bad] = 0.0
    err_m[bad] = np.nan
    md_m[bad] = np.nan

    ds_out = xr.Dataset(
        {
            "s2n": (["time", "y", "x"], sn_m[None, ...]),
            "corr": (["time", "y", "x"], co_m[None, ...]),
            "v_x": (["time", "y", "x"], vx_m[None, ...]),
            "v_y": (["time", "y", "x"], vy_m[None, ...]),
            "count": (["time", "y", "x"], cnt_m[None, ...]),
            "n_valid_pairs": (["time", "y", "x"], n_valid[None, ...].astype(np.int16)),
            "err": (["time", "y", "x"], err_m[None, ...]),
            "match_dist_px": (["time", "y", "x"], md_m[None, ...]),
            "u": (["time", "y", "x"], vx_m[None, ...]),
            "v": (["time", "y", "x"], vy_m[None, ...]),
        },
        coords={"time": np.asarray(time0), "y": y, "x": x},
    )
    return ds_out


# =============================================================================
# 4.4 B) Time-resolved mode
# =============================================================================
def _get_ptv_timestep(
    frames_chunks,
    y,
    x,
    dt,
    res_y,
    res_x,
    n_cols,
    n_rows,
    window_size,
    overlap,
    search_area_size,
    engine,
    *,
    roi_polygon=None,
    roi_inside=True,
    extra_mask_u8=None,
    klt_params=None,
    classic_params=None,
    corr_min=0.2,
    s2n_min=3.0,
    apply_timestep_filter=False,
    quality_count_min=None,
    quality_err_max=None,
    quality_match_dist_max=None,
):
    pbar = tqdm(range(len(frames_chunks)), position=0, leave=True)
    pbar.set_description("Computing PTV per chunk")

    corr_min_eff = corr_min if apply_timestep_filter else -np.inf
    s2n_min_eff = s2n_min if apply_timestep_filter else -np.inf

    ds_chunks = []
    for n in pbar:
        da = frames_chunks[n]
        da = load_frame_chunk(da)
        time = da.time[1:]
        dt_chunk = dt.sel(time=time)

        if len(da) >= 2:
            ds = _get_ptv_timestep_chunk(
                da,
                y,
                x,
                dt_chunk,
                window_size=window_size,
                overlap=overlap,
                search_area_size=search_area_size,
                res_y=res_y,
                res_x=res_x,
                engine=engine,
                roi_polygon=roi_polygon,
                roi_inside=roi_inside,
                extra_mask_u8=extra_mask_u8,
                klt_params=klt_params,
                classic_params=classic_params,
                corr_min=corr_min_eff,
                s2n_min=s2n_min_eff,
                quality_count_min=quality_count_min,
                quality_err_max=quality_err_max,
                quality_match_dist_max=quality_match_dist_max,
            )
            ds_chunks.append(ds)

        frames_chunks[n] = None
        del da
        gc.collect()

    if len(ds_chunks) == 0:
        return xr.Dataset(coords={"time": [], "y": y, "x": x})

    return xr.concat(ds_chunks, dim="time")
