"""Four-frame PTV processing wrappers (FFPIV-style) for pyorc.

This module keeps the same scheduling conventions as ``ptv.py`` but computes
velocity estimates from sliding groups of 4 frames. For each 4-frame group,
three consecutive pairwise PTV fields are fused with temporal weights.
"""

from __future__ import annotations

import gc
import warnings
from typing import Any, Dict, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import xarray as xr
from ffpiv import window
from tqdm import tqdm

from . import ptv

__all__ = ["get_ptv", "get_ptv_4frame"]

N_FRAMES_GROUP = 4
DEFAULT_WEIGHTS = (1.0, 2.0, 1.0)
VALID_ENGINES = ("klt", "classic")

CHUNK_SIZE_ERROR = (
    "Chunk size with selected nr of chunks ({chunks}) is below 4. "
    "For 4-frame PTV each chunk must contain at least 4 frames; preferably more."
)
CHUNK_SIZE_WARNING = (
    "Memory availability is poor ({avail_mem} GB). Chunk size is automatically set to {chunksize} "
    "to avoid memory issues. For 4-frame PTV, values below ~8 frames reduce efficiency."
)


def load_frame_chunk(da: xr.DataArray, min_frames: int = N_FRAMES_GROUP) -> xr.DataArray:
    """Load a frame chunk into memory.

    If loading fails, progressively reduce the chunk size from the end until the
    chunk can be loaded or it becomes smaller than ``min_frames``.
    """
    da_loaded = da.copy(deep=True)
    while True:
        try:
            da_loaded = da_loaded.load()
            return da_loaded
        except TypeError:
            if len(da_loaded) <= min_frames:
                raise
            da_loaded = da_loaded[:-1]


def _build_frame_chunks(frames: xr.DataArray, chunksize: int, n_frames_group: int):
    """Build overlapping chunks.

    For a group size of 4, neighbouring chunks overlap by 3 frames to preserve
    all 4-frame windows around chunk boundaries.
    """
    chunks = int(np.ceil(len(frames) / chunksize))
    overlap_frames = n_frames_group - 1
    frame_chunks = [
        frames[max(chunk * chunksize - overlap_frames, 0) : (chunk + 1) * chunksize]
        for chunk in range(chunks)
    ]
    frame_chunks = [fc for fc in frame_chunks if len(fc) >= n_frames_group]
    return frame_chunks, chunks


def _normalize_weights(weights: Optional[Sequence[float]], n: int) -> np.ndarray:
    if weights is None:
        weights = DEFAULT_WEIGHTS
    w = np.asarray(weights, dtype=np.float32)
    if w.ndim != 1 or len(w) != n:
        raise ValueError(f"`weights` must contain exactly {n} values for a {n+1}-frame fusion.")
    if np.any(w < 0):
        raise ValueError("`weights` must be non-negative.")
    wsum = float(w.sum())
    if wsum <= 0:
        raise ValueError("`weights` must sum to a positive value.")
    return w / wsum


def _weighted_mean(values: np.ndarray, w_eff: np.ndarray, wsum: np.ndarray) -> np.ndarray:
    """Return weighted mean over axis=0 with NaN-safe handling."""
    values = np.where(np.isfinite(values), values, 0.0).astype(np.float32)
    numerator = np.sum(values * w_eff, axis=0)
    out = np.full_like(numerator, np.nan, dtype=np.float32)
    valid = wsum > 0
    out[valid] = (numerator[valid] / wsum[valid]).astype(np.float32)
    return out


def _fuse_pair_dataset(
    ds_pairs: xr.Dataset,
    weights: np.ndarray,
    count_min: float,
    engine: Literal["klt", "classic"],
    apply_timestep_filter: bool = False,
    quality_count_min: Optional[int] = None,
    quality_err_max: Optional[float] = None,
    quality_match_dist_max: Optional[float] = None,
) -> xr.Dataset:
    """Fuse 3 consecutive pairwise PTV fields into 4-frame fields."""
    vx_pairs = ds_pairs["v_x"].values.astype(np.float32)
    vy_pairs = ds_pairs["v_y"].values.astype(np.float32)
    corr_pairs = ds_pairs["corr"].values.astype(np.float32)
    s2n_pairs = ds_pairs["s2n"].values.astype(np.float32)
    count_pairs = ds_pairs["count"].values.astype(np.float32)

    if vx_pairs.shape[0] < 3:
        raise ValueError("At least 4 frames are required to form one 4-frame PTV estimate.")

    n_rows = vx_pairs.shape[1]
    n_cols = vx_pairs.shape[2]
    min_valid_pairs = int(np.ceil(float(count_min) * 3.0))

    v_x_4 = []
    v_y_4 = []
    corr_4 = []
    s2n_4 = []
    count_4 = []
    n_valid_pairs_4 = []
    err_4 = []
    match_dist_4 = []

    for i in range(vx_pairs.shape[0] - 2):
        sl = slice(i, i + 3)
        vx_w = vx_pairs[sl]
        vy_w = vy_pairs[sl]
        corr_w = corr_pairs[sl]
        s2n_w = s2n_pairs[sl]
        cnt_w = count_pairs[sl]

        valid = (
            np.isfinite(vx_w)
            & np.isfinite(vy_w)
            & np.isfinite(corr_w)
            & np.isfinite(s2n_w)
        )
        if apply_timestep_filter:
            valid &= (corr_w > 0.0) & (s2n_w > 0.0)

        w_eff = np.where(valid, weights[:, None, None], 0.0).astype(np.float32)
        wsum = w_eff.sum(axis=0)

        vxo = _weighted_mean(vx_w, w_eff, wsum)
        vyo = _weighted_mean(vy_w, w_eff, wsum)
        co = _weighted_mean(corr_w, w_eff, wsum)
        sn = _weighted_mean(s2n_w, w_eff, wsum)

        cnt = np.sum(np.where(valid, cnt_w, 0.0), axis=0).astype(np.int16)
        n_valid_pairs = np.sum(valid, axis=0).astype(np.int16)

        if engine == "klt":
            err_w = ds_pairs["err"].values[sl].astype(np.float32)
            eo = _weighted_mean(err_w, w_eff, wsum)
            mo = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
        else:
            dist_w = ds_pairs["match_dist_px"].values[sl].astype(np.float32)
            mo = _weighted_mean(dist_w, w_eff, wsum)
            eo = np.full((n_rows, n_cols), np.nan, dtype=np.float32)

        bad = wsum <= 0.0
        if apply_timestep_filter and min_valid_pairs > 1:
            bad |= n_valid_pairs < min_valid_pairs
        if quality_count_min is not None:
            bad |= cnt < int(quality_count_min)
        if engine == "klt" and quality_err_max is not None:
            bad |= (~np.isfinite(eo)) | (eo > float(quality_err_max))
        if engine == "classic" and quality_match_dist_max is not None:
            bad |= (~np.isfinite(mo)) | (mo > float(quality_match_dist_max))

        vxo[bad] = np.nan
        vyo[bad] = np.nan
        co[bad] = 0.0
        sn[bad] = 0.0
        cnt[bad] = 0
        n_valid_pairs[bad] = 0
        eo[bad] = np.nan
        mo[bad] = np.nan

        v_x_4.append(vxo)
        v_y_4.append(vyo)
        corr_4.append(co)
        s2n_4.append(sn)
        count_4.append(cnt)
        n_valid_pairs_4.append(n_valid_pairs)
        err_4.append(eo)
        match_dist_4.append(mo)

    time = ds_pairs.time.values[1:-1]

    v_x_4 = np.stack(v_x_4, axis=0).astype(np.float32)
    v_y_4 = np.stack(v_y_4, axis=0).astype(np.float32)
    corr_4 = np.stack(corr_4, axis=0).astype(np.float32)
    s2n_4 = np.stack(s2n_4, axis=0).astype(np.float32)
    count_4 = np.stack(count_4, axis=0).astype(np.int16)
    n_valid_pairs_4 = np.stack(n_valid_pairs_4, axis=0).astype(np.int16)
    err_4 = np.stack(err_4, axis=0).astype(np.float32)
    match_dist_4 = np.stack(match_dist_4, axis=0).astype(np.float32)

    return xr.Dataset(
        {
            "s2n": (["time", "y", "x"], s2n_4),
            "corr": (["time", "y", "x"], corr_4),
            "v_x": (["time", "y", "x"], v_x_4),
            "v_y": (["time", "y", "x"], v_y_4),
            "count": (["time", "y", "x"], count_4),
            "n_valid_pairs": (["time", "y", "x"], n_valid_pairs_4),
            "err": (["time", "y", "x"], err_4),
            "match_dist_px": (["time", "y", "x"], match_dist_4),
            "u": (["time", "y", "x"], v_x_4),
            "v": (["time", "y", "x"], v_y_4),
        },
        coords={"time": time, "y": ds_pairs.y.values, "x": ds_pairs.x.values},
    )


def _get_ptv_4frame_timestep(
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
    count_min,
    weights,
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
    pbar.set_description("Computing 4-frame PTV per chunk")

    ds_chunks = []
    for n in pbar:
        da = load_frame_chunk(frames_chunks[n], min_frames=N_FRAMES_GROUP)
        if len(da) < N_FRAMES_GROUP:
            frames_chunks[n] = None
            del da
            gc.collect()
            continue

        pair_time = da.time[1:]
        dt_chunk = dt.sel(time=pair_time)

        corr_min_eff = corr_min if apply_timestep_filter else -np.inf
        s2n_min_eff = s2n_min if apply_timestep_filter else -np.inf
        count_min_eff = count_min if apply_timestep_filter else 0.0

        ds_pairs = ptv._get_ptv_timestep_chunk(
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

        if ds_pairs.sizes.get("time", 0) >= 3:
            ds_fused = _fuse_pair_dataset(
                ds_pairs,
                weights=weights,
                count_min=count_min_eff,
                engine=engine,
                apply_timestep_filter=apply_timestep_filter,
                quality_count_min=quality_count_min,
                quality_err_max=quality_err_max,
                quality_match_dist_max=quality_match_dist_max,
            )
            ds_chunks.append(ds_fused)

        frames_chunks[n] = None
        del da, ds_pairs
        gc.collect()

    if len(ds_chunks) == 0:
        return xr.Dataset(coords={"time": [], "y": y, "x": x})

    return xr.concat(ds_chunks, dim="time")


def _get_ptv_4frame_mean(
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
    count_min,
    weights,
    quality_count_min=None,
    quality_err_max=None,
    quality_match_dist_max=None,
    *,
    roi_polygon=None,
    roi_inside=True,
    extra_mask_u8=None,
    klt_params=None,
    classic_params=None,
    corr_min=0.2,
    s2n_min=3.0,
    apply_timestep_filter=False,
):
    ds_t = _get_ptv_4frame_timestep(
        frames_chunks=frames_chunks,
        y=y,
        x=x,
        dt=dt,
        res_y=res_y,
        res_x=res_x,
        n_cols=n_cols,
        n_rows=n_rows,
        window_size=window_size,
        overlap=overlap,
        search_area_size=search_area_size,
        engine=engine,
        count_min=0.0,
        weights=weights,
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

    if ds_t.sizes.get("time", 0) == 0:
        return xr.Dataset(coords={"time": [], "y": y, "x": x})

    vx = ds_t["v_x"].values.astype(np.float64)
    vy = ds_t["v_y"].values.astype(np.float64)
    co = ds_t["corr"].values.astype(np.float64)
    sn = ds_t["s2n"].values.astype(np.float64)
    cnt = ds_t["count"].values.astype(np.float64)

    valid = (co > 0.0) & np.isfinite(vx) & np.isfinite(vy)
    n_valid = np.sum(valid.astype(np.int32), axis=0)
    n_total = vx.shape[0]

    with np.errstate(invalid="ignore", divide="ignore"):
        vx_m = (np.sum(np.where(valid, vx, 0.0), axis=0) / np.maximum(n_valid, 1)).astype(np.float32)
        vy_m = (np.sum(np.where(valid, vy, 0.0), axis=0) / np.maximum(n_valid, 1)).astype(np.float32)
        co_m = (np.sum(np.where(valid, co, 0.0), axis=0) / np.maximum(n_valid, 1)).astype(np.float32)
        sn_m = (np.sum(np.where(valid, sn, 0.0), axis=0) / np.maximum(n_valid, 1)).astype(np.float32)

    cnt_m = np.mean(cnt, axis=0).astype(np.float32)

    if engine == "klt":
        err = ds_t["err"].values.astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            err_m = (np.sum(np.where(valid, err, 0.0), axis=0) / np.maximum(n_valid, 1)).astype(np.float32)
        md_m = np.full_like(err_m, np.nan, dtype=np.float32)
    else:
        md = ds_t["match_dist_px"].values.astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            md_m = (np.sum(np.where(valid, md, 0.0), axis=0) / np.maximum(n_valid, 1)).astype(np.float32)
        err_m = np.full_like(md_m, np.nan, dtype=np.float32)

    bad = n_valid < float(count_min) * float(max(n_total, 1))
    vx_m[bad] = np.nan
    vy_m[bad] = np.nan
    co_m[bad] = 0.0
    sn_m[bad] = 0.0
    err_m[bad] = np.nan
    md_m[bad] = np.nan

    time0 = ds_t.time.values[0:1]
    return xr.Dataset(
        {
            "s2n": (["time", "y", "x"], sn_m[None, ...]),
            "corr": (["time", "y", "x"], co_m[None, ...]),
            "v_x": (["time", "y", "x"], vx_m[None, ...]),
            "v_y": (["time", "y", "x"], vy_m[None, ...]),
            "count": (["time", "y", "x"], cnt_m[None, ...]),
            "err": (["time", "y", "x"], err_m[None, ...]),
            "match_dist_px": (["time", "y", "x"], md_m[None, ...]),
            "u": (["time", "y", "x"], vx_m[None, ...]),
            "v": (["time", "y", "x"], vy_m[None, ...]),
        },
        coords={"time": time0, "y": y, "x": x},
    )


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
    roi_polygon: Optional[Any] = None,
    roi_inside: bool = True,
    extra_mask_u8: Optional[np.ndarray] = None,
    klt_params: Optional[Union[ptv.KLTParams, Dict[str, Any]]] = None,
    classic_params: Optional[Union[ptv.ClassicParams, Dict[str, Any]]] = None,
    weights: Optional[Tuple[float, float, float]] = None,
    apply_timestep_filter: bool = False,
) -> xr.Dataset:
    """Compatibility alias for the four-frame PTV implementation."""
    return get_ptv_4frame(
        frames=frames,
        y=y,
        x=x,
        dt=dt,
        window_size=window_size,
        overlap=overlap,
        search_area_size=search_area_size,
        res_y=res_y,
        res_x=res_x,
        chunksize=chunksize,
        memory_factor=memory_factor,
        engine=engine,
        ensemble_corr=ensemble_corr,
        corr_min=corr_min,
        s2n_min=s2n_min,
        count_min=count_min,
        quality_count_min=quality_count_min,
        quality_err_max=quality_err_max,
        quality_match_dist_max=quality_match_dist_max,
        roi_polygon=roi_polygon,
        roi_inside=roi_inside,
        extra_mask_u8=extra_mask_u8,
        klt_params=klt_params,
        classic_params=classic_params,
        weights=weights,
        apply_timestep_filter=apply_timestep_filter,
    )


def get_ptv_4frame(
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
    roi_polygon: Optional[Any] = None,
    roi_inside: bool = True,
    extra_mask_u8: Optional[np.ndarray] = None,
    klt_params: Optional[Union[ptv.KLTParams, Dict[str, Any]]] = None,
    classic_params: Optional[Union[ptv.ClassicParams, Dict[str, Any]]] = None,
    weights: Optional[Tuple[float, float, float]] = None,
    apply_timestep_filter: bool = False,
) -> xr.Dataset:
    """Compute 4-frame PTV by fusing three consecutive pairwise PTV estimates."""
    if len(frames) < N_FRAMES_GROUP:
        raise ValueError("Need at least 4 frames for 4-frame PTV.")
    if engine not in VALID_ENGINES:
        raise ValueError(f"engine must be one of {VALID_ENGINES}, got {engine}")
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

    window_size = window.round_to_even(window_size)
    weights = _normalize_weights(weights, N_FRAMES_GROUP - 1)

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
        if chunksize <= 7:
            warnings.warn(
                CHUNK_SIZE_WARNING.format(avail_mem=avail_mem / 1e9, chunksize=chunksize),
                stacklevel=2,
            )
            chunksize = 8

    if chunksize < N_FRAMES_GROUP:
        chunks = int(np.ceil((len(frames)) / max(chunksize, 1)))
        raise OverflowError(CHUNK_SIZE_ERROR.format(chunks=chunks))

    frames_chunks, _ = _build_frame_chunks(frames, chunksize=chunksize, n_frames_group=N_FRAMES_GROUP)
    n_rows, n_cols = len(y), len(x)

    if ensemble_corr:
        ds = _get_ptv_4frame_mean(
            frames_chunks=frames_chunks,
            y=y,
            x=x,
            dt=dt,
            res_y=res_y,
            res_x=res_x,
            n_cols=n_cols,
            n_rows=n_rows,
            window_size=window_size,
            overlap=overlap,
            search_area_size=search_area_size,
            engine=engine,
            count_min=count_min,
            weights=weights,
            quality_count_min=quality_count_min,
            quality_err_max=quality_err_max,
            quality_match_dist_max=quality_match_dist_max,
            roi_polygon=roi_polygon,
            roi_inside=roi_inside,
            extra_mask_u8=extra_mask_u8,
            klt_params=klt_params,
            classic_params=classic_params,
            corr_min=corr_min,
            s2n_min=s2n_min,
            apply_timestep_filter=apply_timestep_filter,
        )
    else:
        ds = _get_ptv_4frame_timestep(
            frames_chunks=frames_chunks,
            y=y,
            x=x,
            dt=dt,
            res_y=res_y,
            res_x=res_x,
            n_cols=n_cols,
            n_rows=n_rows,
            window_size=window_size,
            overlap=overlap,
            search_area_size=search_area_size,
            engine=engine,
            count_min=count_min,
            weights=weights,
            quality_count_min=quality_count_min,
            quality_err_max=quality_err_max,
            quality_match_dist_max=quality_match_dist_max,
            roi_polygon=roi_polygon,
            roi_inside=roi_inside,
            extra_mask_u8=extra_mask_u8,
            klt_params=klt_params,
            classic_params=classic_params,
            corr_min=corr_min,
            s2n_min=s2n_min,
            apply_timestep_filter=apply_timestep_filter,
        )

    ds.attrs.update(
        ptv_n_frames_group=N_FRAMES_GROUP,
        ptv_temporal_method="4frame_weighted_pair_fusion",
        ptv_temporal_weights=tuple(float(v) for v in weights),
        ptv_engine=engine,
        ptv_timestep_filter_applied=bool(apply_timestep_filter and not ensemble_corr),
        ptv_output_schema="standard_v1",
    )
    if quality_count_min is not None:
        ds.attrs["ptv_quality_count_min"] = int(quality_count_min)
    if quality_err_max is not None:
        ds.attrs["ptv_quality_err_max"] = float(quality_err_max)
    if quality_match_dist_max is not None:
        ds.attrs["ptv_quality_match_dist_max"] = float(quality_match_dist_max)
    return ds
