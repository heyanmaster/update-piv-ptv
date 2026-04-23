
"""Four-frame PIV processing wrappers for FF-PIV.

Drop-in adaptation of the original 2-frame wrapper used by pyorc/ffpiv.
The public parameter style is kept as close as possible to the original:
- same core arguments
- same Dataset variable names: s2n, corr, v_x, v_y
- same `ensemble_corr` switch

Main change:
- PIV is computed on sliding groups of 4 frames
- within each 4-frame group, three consecutive pair-correlation maps are
  fused in correlation space with temporal weights

This is a practical multi-frame "sum/average of correlations" implementation,
not a full pyramid-correlation implementation.
"""

from __future__ import annotations

import gc
import warnings
from typing import Literal, Optional, Sequence, Tuple

import numpy as np
import xarray as xr
from ffpiv import cross_corr, u_v_displacement, window
from tqdm import tqdm

__all__ = ["get_ffpiv", "get_ffpiv_4frame"]

N_FRAMES_GROUP = 4
DEFAULT_WEIGHTS = (1.0, 2.0, 1.0)
VALID_ENGINES = ("numba", "numpy")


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

    For a group size of 4, neighbouring chunks must overlap by 3 frames to avoid
    losing 4-frame windows at chunk boundaries.
    """
    chunks = int(np.ceil(len(frames) / chunksize))
    overlap_frames = n_frames_group - 1
    frame_chunks = [
        frames[max(chunk * chunksize - overlap_frames, 0) : (chunk + 1) * chunksize]
        for chunk in range(chunks)
    ]
    frame_chunks = [fc for fc in frame_chunks if len(fc) >= n_frames_group]
    return frame_chunks, chunks


def _pair_metrics_from_corr(corr: np.ndarray):
    """Return corr_max and s2n for each pair/window."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        corr_max = np.nanmax(corr, axis=(-1, -2))
        s2n = corr_max / np.nanmean(corr, axis=(-1, -2))
    return corr_max, s2n


def _normalize_weights(weights: Optional[Sequence[float]], n: int) -> np.ndarray:
    if weights is None:
        weights = DEFAULT_WEIGHTS
    w = np.asarray(weights, dtype=np.float32)
    if w.ndim != 1 or len(w) != n:
        raise ValueError(f"`weights` must contain exactly {n} values for a {n+1}-frame fusion.")
    if np.any(w < 0):
        raise ValueError("`weights` must be non-negative.")
    s = float(w.sum())
    if s <= 0:
        raise ValueError("`weights` must sum to a positive value.")
    return w / s


def _as_seconds(values) -> np.ndarray:
    """Convert numeric or timedelta-like values to float seconds."""
    arr = np.asarray(values)
    if np.issubdtype(arr.dtype, np.timedelta64):
        return arr / np.timedelta64(1, "s")
    return arr.astype(np.float32, copy=False)


def _fuse_corr_4frame(
    corr_pairs: np.ndarray,
    corr_max_pairs: np.ndarray,
    s2n_pairs: np.ndarray,
    weights: np.ndarray,
    corr_min: Optional[float] = None,
    s2n_min: Optional[float] = None,
):
    """Fuse 3 consecutive pair-correlation maps into one 4-frame correlation map."""
    valid = np.ones_like(corr_max_pairs, dtype=bool)
    if corr_min is not None:
        valid &= np.isfinite(corr_max_pairs) & (corr_max_pairs >= corr_min)
    else:
        valid &= np.isfinite(corr_max_pairs)
    if s2n_min is not None:
        valid &= np.isfinite(s2n_pairs) & (s2n_pairs >= s2n_min)
    else:
        valid &= np.isfinite(s2n_pairs)

    w = weights[:, None].astype(np.float32)
    w_eff = np.where(valid, w, 0.0).astype(np.float32)
    wsum = w_eff.sum(axis=0)

    corr_weighted = corr_pairs * w_eff[:, :, None, None]
    corr_fused = np.sum(corr_weighted, axis=0)

    nonzero = wsum > 0
    corr_fused[nonzero] /= wsum[nonzero, None, None]
    corr_fused[~nonzero] = np.nan

    corr_fused_max, s2n_fused = _pair_metrics_from_corr(corr_fused)
    valid_count = np.sum(valid, axis=0).astype(np.int16)
    return corr_fused, corr_fused_max, s2n_fused, valid_count


def _stack_4frame_results(
    corr_seq: np.ndarray,
    weights: np.ndarray,
    corr_min: Optional[float],
    s2n_min: Optional[float],
):
    """Convert pairwise consecutive correlations to fused 4-frame correlations."""
    n_pairs = corr_seq.shape[0]
    if n_pairs < 3:
        raise ValueError("At least 4 frames are required to form one 4-frame PIV estimate.")

    corr_pair_max, s2n_pair = _pair_metrics_from_corr(corr_seq)

    corr4_list = []
    corr4_max_list = []
    s2n4_list = []
    count4_list = []

    for i in range(n_pairs - 2):
        corr_fused, corr_fused_max, s2n_fused, valid_count = _fuse_corr_4frame(
            corr_seq[i : i + 3],
            corr_pair_max[i : i + 3],
            s2n_pair[i : i + 3],
            weights=weights,
            corr_min=corr_min,
            s2n_min=s2n_min,
        )
        corr4_list.append(corr_fused)
        corr4_max_list.append(corr_fused_max)
        s2n4_list.append(s2n_fused)
        count4_list.append(valid_count)

    corr4 = np.stack(corr4_list, axis=0)
    corr4_max = np.stack(corr4_max_list, axis=0)
    s2n4 = np.stack(s2n4_list, axis=0)
    valid_count4 = np.stack(count4_list, axis=0)
    return corr4, corr4_max, s2n4, valid_count4


def get_ffpiv(
    frames: xr.DataArray,
    y: np.ndarray,
    x: np.ndarray,
    dt: np.ndarray,
    window_size: Tuple[int, int],
    overlap: Tuple[int, int],
    search_area_size: Tuple[int, int],
    res_y: float,
    res_x: float,
    chunksize: Optional[int] = None,
    memory_factor: float = 2,
    engine: Literal["numba", "numpy"] = "numba",
    ensemble_corr: bool = False,
    corr_min: float = 0.2,
    s2n_min: float = 3,
    count_min: float = 0.2,
    weights: Optional[Tuple[float, float, float]] = None,
    apply_timestep_filter: bool = False,
):
    """Compatibility alias for the four-frame implementation."""
    return get_ffpiv_4frame(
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
        weights=weights,
        apply_timestep_filter=apply_timestep_filter,
    )


def get_ffpiv_4frame(
    frames: xr.DataArray,
    y: np.ndarray,
    x: np.ndarray,
    dt: np.ndarray,
    window_size: Tuple[int, int],
    overlap: Tuple[int, int],
    search_area_size: Tuple[int, int],
    res_y: float,
    res_x: float,
    chunksize: Optional[int] = None,
    memory_factor: float = 2,
    engine: Literal["numba", "numpy"] = "numba",
    ensemble_corr: bool = False,
    corr_min: float = 0.2,
    s2n_min: float = 3,
    count_min: float = 0.2,
    weights: Optional[Tuple[float, float, float]] = None,
    apply_timestep_filter: bool = False,
):
    """Compute 4-frame PIV using FF-PIV-compatible correlation operators.

    Parameters
    ----------
    apply_timestep_filter : bool, optional
        If True, apply corr/s2n/count-based filtering in timestep mode
        (``ensemble_corr=False``). If False (default), timestep mode behaves
        like the 2-frame FF-PIV path by not masking vectors during compute.
    """
    if engine not in VALID_ENGINES:
        raise ValueError(f"Selected PIV engine {engine} does not exist. Valid engines: {VALID_ENGINES}.")

    n_frames_group = N_FRAMES_GROUP
    min_pairs_per_group = n_frames_group - 1
    weights = _normalize_weights(weights, min_pairs_per_group)

    chunk_size_error = (
        "Chunk size with selected nr of chunks ({chunks}) is below 4. "
        "For 4-frame PIV each chunk must contain at least 4 frames; preferably more."
    )
    chunk_size_warning = (
        "Memory availability is poor ({avail_mem} GB). Chunk size is automatically set to {chunksize} "
        "to avoid memory issues. For 4-frame PIV, values below ~8 frames reduce efficiency."
    )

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
        chunksize = int(np.ceil(len(frames) / chunks))
        if chunksize <= 7:
            warnings.warn(
                chunk_size_warning.format(avail_mem=avail_mem / 1e9, chunksize=chunksize),
                stacklevel=2,
            )
            chunksize = 8

    if chunksize < n_frames_group:
        est_chunks = max(1, int(np.ceil(len(frames) / chunksize)))
        raise OverflowError(chunk_size_error.format(chunks=est_chunks))

    frames_chunks, _ = _build_frame_chunks(frames, chunksize=chunksize, n_frames_group=n_frames_group)
    n_rows, n_cols = len(y), len(x)

    if ensemble_corr:
        ds = _get_ffpiv_4frame_mean(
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
            corr_min=corr_min,
            s2n_min=s2n_min,
            count_min=count_min,
            weights=weights,
        )
    else:
        ds = _get_ffpiv_4frame_timestep(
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
            corr_min=corr_min,
            s2n_min=s2n_min,
            count_min=count_min,
            weights=weights,
            apply_timestep_filter=apply_timestep_filter,
        )

    ds.attrs.update(
        piv_n_frames_group=n_frames_group,
        piv_temporal_method="4frame_soc",
        piv_temporal_weights=tuple(float(v) for v in weights),
        piv_engine=engine,
        piv_timestep_filter_applied=bool(apply_timestep_filter and not ensemble_corr),
    )
    return ds


def _get_ffpiv_4frame_timestep(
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
    weights,
    apply_timestep_filter,
):
    pbar = tqdm(range(len(frames_chunks)), position=0, leave=True)
    pbar.set_description("Computing 4-frame PIV per chunk")
    ds_piv_chunks = []

    for n in pbar:
        da = load_frame_chunk(frames_chunks[n], min_frames=N_FRAMES_GROUP)
        if len(da) < N_FRAMES_GROUP:
            frames_chunks[n] = None
            del da
            gc.collect()
            continue

        _, _, corr_seq = cross_corr(
            da.values,
            window_size=window_size,
            overlap=overlap,
            search_area_size=search_area_size,
            normalize=False,
            engine=engine,
            verbose=False,
        )

        corr_min_eff = corr_min if apply_timestep_filter else None
        s2n_min_eff = s2n_min if apply_timestep_filter else None
        corr4, corr4_max, s2n4, valid_count4 = _stack_4frame_results(
            corr_seq=corr_seq,
            weights=weights,
            corr_min=corr_min_eff,
            s2n_min=s2n_min_eff,
        )

        time = da.time[2:-1]
        dt_pairs = _as_seconds(dt.sel(time=da.time[1:]).values)
        dt4 = np.array(
            [np.average(dt_pairs[i : i + 3], weights=weights) for i in range(len(dt_pairs) - 2)],
            dtype=np.float32,
        )

        u, v = u_v_displacement(corr4, n_rows, n_cols, engine=engine)
        u = (u * res_x / np.expand_dims(dt4, (1, 2))).astype(np.float32)
        v = (v * res_y / np.expand_dims(dt4, (1, 2))).astype(np.float32)

        pair_count = valid_count4.reshape(-1, n_rows, n_cols).astype(np.int16)
        if apply_timestep_filter:
            min_valid_pairs = int(np.ceil(count_min * 3))
            mask = pair_count < min_valid_pairs
            u = np.where(mask, np.nan, u)
            v = np.where(mask, np.nan, v)
            corr4_max = np.where(mask, np.nan, corr4_max.reshape(-1, n_rows, n_cols)).astype(np.float32)
            s2n4 = np.where(mask, np.nan, s2n4.reshape(-1, n_rows, n_cols)).astype(np.float32)
        else:
            corr4_max = corr4_max.reshape(-1, n_rows, n_cols).astype(np.float32)
            s2n4 = s2n4.reshape(-1, n_rows, n_cols).astype(np.float32)

        ds = xr.Dataset(
            {
                "s2n": (["time", "y", "x"], s2n4),
                "corr": (["time", "y", "x"], corr4_max),
                "v_x": (["time", "y", "x"], u),
                "v_y": (["time", "y", "x"], v),
                "n_valid_pairs": (["time", "y", "x"], pair_count),
            },
            coords={"time": time, "y": y, "x": x},
        )
        ds_piv_chunks.append(ds)

        frames_chunks[n] = None
        del da
        gc.collect()

    if not ds_piv_chunks:
        raise ValueError("No valid 4-frame windows could be formed from the provided frames.")

    return xr.concat(ds_piv_chunks, dim="time")


def _get_ffpiv_4frame_mean(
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
    weights,
):
    pbar = tqdm(range(len(frames_chunks)), position=0, leave=True)
    pbar.set_description("Computing 4-frame ensemble PIV per chunk")

    corr_chunks = []
    s2n_chunks = []
    corr_sum = 0.0
    corr_count = 0.0
    first_time = None

    for n in pbar:
        da = load_frame_chunk(frames_chunks[n], min_frames=N_FRAMES_GROUP)
        if len(da) < N_FRAMES_GROUP:
            frames_chunks[n] = None
            del da
            gc.collect()
            continue

        if first_time is None:
            first_time = da.time[2:3]

        _, _, corr_seq = cross_corr(
            da.values,
            window_size=window_size,
            overlap=overlap,
            search_area_size=search_area_size,
            normalize=False,
            engine=engine,
            verbose=False,
        )
        corr4, corr4_max, s2n4, valid_count4 = _stack_4frame_results(
            corr_seq=corr_seq,
            weights=weights,
            corr_min=corr_min,
            s2n_min=s2n_min,
        )

        corr_sum += np.nansum(corr4, axis=0, keepdims=True)
        corr_count += np.sum(valid_count4 > 0, axis=0, keepdims=True)
        corr_chunks.append(corr4_max)
        s2n_chunks.append(s2n4)

        frames_chunks[n] = None
        del da
        gc.collect()

    if not corr_chunks:
        raise ValueError("No valid 4-frame windows could be formed from the provided frames.")

    s2n_concat = np.concatenate(s2n_chunks, axis=0)
    corr_max_concat = np.concatenate(corr_chunks, axis=0)
    n_estimates = corr_max_concat.shape[0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        corr_sum[corr_count < count_min * n_estimates] = np.nan
        corr_max_concat[:, corr_count.flatten() < count_min * n_estimates] = np.nan
        corr_mean = np.divide(corr_sum, corr_count[..., None, None])
        corr_max_mean = np.nanmean(corr_max_concat, axis=0).reshape(-1, n_rows, n_cols).astype(np.float32)
        s2n_mean = np.nanmean(s2n_concat, axis=0).reshape(-1, n_rows, n_cols).astype(np.float32)

    dt_pairs = _as_seconds(dt.values)
    dt4 = np.array(
        [np.average(dt_pairs[i : i + 3], weights=weights) for i in range(len(dt_pairs) - 2)],
        dtype=np.float32,
    )
    dt_av = float(np.nanmean(dt4))

    u, v = u_v_displacement(corr_mean, n_rows, n_cols, engine=engine)
    u = (u * res_x / dt_av).astype(np.float32)
    v = (v * res_y / dt_av).astype(np.float32)

    return xr.Dataset(
        {
            "s2n": (["time", "y", "x"], s2n_mean),
            "corr": (["time", "y", "x"], corr_max_mean),
            "v_x": (["time", "y", "x"], u),
            "v_y": (["time", "y", "x"], v),
        },
        coords={"time": first_time, "y": y, "x": x},
    )
