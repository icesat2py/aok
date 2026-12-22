from __future__ import annotations

import numpy as np
import pandas as pd

from aok.core.config import KdConfig
from aok.core.surface_processing import ALONG_TRACK_COLUMNS, SURFACE_HEIGHT_COLUMN

ATL24_SEABED_COLUMN = "ortho_h"
GEBCO_COLUMN = "gebco.value"


def histogram_quality_gate(
    photons: pd.DataFrame,
    surface_peaks: pd.DataFrame,
    config: KdConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return accepted photons and one quality diagnostic row per along-track bin."""
    required = {*ALONG_TRACK_COLUMNS, "orthometric_height_m"}
    missing = required.difference(photons.columns)
    if missing:
        msg = f"Histogram quality filtering requires: {sorted(missing)}"
        raise ValueError(msg)

    frame = photons.merge(
        surface_peaks[[*ALONG_TRACK_COLUMNS, SURFACE_HEIGHT_COLUMN, "surface_sigma_m"]],
        on=list(ALONG_TRACK_COLUMNS),
        how="left",
        validate="many_to_one",
    )
    frame["depth_below_surface_m"] = pd.to_numeric(
        frame[SURFACE_HEIGHT_COLUMN], errors="coerce"
    ) - pd.to_numeric(frame["orthometric_height_m"], errors="coerce")

    rows: list[dict[str, object]] = []
    for group_key, group in frame.groupby(
        list(ALONG_TRACK_COLUMNS), sort=False, observed=True
    ):
        key_tuple = group_key if isinstance(group_key, tuple) else (group_key,)
        key_map = dict(zip(ALONG_TRACK_COLUMNS, key_tuple, strict=True))
        depths = pd.to_numeric(group["depth_below_surface_m"], errors="coerce")
        valid = depths[np.isfinite(depths)].to_numpy(dtype=np.float64)
        valid = valid[valid >= 0.0]

        ref_mask = (valid >= config.histogram_quality_reference_min_m) & (
            valid <= config.histogram_quality_reference_max_m
        )
        target_mask = (valid >= config.histogram_quality_depth_min_m) & (
            valid <= config.histogram_quality_depth_max_m
        )
        ref_count = float(ref_mask.sum())
        target_count = float(target_mask.sum())
        ref_width = max(
            config.histogram_quality_reference_max_m
            - config.histogram_quality_reference_min_m,
            0.01,
        )
        target_width = max(
            config.histogram_quality_depth_max_m - config.histogram_quality_depth_min_m,
            0.01,
        )
        ratio = (
            (target_count / target_width) / (ref_count / ref_width)
            if ref_count > 0
            else 0.0
        )

        sigma = float(pd.to_numeric(group["surface_sigma_m"], errors="coerce").median())
        accepted = (
            ratio >= config.histogram_quality_min_ratio
            if config.histogram_quality_enabled
            else True
        )
        if np.isfinite(sigma) and sigma > config.surface_sigma_max_m:
            accepted = False
        reason = None
        if not accepted:
            reason = (
                "surface_sigma_exceeded"
                if np.isfinite(sigma) and sigma > config.surface_sigma_max_m
                else "low_histogram_quality"
            )
        rows.append(
            {
                **key_map,
                "hist_quality_ratio": float(ratio),
                "surface_sigma_m": sigma,
                "hist_quality_accepted": bool(accepted),
                "hist_quality_reason": reason,
            }
        )

    diagnostics = pd.DataFrame(rows)
    if diagnostics.empty:
        return photons.iloc[0:0], diagnostics
    accepted_keys = set(
        diagnostics.loc[diagnostics["hist_quality_accepted"]]
        .set_index(list(ALONG_TRACK_COLUMNS))
        .index
    )
    keep = frame.set_index(list(ALONG_TRACK_COLUMNS)).index.isin(accepted_keys)
    kept = frame.loc[keep].drop(
        columns=[SURFACE_HEIGHT_COLUMN, "surface_sigma_m", "depth_below_surface_m"]
    )
    return kept.reset_index(drop=True), diagnostics


def apply_seabed_filter(
    photons: pd.DataFrame,
    config: KdConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply ATL24/GEBCO seabed filtering and shallow-seabed bin rejection."""
    required = {*ALONG_TRACK_COLUMNS, "orthometric_height_m"}
    missing = required.difference(photons.columns)
    if missing:
        msg = f"Seabed filtering requires: {sorted(missing)}"
        raise ValueError(msg)

    frame = photons
    seabed = pd.Series(np.nan, index=frame.index, dtype=np.float64)

    if ATL24_SEABED_COLUMN in frame.columns:
        atl24 = pd.to_numeric(frame[ATL24_SEABED_COLUMN], errors="coerce")
        if "class_ph" in frame.columns:
            atl24 = atl24.mask(
                pd.to_numeric(frame["class_ph"], errors="coerce").ne(40), np.nan
            )
        if "low_confidence_flag" in frame.columns:
            atl24 = atl24.mask(
                pd.to_numeric(frame["low_confidence_flag"], errors="coerce").ne(0),
                np.nan,
            )
        seabed = atl24

    if GEBCO_COLUMN in frame.columns:
        gebco = pd.to_numeric(frame[GEBCO_COLUMN], errors="coerce")
        seabed = seabed.fillna(gebco.where(gebco <= 0.0))

    frame["seafloor_height_m"] = seabed
    frame["seabed_depth_m"] = -seabed
    if frame["seafloor_height_m"].notna().sum() == 0:
        msg = "Neither usable ATL24 bathymetry nor GEBCO seabed is available"
        raise ValueError(msg)

    frame = frame.loc[
        frame["orthometric_height_m"].gt(frame["seafloor_height_m"])
        | frame["seafloor_height_m"].isna()
    ]

    rows: list[dict[str, object]] = []
    for group_key, group in frame.groupby(
        list(ALONG_TRACK_COLUMNS), sort=False, observed=True
    ):
        key_tuple = group_key if isinstance(group_key, tuple) else (group_key,)
        key_map = dict(zip(ALONG_TRACK_COLUMNS, key_tuple, strict=True))
        depth = float(pd.to_numeric(group["seabed_depth_m"], errors="coerce").median())
        accepted = bool(np.isfinite(depth) and depth >= config.minimum_seabed_depth_m)
        rows.append(
            {
                **key_map,
                "seabed_depth_m": depth,
                "shallow_seabed_accepted": accepted,
                "seabed_reason": None if accepted else "shallow_seabed",
            }
        )

    diagnostics = pd.DataFrame(rows)
    if diagnostics.empty:
        return frame.iloc[0:0], diagnostics
    accepted_keys = set(
        diagnostics.loc[diagnostics["shallow_seabed_accepted"]]
        .set_index(list(ALONG_TRACK_COLUMNS))
        .index
    )
    keep = frame.set_index(list(ALONG_TRACK_COLUMNS)).index.isin(accepted_keys)
    return frame.loc[keep].reset_index(drop=True), diagnostics


def histogram_quality_gate_bins(
    photons: pd.DataFrame,
    bins_gdf: pd.DataFrame,
    surface_peaks: pd.DataFrame,
    config: KdConfig,
) -> pd.DataFrame:
    """Apply histogram quality gates by updating each bin's photon pointers."""
    peaks = surface_peaks.set_index(list(ALONG_TRACK_COLUMNS))[
        [SURFACE_HEIGHT_COLUMN, "surface_sigma_m"]
    ]
    result = bins_gdf

    for position, row in result.iterrows():
        key = tuple(row[column] for column in ALONG_TRACK_COLUMNS)
        indices = np.asarray(row["photon_indices"], dtype=np.intp)
        if key not in peaks.index or indices.size == 0:
            result.loc[position, "hist_quality_accepted"] = False
            result.loc[position, "histogram_quality_accepted"] = False
            result.loc[position, "hist_quality_reason"] = "insufficient_photons"
            result.loc[position, "photon_indices"] = np.empty(0, dtype=np.intp)
            continue

        surface_height, sigma = peaks.loc[key]
        heights = pd.to_numeric(
            photons.iloc[indices]["orthometric_height_m"], errors="coerce"
        ).to_numpy(dtype=np.float64)
        depths = float(surface_height) - heights
        depths = depths[np.isfinite(depths) & (depths >= 0.0)]

        ref_mask = (depths >= config.histogram_quality_reference_min_m) & (
            depths <= config.histogram_quality_reference_max_m
        )
        target_mask = (depths >= config.histogram_quality_depth_min_m) & (
            depths <= config.histogram_quality_depth_max_m
        )
        ref_count = float(ref_mask.sum())
        target_count = float(target_mask.sum())
        ref_width = max(
            config.histogram_quality_reference_max_m
            - config.histogram_quality_reference_min_m,
            0.01,
        )
        target_width = max(
            config.histogram_quality_depth_max_m - config.histogram_quality_depth_min_m,
            0.01,
        )
        ratio = (
            (target_count / target_width) / (ref_count / ref_width)
            if ref_count > 0
            else 0.0
        )

        accepted = (
            ratio >= config.histogram_quality_min_ratio
            if config.histogram_quality_enabled
            else True
        )
        sigma_value = float(sigma)
        if np.isfinite(sigma_value) and sigma_value > config.surface_sigma_max_m:
            accepted = False

        reason = None
        if not accepted:
            reason = (
                "surface_sigma_exceeded"
                if np.isfinite(sigma_value) and sigma_value > config.surface_sigma_max_m
                else "low_histogram_quality"
            )
        result.loc[position, "hist_quality_ratio"] = float(ratio)
        result.loc[position, "surface_sigma_m"] = sigma_value
        result.loc[position, "hist_quality_accepted"] = bool(accepted)
        result.loc[position, "histogram_quality_accepted"] = bool(accepted)
        result.loc[position, "hist_quality_reason"] = reason
        if not accepted:
            result.loc[position, "photon_indices"] = np.empty(0, dtype=np.intp)

    return result


def _filtered_atl24_seabed(frame: pd.DataFrame) -> pd.Series:
    seabed = pd.to_numeric(frame[ATL24_SEABED_COLUMN], errors="coerce")
    if "class_ph" in frame.columns:
        seabed = seabed.mask(
            pd.to_numeric(frame["class_ph"], errors="coerce").ne(40),
            np.nan,
        )
    if "low_confidence_flag" in frame.columns:
        seabed = seabed.mask(
            pd.to_numeric(frame["low_confidence_flag"], errors="coerce").ne(0),
            np.nan,
        )
    return seabed


def _usable_seabed_available(photons: pd.DataFrame) -> bool:
    if ATL24_SEABED_COLUMN in photons.columns:
        atl24 = _filtered_atl24_seabed(photons)
        if atl24.notna().any():
            return True

    if GEBCO_COLUMN in photons.columns:
        gebco = pd.to_numeric(photons[GEBCO_COLUMN], errors="coerce")
        if gebco.le(0.0).fillna(False).any():
            return True

    return False


def _bin_seabed(frame: pd.DataFrame) -> pd.Series:
    seabed = pd.Series(np.nan, index=frame.index, dtype=np.float64)
    if ATL24_SEABED_COLUMN in frame.columns:
        seabed = _filtered_atl24_seabed(frame)
    if GEBCO_COLUMN in frame.columns:
        gebco = pd.to_numeric(frame[GEBCO_COLUMN], errors="coerce")
        seabed = seabed.fillna(gebco.where(gebco <= 0.0))
    return seabed


def apply_seabed_filter_bins(
    photons: pd.DataFrame,
    bins_gdf: pd.DataFrame,
    config: KdConfig,
) -> pd.DataFrame:
    """Apply ATL24/GEBCO seabed filtering by bin, using photon pointers."""
    required = {*ALONG_TRACK_COLUMNS, "orthometric_height_m"}
    missing = required.difference(photons.columns)
    if missing:
        msg = f"Seabed filtering requires: {sorted(missing)}"
        raise ValueError(msg)

    if not _usable_seabed_available(photons):
        msg = "Neither usable ATL24 bathymetry nor GEBCO seabed is available"
        raise ValueError(msg)

    result = bins_gdf
    for position, row in result.iterrows():
        indices = np.asarray(row["photon_indices"], dtype=np.intp)
        if indices.size == 0:
            result.loc[position, "seabed_depth_m"] = np.nan
            result.loc[position, "shallow_seabed_accepted"] = False
            result.loc[position, "seabed_reason"] = "insufficient_photons"
            continue

        bin_photons = photons.iloc[indices]
        seabed = _bin_seabed(bin_photons)

        seabed_depth = seabed.median(skipna=True)
        depth_m = float(-seabed_depth) if pd.notna(seabed_depth) else float("nan")
        accepted = bool(
            np.isfinite(depth_m) and depth_m >= config.minimum_seabed_depth_m
        )

        result.loc[position, "seabed_depth_m"] = depth_m
        result.loc[position, "shallow_seabed_accepted"] = accepted
        result.loc[position, "seabed_reason"] = None if accepted else "shallow_seabed"

        if not accepted:
            result.loc[position, "photon_indices"] = np.empty(0, dtype=np.intp)
            continue

        heights = pd.to_numeric(
            bin_photons["orthometric_height_m"], errors="coerce"
        ).to_numpy(dtype=np.float64)
        seabed_heights = seabed.to_numpy(dtype=np.float64)
        keep = np.isfinite(seabed_heights) & (heights > seabed_heights)
        keep |= np.isnan(seabed_heights)
        result.loc[position, "photon_indices"] = indices[keep]

    return result
