# pyright: reportMissingImports=false
# pyright: reportMissingModuleSource=false
# pyright: reportMissingTypeStubs=false
from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from shapely.geometry import Polygon

# srcid identifies the source ATL03 granule; SlideRule exposes its mapping
# in the GeoDataFrame metadata at gdf.attrs["meta"]["srctbl"].
TRACK_COLUMNS = ("srcid", "gt", "spot")
MIN_CONVEX_HULL_POINTS = 3


def _single_sample(value: object) -> object:
    if isinstance(value, np.ndarray):
        return cast(object, value.reshape(-1)[0])
    if isinstance(value, (list, tuple)):
        return cast(Sequence[object], value)[0]
    return value


def geoidal_to_orthometric_ht(photons: pd.DataFrame) -> pd.DataFrame:
    """Add orthometric height in meters using the legacy geoid correction.

    Retains the legacy ``h_ph - geoid`` correction for SlideRule dataframe input.
    """
    missing = {"h_ph", "geoid"}.difference(photons.columns)
    if missing:
        msg = f"Photon height correction requires fields: {sorted(missing)}"
        raise ValueError(msg)

    height = pd.to_numeric(photons["h_ph"], errors="coerce")
    geoid = pd.to_numeric(photons["geoid"], errors="coerce")
    photons["orthometric_height_m"] = height - geoid
    return photons


def ht_to_pos_depth(
    photons: pd.DataFrame,
    height_column: str = "orthometric_height_m",
) -> pd.DataFrame:
    """Add positive-down depth in meters from the specified height column."""
    photons["depth_m"] = -pd.to_numeric(photons[height_column], errors="coerce")
    return photons


# AI - are the GEBCO values coming in with arrays of multiple values?
def normalize_gebco_samples(
    photons: pd.DataFrame,
    sample_column: str = "gebco.value",
) -> pd.DataFrame:
    """Convert SlideRule's single GEBCO sample per photon to scalar meters."""
    photons[sample_column] = pd.to_numeric(
        photons[sample_column].map(_single_sample), errors="coerce"
    )
    return photons


def filter_land_photons(
    photons: pd.DataFrame,
    land_mask_column: str = "gebco.value",
    *,
    bins_gdf: gpd.GeoDataFrame | None = None,
) -> pd.DataFrame:
    """Mark ocean photons with ``land_keep`` and, if supplied, shorten
    ``bins_gdf.photon_indices`` to exclude land photons.

    The source photon table is not copied or row-filtered.
    """
    keep = pd.to_numeric(photons[land_mask_column], errors="coerce").lt(0)
    photons["land_keep"] = keep.fillna(False).astype(bool)

    if bins_gdf is not None:
        keep_values = photons["land_keep"].to_numpy(dtype=bool)
        for position, photon_indices in enumerate(bins_gdf["photon_indices"]):
            indices = np.asarray(photon_indices, dtype=np.intp)
            bins_gdf.loc[position, "photon_indices"] = indices[keep_values[indices]]

    return photons


def assign_along_track_bins(photons: pd.DataFrame, xbin: float) -> pd.DataFrame:
    """Add fixed-width along-track bin indices and start distances in meters."""
    distance = pd.to_numeric(photons["x_atc"], errors="coerce")
    track_origin = distance.groupby(
        [photons[column] for column in TRACK_COLUMNS], sort=False
    ).transform("min")
    photons["along_track_bin_index"] = np.floor(
        (distance - track_origin) / xbin
    ).astype("Int64")
    photons["along_track_bin_start_m"] = (
        track_origin + photons["along_track_bin_index"] * xbin
    )
    return photons


def legacy_lat_height_convex_hull(
    photons: pd.DataFrame,
) -> tuple[object | None, float, np.ndarray]:
    """Compute the legacy latitude/photon-height convex hull for one bin."""
    if isinstance(photons, gpd.GeoDataFrame):
        latitude = photons.geometry.y.to_numpy(dtype=np.float64)
    elif "lat" in photons.columns:
        latitude = pd.to_numeric(photons["lat"], errors="coerce").to_numpy(
            dtype=np.float64
        )
    elif "latitude" in photons.columns:
        latitude = pd.to_numeric(photons["latitude"], errors="coerce").to_numpy(
            dtype=np.float64
        )
    else:
        latitude = np.full(len(photons), np.nan, dtype=np.float64)

    if "orthometric_height_m" in photons.columns:
        height = pd.to_numeric(
            photons["orthometric_height_m"], errors="coerce"
        ).to_numpy(dtype=np.float64)
    elif "photon_height" in photons.columns:
        height = pd.to_numeric(photons["photon_height"], errors="coerce").to_numpy(
            dtype=np.float64
        )
    else:
        height = np.full(len(photons), np.nan, dtype=np.float64)

    valid = np.isfinite(latitude) & np.isfinite(height)
    latitude_valid = np.asarray(latitude[valid], dtype=np.float64)
    height_valid = np.asarray(height[valid], dtype=np.float64)
    points = np.asarray(
        (latitude_valid, height_valid),
        dtype=np.float64,
    ).T

    hull_points = np.empty((0, 2), dtype=np.float64)
    hull_area = float("nan")
    geometry = None
    if len(points) >= MIN_CONVEX_HULL_POINTS:
        try:
            hull = ConvexHull(points)
            hull_points = points[hull.vertices]
            hull_area = float(hull.volume)
            if len(hull_points) >= MIN_CONVEX_HULL_POINTS:
                geometry = Polygon(hull_points)
        except (ValueError, RuntimeError):
            pass

    return geometry, hull_area, hull_points


def group_photons_into_along_track_bins(
    photons: pd.DataFrame,
) -> gpd.GeoDataFrame:
    """Create one row per source granule, beam, spot, and along-track bin.

    ``srcid`` identifies the source ATL03 granule, while ``gt`` and ``spot``
    identify the beam. ``along_track_bin_index`` identifies the fixed-width
    bin within that source/beam/spot track. ``photon_indices`` links a row back
    to the exact positions in ``photons``; it is the direct bin-to-photon reference.
    """
    bin_columns = [
        *TRACK_COLUMNS,
        "along_track_bin_index",
        "along_track_bin_start_m",
    ]
    rows: list[dict[str, object]] = []

    grouped = photons.groupby(bin_columns, observed=True, sort=False)
    for group_key, photon_row_indices in grouped.indices.items():
        bin_key: tuple[object, ...]
        if isinstance(group_key, tuple):
            bin_key = cast(tuple[object, ...], group_key)
        else:
            bin_key = (group_key,)

        bin_photons = photons.iloc[photon_row_indices]
        geometry, hull_area, hull_points = legacy_lat_height_convex_hull(bin_photons)

        rows.append(
            {
                **dict(zip(bin_columns, bin_key, strict=True)),
                "photon_indices": np.asarray(photon_row_indices, dtype=np.intp),
                "convex_hull_area": hull_area,
                "convex_hull_points": hull_points,
                "geometry": geometry,
            }
        )

    return gpd.GeoDataFrame(rows, geometry="geometry", crs=None)


def histogram_bin_photon_count(
    photons: pd.DataFrame,
    along_track_bins: pd.DataFrame,
    value_column: str,
    bin_edges: Sequence[float],
) -> pd.DataFrame:
    """Build a histogram for each along-track bin from photon values.

    Histogram binning is computed here, not stored as per-photon bin indices.
    ``value_column`` and ``bin_edges`` can vary between calls, while the
    along-track grouping is reused.
    This provides the count grouping used by the modular surface stages.
    """
    bin_columns = [
        *TRACK_COLUMNS,
        "along_track_bin_index",
        "along_track_bin_start_m",
    ]
    photon_values = pd.to_numeric(photons[value_column], errors="coerce").to_numpy(
        dtype=np.float64
    )
    bin_edges_array = np.asarray(bin_edges, dtype=np.float64)
    histogram_rows: list[dict[str, object]] = []
    for _position, row in along_track_bins.iterrows():
        bin_key = tuple(row[column] for column in bin_columns)
        photon_row_indices = np.asarray(row["photon_indices"], dtype=np.intp)
        values = photon_values[photon_row_indices]
        values = values[np.isfinite(values)]
        bin_indices = pd.Series(
            pd.cut(
                pd.Series(values),
                bins=bin_edges_array.tolist(),
                labels=False,
                right=False,
            )
        )
        bin_indices = bin_indices.mask(
            values == bin_edges_array[-1],
            len(bin_edges_array) - 2,
        )
        counts = (
            bin_indices.value_counts(sort=False)
            .reindex(range(len(bin_edges_array) - 1), fill_value=0)
            .to_numpy(dtype=np.int64)
        )
        histogram_rows.append(
            {
                **dict(zip(bin_columns, bin_key, strict=True)),
                "histogram_value_column": value_column,
                "histogram_bin_edges": bin_edges_array,
                "photon_counts_by_bin": counts,
            }
        )

    return pd.DataFrame(histogram_rows)
