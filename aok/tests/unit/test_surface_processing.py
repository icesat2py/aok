from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

from aok.core.config import KdConfig
from aok.core.photon_processing import (
    assign_along_track_bins,
    build_along_track_bin_gdf,
    filter_land_photons,
)
from aok.core.surface_processing import (
    SURFACE_HEIGHT_COLUMN,
    SURFACE_SIGMA_COLUMN,
    apply_refraction_correction,
    calculate_depth_below_surface,
    fit_surface_peaks,
    remove_surface_and_wave_photons,
)


def make_surface_peaks() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "srcid": [1],
            "gt": [10],
            "spot": [1],
            "along_track_bin_index": [0],
            SURFACE_HEIGHT_COLUMN: [0.0],
            SURFACE_SIGMA_COLUMN: [0.2],
        }
    )


def test_bin_grouping_uses_pointer_arrays_without_nested_frames() -> None:
    photons = gpd.GeoDataFrame(
        {
            "srcid": [1, 1, 1, 1],
            "gt": [10, 10, 10, 10],
            "spot": [1, 1, 1, 1],
            "x_atc": [0.0, 10.0, 510.0, 520.0],
            "orthometric_height_m": [-1.0, -2.0, -1.0, -3.0],
        },
        geometry=gpd.points_from_xy([0.0, 10.0, 510.0, 520.0], [61.0] * 4),
        crs="EPSG:4326",
    )

    photons["on_land"] = [False, False, True, False]
    photons = assign_along_track_bins(photons, 500.0)
    bins = build_along_track_bin_gdf(photons)

    assert "photon_indices" in bins.columns
    assert "bin_center_lon" in bins.columns
    assert "bin_center_lat" in bins.columns
    assert "geometry" in bins.columns
    assert "photons" not in bins.columns
    assert len(bins) == 2
    assert all(isinstance(indices, np.ndarray) for indices in bins["photon_indices"])
    assert len(photons) == 4
    assert any(0 in indices for indices in bins["photon_indices"])
    assert all(2 not in indices for indices in bins["photon_indices"])


def test_filter_land_photons_marks_negative_depth_as_on_land() -> None:
    photons = gpd.GeoDataFrame(
        {
            "gebco.value": [-12.5, 0.0, 1.0, np.nan],
        }
    )
    bins = gpd.GeoDataFrame({"photon_indices": [np.arange(4, dtype=np.intp)]})

    filter_land_photons(photons, bins_gdf=bins)

    assert photons["on_land"].tolist() == [True, False, False, False]
    np.testing.assert_array_equal(bins.loc[0, "photon_indices"], [1, 2, 3])


def test_filter_land_photons_uses_atl24_then_gebco_fallback() -> None:
    photons = gpd.GeoDataFrame(
        {
            "ortho_h": [-5.0, 1.0, np.nan, np.nan],
            "gebco.value": [-12.0, -12.0, -12.0, 12.0],
            "class_ph": [40, 40, 40, 40],
            "low_confidence_flag": [0, 0, 0, 0],
        }
    )

    filter_land_photons(photons)

    assert photons["on_land"].tolist() == [False, True, True, False]


def test_filter_land_photons_without_land_source_marks_no_land() -> None:
    photons = gpd.GeoDataFrame({"time_ns": [1, 2]})

    filter_land_photons(photons)

    assert photons["on_land"].tolist() == [False, False]


def test_fit_surface_peaks_returns_height_and_sigma() -> None:
    rng = np.random.default_rng(42)
    heights = rng.normal(loc=0.0, scale=0.2, size=200)
    photons = pd.DataFrame(
        {
            "srcid": [1] * 200,
            "gt": [10] * 200,
            "spot": [1] * 200,
            "orthometric_height_m": heights,
            "along_track_bin_index": [0] * 200,
        }
    )
    along_track_bins = pd.DataFrame(
        {
            "srcid": [1],
            "gt": [10],
            "spot": [1],
            "along_track_bin_index": [0],
            "photon_indices": [np.arange(200, dtype=np.intp)],
        }
    )

    peaks = fit_surface_peaks(photons, along_track_bins)

    assert len(peaks) == 1
    assert abs(peaks.loc[0, SURFACE_HEIGHT_COLUMN]) < 0.1
    assert peaks.loc[0, SURFACE_SIGMA_COLUMN] > 0.0


def test_depth_and_surface_wave_trim_are_separate_steps() -> None:
    photons = pd.DataFrame(
        {
            "srcid": [1, 1, 1],
            "gt": [10, 10, 10],
            "spot": [1, 1, 1],
            "along_track_bin_index": [0, 0, 0],
            "orthometric_height_m": [0.5, -0.5, -2.0],
        }
    )

    with_depth = calculate_depth_below_surface(photons, make_surface_peaks())
    assert next(iter(with_depth["depth_below_surface_m"])) == -0.5

    filtered = remove_surface_and_wave_photons(
        with_depth,
        make_surface_peaks(),
        KdConfig(),
    )
    assert len(filtered) == 3
    assert filtered["surface_wave_keep"].sum() == 1
    assert bool(filtered.loc[2, "surface_wave_keep"])


def test_surface_wave_filter_updates_bin_pointers_without_copying_photons() -> None:
    photons = gpd.GeoDataFrame(
        {
            "srcid": [1, 1, 1],
            "gt": [10, 10, 10],
            "spot": [1, 1, 1],
            "along_track_bin_index": [0, 0, 0],
            "orthometric_height_m": [0.5, -0.5, -2.0],
        }
    )
    original_indices = photons.index.copy()
    bins = gpd.GeoDataFrame({"photon_indices": [np.arange(3, dtype=np.intp)]})
    bins = bins.assign(
        srcid=1,
        gt=10,
        spot=1,
        along_track_bin_index=0,
    )

    result_bins = remove_surface_and_wave_photons(
        photons,
        make_surface_peaks(),
        KdConfig(),
        bins_gdf=bins,
    )

    assert len(photons) == 3
    assert photons.index.equals(original_indices)
    assert photons["surface_wave_keep"].sum() == 1
    np.testing.assert_array_equal(result_bins.loc[0, "photon_indices"], [2])


def test_refraction_correction_preserves_pre_refraction_height() -> None:
    photons = pd.DataFrame(
        {
            "srcid": [1],
            "gt": [10],
            "spot": [1],
            "along_track_bin_index": [0],
            "orthometric_height_m": [-1.0],
            "ref_elev": [np.deg2rad(20.0)],
            "ref_azimuth": [0.0],
            "reference_photon_lon": [0.0],
            "reference_photon_lat": [0.0],
        }
    )

    corrected = apply_refraction_correction(
        photons,
        make_surface_peaks(),
        KdConfig(refraction_enabled=True),
    )

    assert corrected.loc[0, "orthometric_height_m_pre_refraction"] == -1.0
    assert np.isfinite(corrected.loc[0, "orthometric_height_m"])
