from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aok.core.bathymetry import (
    apply_seabed_filter,
    apply_seabed_filter_bins,
    histogram_quality_gate,
)
from aok.core.calculate_kdph import CalculateKdph
from aok.core.config import KdConfig
from aok.core.surface_processing import SURFACE_HEIGHT_COLUMN, SURFACE_SIGMA_COLUMN


def track_row(count: int = 40) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "srcid": [1] * count,
            "gt": [10] * count,
            "spot": [1] * count,
            "along_track_bin_index": [0] * count,
        }
    )


def test_histogram_quality_gate_rejects_low_ratio_and_large_sigma() -> None:
    photons = track_row()
    photons["orthometric_height_m"] = np.r_[
        np.linspace(-0.5, -0.9, 20), np.linspace(-6.0, -7.0, 20)
    ]
    peaks = pd.DataFrame(
        {
            "srcid": [1],
            "gt": [10],
            "spot": [1],
            "along_track_bin_index": [0],
            SURFACE_HEIGHT_COLUMN: [0.0],
            SURFACE_SIGMA_COLUMN: [0.5],
        }
    )

    kept, diagnostics = histogram_quality_gate(
        photons, peaks, KdConfig(histogram_quality_enabled=True)
    )

    assert kept.empty
    assert diagnostics.iloc[0]["hist_quality_reason"] == "surface_sigma_exceeded"


def test_seabed_filter_rejects_shallow_bin_and_removes_below_floor() -> None:
    photons = track_row(3)
    photons["orthometric_height_m"] = [-1.0, -3.0, -8.0]
    photons["ortho_h"] = [-4.0, -4.0, -4.0]

    kept, diagnostics = apply_seabed_filter(
        photons, KdConfig(minimum_seabed_depth_m=5.0)
    )

    assert kept.empty
    assert diagnostics.iloc[0]["seabed_reason"] == "shallow_seabed"


def test_apply_seabed_filter_bins_rejects_missing_seabed_sources() -> None:
    photons = track_row(3)
    photons["orthometric_height_m"] = [-1.0, -3.0, -8.0]
    bins = pd.DataFrame({"photon_indices": [np.arange(3, dtype=np.intp)]})

    with pytest.raises(ValueError, match="Neither usable ATL24 bathymetry"):
        apply_seabed_filter_bins(photons, bins, KdConfig())


def test_decay_zone_and_breakpoint_fit_returns_statistics() -> None:
    depths = np.arange(0.25, 10.25, 0.25)
    counts = np.rint(100 * np.exp(-0.25 * depths)).astype(int)
    histogram = pd.DataFrame({"zdepth": depths, "photon_counts": counts})

    analysis = CalculateKdph(
        KdConfig(
            minimum_column_photons=30,
            minimum_decay_zone_bins=8,
            minimum_breakpoint_depth_m=2.0,
            minimum_decay_range_m=2.0,
            minimum_kd=0.01,
            maximum_kd=2.0,
        )
    )
    decay = analysis.find_decay_zone(histogram)
    result = analysis.find_breakpoint(histogram)

    assert len(decay) == len(histogram)
    assert np.isfinite(result["kd"])
    assert float(result["kd"]) > 0.2
    assert np.isfinite(result["r_squared"])


def test_seabed_filter_accepts_depth_at_configured_minimum() -> None:
    photons = track_row(1)
    photons["orthometric_height_m"] = [-4.0]
    photons["ortho_h"] = [-5.0]

    kept, diagnostics = apply_seabed_filter(
        photons,
        KdConfig(minimum_seabed_depth_m=5.0),
    )

    assert len(kept) == 1
    assert diagnostics.iloc[0]["shallow_seabed_accepted"]


def test_fit_bins_handles_one_retained_photon() -> None:
    photons = track_row(1)
    photons["orthometric_height_m"] = np.float32(-2.0)
    peaks = pd.DataFrame(
        {
            "srcid": [1],
            "gt": [10],
            "spot": [1],
            "along_track_bin_index": [0],
            "surface_height_m": [0.0],
        }
    )
    bins = pd.DataFrame({"photon_indices": [np.array([0], dtype=np.intp)]})
    bins = bins.assign(srcid=1, gt=10, spot=1, along_track_bin_index=0)

    result = CalculateKdph(KdConfig()).fit_bins(photons, peaks, bins_gdf=bins)

    assert len(result) == 1
    assert "kd" in result.columns


def test_fit_bins_is_one_result_per_along_track_bin() -> None:
    photons = track_row(100)
    photons["orthometric_height_m"] = 0.0 - np.linspace(0.25, 10.0, 100)
    peaks = pd.DataFrame(
        {
            "srcid": [1],
            "gt": [10],
            "spot": [1],
            "along_track_bin_index": [0],
            SURFACE_HEIGHT_COLUMN: [0.0],
            SURFACE_SIGMA_COLUMN: [0.2],
        }
    )

    analysis = CalculateKdph(
        KdConfig(
            minimum_column_photons=30,
            minimum_decay_zone_bins=8,
            minimum_breakpoint_depth_m=2.0,
            minimum_decay_range_m=2.0,
        )
    )
    fitted = analysis.fit_bins(photons, peaks)

    assert len(fitted) == 1
    assert "reason" in fitted.columns


def test_fit_bins_rejects_fewer_than_minimum_column_photons() -> None:
    photons = track_row(29)
    photons["orthometric_height_m"] = 0.0 - np.linspace(0.25, 10.0, 29)
    peaks = pd.DataFrame(
        {
            "srcid": [1],
            "gt": [10],
            "spot": [1],
            "along_track_bin_index": [0],
            SURFACE_HEIGHT_COLUMN: [0.0],
            SURFACE_SIGMA_COLUMN: [0.2],
        }
    )

    fitted = CalculateKdph(
        KdConfig(minimum_column_photons=30, minimum_decay_zone_bins=8)
    ).fit_bins(photons, peaks)

    assert fitted.iloc[0]["reason"] == "insufficient_photons"


def test_find_breakpoint_rejects_too_few_decay_bins() -> None:
    histogram = pd.DataFrame(
        {
            "zdepth": np.arange(1.0, 8.0, 1.0),
            "photon_counts": [100, 80, 60, 40, 20, 10, 5],
        }
    )

    result = CalculateKdph(
        KdConfig(minimum_column_photons=30, minimum_decay_zone_bins=8)
    ).find_breakpoint(histogram)

    assert result["reason"] == "too_few_decay_bins"


def test_find_breakpoint_rejects_no_photons_in_decay_bins() -> None:
    histogram = pd.DataFrame(
        {
            "zdepth": np.arange(1.0, 10.0, 1.0),
            "photon_counts": [10, 10, 10, 1, 1, 1, 1, 1, 1],
        }
    )

    result = CalculateKdph(
        KdConfig(
            minimum_column_photons=30,
            minimum_photons_per_decay_bin=2,
            minimum_decay_zone_bins=8,
        )
    ).find_breakpoint(histogram)

    assert result["reason"] in {"insufficient_photons", "too_few_decay_bins"}


def test_find_breakpoint_rejects_breakpoint_shallower_than_minimum() -> None:
    histogram = pd.DataFrame(
        {
            "zdepth": np.arange(0.25, 10.25, 0.25),
            "photon_counts": np.rint(
                100 * np.exp(-0.25 * np.arange(0.25, 10.25, 0.25))
            ).astype(int),
        }
    )

    result = CalculateKdph(
        KdConfig(
            minimum_column_photons=30,
            minimum_decay_zone_bins=8,
            minimum_breakpoint_depth_m=12.0,
            minimum_decay_range_m=2.0,
        )
    ).find_breakpoint(histogram)

    assert result["reason"] == "no_breakpoint_found"
