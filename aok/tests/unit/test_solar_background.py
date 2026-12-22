from __future__ import annotations

import pandas as pd
import pytest

from aok.core.config import KdConfig
from aok.core.solar_background import (
    estimate_solar_background,
    filter_solar_background_photons,
)


def test_solar_background_filter_reuses_confidence_exception() -> None:
    elevations = [10.0 + index * 0.1 for index in range(12)]
    photons = pd.DataFrame(
        {
            "solar_elevation": elevations,
            "background_rate": [100.0] * 12,
            "atl03_cnf": [0] * 12,
        }
    )
    photons.loc[10, "background_rate"] = 300.0
    photons.loc[11, "background_rate"] = 300.0
    photons.loc[11, "atl03_cnf"] = 4

    estimated = estimate_solar_background(
        photons,
        median_window_deg=10.0,
    )
    filtered = filter_solar_background_photons(
        estimated,
        KdConfig(),
    )

    assert len(filtered) == 12
    assert filtered["solar_background_keep"].sum() == 11
    assert not bool(filtered.loc[10, "solar_background_keep"])
    assert 11 in filtered.index


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("solar_elev_threshold", -1.0, "greater than or equal to 0"),
        ("solar_bg_median_window_deg", 0.0, "greater than 0"),
        ("solar_bg_noise_multiplier", 0.0, "greater than 0"),
        ("solar_bg_min_signal_conf", -1, "greater than or equal to 0"),
    ],
)
def test_solar_background_config_rejects_invalid_thresholds(
    field: str,
    value: float,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        KdConfig.model_validate({field: value})
