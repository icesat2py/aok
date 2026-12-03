from __future__ import annotations

from datetime import datetime
from pathlib import Path

from pydantic import ValidationError
import pytest

from aok.core.config import KdConfig, check_config_values, get_args


def test_get_args_loads_active_source_and_quality_contract() -> None:
    config = get_args()

    assert config.beam_strength == "strong"
    assert config.temporal == [datetime(2025, 8, 21), datetime(2025, 8, 22)]
    assert config.surface_sigma_max_m == 0.43
    assert config.minimum_photons_per_decay_bin == 2
    assert config.minimum_column_photons == 30
    assert config.minimum_breakpoint_depth_m == 5.0
    assert config.minimum_decay_zone_bins == 8
    assert isinstance(config.output_path, Path)


def test_kd_config_rejects_unknown_beam_strength() -> None:
    with pytest.raises(ValidationError):
        KdConfig(beam_strength="weak_only")


def test_kd_config_rejects_unknown_settings() -> None:
    with pytest.raises(ValidationError):
        KdConfig(unknown_setting=True)


def test_get_args_rejects_unknown_yaml_keys(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("unexpected_setting: true\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown config keys: unexpected_setting"):
        get_args(config_path)


def test_kd_config_rejects_missing_required_source_settings(tmp_path: Path) -> None:
    config = KdConfig()

    assert config.spatial
    assert config.temporal


def test_config_rejects_invalid_histogram_and_kd_bounds() -> None:
    with pytest.raises(ValueError, match="histogram_quality_depth_max_m"):
        check_config_values(
            KdConfig(
                histogram_quality_depth_min_m=7.0, histogram_quality_depth_max_m=6.0
            )
        )

    with pytest.raises(ValueError, match="maximum_kd"):
        check_config_values(KdConfig(minimum_kd=2.0, maximum_kd=1.0))


def test_check_config_values_requires_four_ordered_spatial_bounds() -> None:
    config = KdConfig(spatial=[-150.0, 60.0, -151.0, 61.0])

    with pytest.raises(ValueError, match="west < east"):
        check_config_values(config)
