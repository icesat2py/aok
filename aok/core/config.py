from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
import yaml

TEMPORAL_RANGE_LENGTH = 2
PLACEHOLDER_DATE = datetime(2000, 1, 1)
SPATIAL_BOUNDS_ERROR = "spatial bounds cannot be the zeroed default extent"
SPATIAL_BOUNDS_LENGTH = 4
SPATIAL_BOUNDS_LENGTH_ERROR = "spatial must contain west, south, east, north"
SPATIAL_WEST_EAST_ERROR = "spatial west < east"
SPATIAL_SOUTH_NORTH_ERROR = "spatial south < north"
TEMPORAL_BOUNDS_ERROR = "temporal bounds cannot be the placeholder date range"
HORIZONTAL_RES_ERROR = "horizontal_res must be positive"
VERTICAL_RES_ERROR = "vertical_res must be positive"
SOLAR_ELEVATION_ERROR = "solar_elev_threshold must be at least 0 degrees"
SOLAR_WINDOW_ERROR = "solar_bg_median_window_deg must be positive"
SOLAR_MULTIPLIER_ERROR = "solar_bg_noise_multiplier must be positive"
SOLAR_CONFIDENCE_ERROR = "solar_bg_min_signal_conf must be at least 0"
HISTOGRAM_DEPTH_ERROR = "histogram_quality_depth_max_m must exceed depth_min_m"
HISTOGRAM_REFERENCE_ERROR = (
    "histogram_quality_reference_max_m must exceed reference_min_m"
)
MAXIMUM_KD_ERROR = "maximum_kd must exceed minimum_kd"


def normalize_temporal(value: str | date | datetime) -> datetime:
    """Normalize a date or ISO timestamp to a datetime object."""
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime.combine(value, datetime.min.time())

    iso_value = str(value).strip()
    if iso_value.endswith("Z"):
        iso_value = f"{iso_value[:-1]}+00:00"
    return datetime.fromisoformat(iso_value)


class KdConfig(BaseModel):
    """Validated configuration for the AOK Kd pipeline.

    This keeps the YAML file as the canonical run contract while ensuring the
    library API and CLI entrypoint use the same validated schema.
    """

    model_config = ConfigDict(validate_assignment=True, extra="ignore")

    workspace_path: str | Path | None = Field(default=None)
    beam_strength: Literal["strong", "weak", "all"] = Field(default="strong")
    output_path: str | Path = Field(default="./results/")
    horizontal_res: int = Field(default=500)
    vertical_res: float = Field(default=0.25)
    subsurface_thresh: float | None = Field(default=1.0)
    ignore_subsurface_height_thres: float | None = Field(default=-6.0)
    solar_bg_filter: bool = Field(default=True)
    solar_elev_threshold: float = Field(default=6.0, ge=0.0)
    solar_bg_median_window_deg: float = Field(default=10.0, gt=0.0)
    solar_bg_noise_multiplier: float = Field(default=1.5, gt=0.0)
    solar_bg_min_signal_conf: int = Field(default=2, ge=0)
    surface_sigma_max_m: float = Field(default=0.43, gt=0.0)
    refraction_enabled: bool = Field(default=False)
    refraction_water_temp_c: float = Field(default=20.0)
    refraction_wavelength_nm: float = Field(default=532.0, gt=0.0)
    post_refraction_refit_enabled: bool = Field(default=False)
    surface_wave_trim_min_m: float = Field(default=1.0, gt=0.0)
    histogram_quality_enabled: bool = Field(default=False)
    histogram_quality_min_ratio: float = Field(default=0.05, ge=0.0)
    histogram_quality_depth_min_m: float = Field(default=6.0, ge=0.0)
    histogram_quality_depth_max_m: float = Field(default=7.0, gt=0.0)
    histogram_quality_reference_min_m: float = Field(default=0.0, ge=0.0)
    histogram_quality_reference_max_m: float = Field(default=1.0, gt=0.0)
    minimum_photons_per_decay_bin: int = Field(default=2, ge=1)
    minimum_column_photons: int = Field(default=30, ge=1)
    minimum_breakpoint_depth_m: float = Field(default=5.0, ge=0.0)
    minimum_decay_zone_bins: int = Field(default=8, ge=1)
    minimum_decay_range_m: float = Field(default=5.0, ge=0.0)
    minimum_seabed_depth_m: float = Field(default=5.0, ge=0.0)
    atl24_match_tolerance_m: float = Field(default=100.0, gt=0.0)
    minimum_kd: float = Field(default=0.01, gt=0.0)
    maximum_kd: float = Field(default=2.0, gt=0.0)
    spatial: list[float] = Field(
        default_factory=lambda: [-150.622053, 61.045382, -150.361757, 61.171146]
    )
    temporal: list[datetime] = Field(
        default_factory=lambda: [
            datetime(2025, 8, 21),
            datetime(2025, 8, 22),
        ]
    )
    atl03_version: str | None = None
    atl24_version: str | None = None
    decay_zone_threshold: float = Field(default=0.0)
    kd_fit_method: str = Field(default="log_linear")
    generate_plots: bool = Field(default=False)

    @property
    def output_dir(self) -> Path:
        return Path(self.output_path)

    def normalize(self) -> KdConfig:
        """Normalize YAML values into a consistent runtime config."""
        if isinstance(self.output_path, str):
            self.output_path = Path(self.output_path)
        if len(self.temporal) == TEMPORAL_RANGE_LENGTH:
            self.temporal = [normalize_temporal(item) for item in self.temporal]
        return self


def _check_spatial_bounds(config: KdConfig) -> None:
    if config.spatial == [0.0] * SPATIAL_BOUNDS_LENGTH:
        raise ValueError(SPATIAL_BOUNDS_ERROR)

    if len(config.spatial) != SPATIAL_BOUNDS_LENGTH:
        raise ValueError(SPATIAL_BOUNDS_LENGTH_ERROR)

    west, south, east, north = config.spatial
    if west >= east:
        raise ValueError(SPATIAL_WEST_EAST_ERROR)
    if south >= north:
        raise ValueError(SPATIAL_SOUTH_NORTH_ERROR)


def check_config_values(config: KdConfig) -> None:
    """Minimal validation guardrails for the top-level config contract."""
    _check_spatial_bounds(config)

    if len(config.temporal) == TEMPORAL_RANGE_LENGTH and all(
        item in (PLACEHOLDER_DATE, PLACEHOLDER_DATE.date().isoformat())
        for item in config.temporal
    ):
        raise ValueError(TEMPORAL_BOUNDS_ERROR)

    if config.horizontal_res <= 0:
        raise ValueError(HORIZONTAL_RES_ERROR)

    if config.vertical_res <= 0:
        raise ValueError(VERTICAL_RES_ERROR)

    if config.solar_elev_threshold < 0:
        raise ValueError(SOLAR_ELEVATION_ERROR)

    if config.solar_bg_median_window_deg <= 0:
        raise ValueError(SOLAR_WINDOW_ERROR)

    if config.solar_bg_noise_multiplier <= 0:
        raise ValueError(SOLAR_MULTIPLIER_ERROR)

    if config.solar_bg_min_signal_conf < 0:
        raise ValueError(SOLAR_CONFIDENCE_ERROR)

    if config.histogram_quality_depth_max_m <= config.histogram_quality_depth_min_m:
        raise ValueError(HISTOGRAM_DEPTH_ERROR)
    if (
        config.histogram_quality_reference_max_m
        <= config.histogram_quality_reference_min_m
    ):
        raise ValueError(HISTOGRAM_REFERENCE_ERROR)
    if config.maximum_kd <= config.minimum_kd:
        raise ValueError(MAXIMUM_KD_ERROR)


def get_args(config_path: str | Path | None = None) -> KdConfig:
    """Load the runtime config from YAML and return a validated KdConfig."""
    if config_path is None:
        config_path = Path(__file__).resolve().parent / "config.yaml"
    config_path = Path(config_path)

    with config_path.open("r", encoding="utf-8") as fh:
        raw_config: dict[str, Any] = yaml.safe_load(fh) or {}

    allowed_keys = set(KdConfig.model_fields)
    unknown_keys = sorted(set(raw_config).difference(allowed_keys))
    if unknown_keys:
        msg = f"Unknown config keys: {', '.join(unknown_keys)}"
        raise ValueError(msg)

    config = KdConfig(**raw_config).normalize()
    check_config_values(config)
    return config
