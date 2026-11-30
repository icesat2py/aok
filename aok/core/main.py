from __future__ import annotations

import logging
from pathlib import Path
import re
from typing import Any

import geopandas as gpd
import pandas as pd

from .bathymetry import (
    apply_seabed_filter_bins,
    histogram_quality_gate_bins,
)
from .calculate_kdph import CalculateKdph
from .config import KdConfig, get_args
from .datarequest import DataRequest
from .photon_processing import (
    assign_along_track_bins,
    filter_land_photons,
    geoidal_to_orthometric_ht,
    group_photons_into_along_track_bins,
    normalize_gebco_samples,
)
from .solar_background import (
    estimate_solar_background,
    filter_solar_background_photons,
)
from .surface_processing import (
    fit_surface_peaks,
    rebuild_and_refit_surface_after_refraction,
    remove_surface_and_wave_photons,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class AOKPipeline:
    """Config-driven Kd pipeline object for notebooks and CLI use."""

    def __init__(self, args: KdConfig | Any):
        self.workspace_path = getattr(args, "workspace_path", None)
        if isinstance(args, KdConfig):
            self.args = args
        elif isinstance(args, dict):
            self.args = KdConfig(**args)
        elif hasattr(args, "__dict__"):
            self.args = KdConfig(**vars(args))
        else:
            self.args = KdConfig.model_validate(args)

        output_path = Path(self.args.output_path)
        if not output_path.is_absolute() and self.workspace_path:
            output_path = Path(self.workspace_path) / output_path
        self.output_path = str(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        self.timestamp = self._infer_timestamp()
        self.kdph = CalculateKdph(self.args)

    def _infer_timestamp(self) -> str:
        if hasattr(self.args, "atl03_file") and self.args.atl03_file:
            match = re.search(r"ATL03_(\d{14})", str(self.args.atl03_file))
            if match:
                return match.group(1)
        return "unknown"

    def process(self, photons: pd.DataFrame) -> dict[str, Any]:
        """Run ordered stages and return the photon and bin GeoDataFrames."""
        gdf = photons

        if "gebco.value" in gdf.columns:
            gdf = normalize_gebco_samples(gdf)
            gdf = filter_land_photons(gdf)

        gdf = geoidal_to_orthometric_ht(gdf)
        gdf = assign_along_track_bins(gdf, float(self.args.horizontal_res))
        bins_gdf = group_photons_into_along_track_bins(gdf)

        if self.args.solar_bg_filter:
            gdf = estimate_solar_background(gdf)
            bins_gdf = filter_solar_background_photons(
                gdf,
                self.args,
                bins_gdf=bins_gdf,
            )

        surface_peaks = fit_surface_peaks(gdf, bins_gdf)
        bins_gdf = bins_gdf.merge(
            surface_peaks,
            on=["srcid", "gt", "spot", "along_track_bin_index"],
            how="left",
            validate="one_to_one",
        )

        if self.args.refraction_enabled:
            gdf, surface_peaks = rebuild_and_refit_surface_after_refraction(
                gdf,
                bins_gdf,
                self.args,
            )
            bins_gdf = bins_gdf.merge(
                surface_peaks,
                on=["srcid", "gt", "spot", "along_track_bin_index"],
                how="left",
                validate="one_to_one",
                suffixes=("", "_refitted"),
            )

        bins_gdf = remove_surface_and_wave_photons(
            gdf,
            surface_peaks,
            self.args,
            bins_gdf=bins_gdf,
        )

        bins_gdf = histogram_quality_gate_bins(
            gdf,
            bins_gdf,
            surface_peaks,
            self.args,
        )

        bins_gdf = apply_seabed_filter_bins(gdf, bins_gdf, self.args)

        bins_gdf = self.kdph.fit_bins(
            gdf,
            surface_peaks,
            bins_gdf=bins_gdf,
        )

        return {
            "photons_gdf": gdf,
            "bins_gdf": bins_gdf,
        }

    def run(self):
        logger.info("Starting Kd pipeline for %s", self.timestamp)
        logger.info("Output directory: %s", self.output_path)

        west, south, east, north = self.args.spatial
        polygon = [
            {"lon": west, "lat": south},
            {"lon": east, "lat": south},
            {"lon": east, "lat": north},
            {"lon": west, "lat": north},
            {"lon": west, "lat": south},
        ]
        request = DataRequest(
            spatial=polygon,
            date_range=(
                str(self.args.temporal[0])[:10],
                str(self.args.temporal[1])[:10],
            ),
            need_atl03=True,
            need_atl24=True,
            get_gebco=True,
            atl03_version=self.args.atl03_version,
            atl24_version=self.args.atl24_version,
        )
        acquired = request.get_sliderule_data()
        photons = acquired.photons if isinstance(acquired, DataRequest) else acquired

        processed = (
            self.process(photons)
            if isinstance(photons, pd.DataFrame) and not photons.empty
            else {
                "photons_gdf": photons,
                "bins_gdf": gpd.GeoDataFrame(),
            }
        )

        return {
            "timestamp": self.timestamp,
            "output_path": self.output_path,
            "config": self.args.model_dump(mode="json"),
            "products": request.products,
            "sources": request.sources,
            "metadata": request.metadata,
            "photons_gdf": processed["photons_gdf"],
            "bins_gdf": processed["bins_gdf"],
        }


def run_pipeline(args: KdConfig | Any):
    """Library-facing API used by notebooks and tests."""
    return AOKPipeline(args).run()


if __name__ == "__main__":
    kd_args = get_args()
    try:
        run_pipeline(kd_args)
    except Exception as exc:  # pragma: no cover - CLI guard only
        logger.error("An error occurred: %s", exc)
        raise
