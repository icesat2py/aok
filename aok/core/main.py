from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
from pydantic import BaseModel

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

    def __init__(self, args: KdConfig | dict[str, Any] | str | Path):
        if isinstance(args, KdConfig):
            self.args = args
        elif isinstance(args, BaseModel) and args.__class__.__name__ == "KdConfig":
            self.args = KdConfig.model_validate(args.model_dump(mode="python"))
        elif isinstance(args, (str, Path)):
            self.args = get_args(args)
        elif isinstance(args, dict):
            self.args = KdConfig.model_validate(args)
        else:
            msg = "AOKPipeline requires KdConfig, dict, or config path"
            raise TypeError(msg)

        self.workspace_path = self.args.workspace_path
        output_path = Path(self.args.output_path)
        if not output_path.is_absolute() and self.workspace_path:
            output_path = Path(self.workspace_path) / output_path
        self.output_path = str(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        self.kdph = CalculateKdph(self.args)

    def process(self, photons: pd.DataFrame) -> pd.DataFrame:
        """Run ordered stages and return the photon and bin GeoDataFrames."""
        gdf = photons

        if "gebco.value" in gdf.columns:
            gdf = normalize_gebco_samples(gdf)

        gdf = geoidal_to_orthometric_ht(gdf)
        gdf = assign_along_track_bins(gdf, float(self.args.horizontal_res))
        bins_gdf = group_photons_into_along_track_bins(gdf)

        if "gebco.value" in gdf.columns:
            gdf = filter_land_photons(gdf, bins_gdf=bins_gdf)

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

        return self.kdph.fit_bins(
            gdf,
            surface_peaks,
            bins_gdf=bins_gdf,
        )

    def write_outputs(
        self,
        result: dict[str, Any],
        photons: pd.DataFrame | None = None,
    ) -> dict[str, str]:
        """Write notebook/CLI products and return their paths."""
        output_dir = Path(self.output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        bins_path = output_dir / "kd_results.csv"
        photons_path = output_dir / "photon_table.csv"
        metadata_path = output_dir / "run_metadata.json"

        result["bins_gdf"].to_csv(bins_path, index=False)
        if isinstance(photons, pd.DataFrame):
            photons.to_csv(photons_path, index=False)
        else:
            pd.DataFrame().to_csv(photons_path, index=False)

        metadata = {
            "config": result["config"],
            "products": result["products"],
            "sources": result["sources"],
            "metadata": result["metadata"],
        }
        metadata_path.write_text(
            json.dumps(metadata, indent=2, default=str),
            encoding="utf-8",
        )
        return {
            "bins_gdf": str(bins_path),
            "photon_table": str(photons_path),
            "metadata": str(metadata_path),
        }

    def run(self):
        logger.info("Starting Kd pipeline")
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
                self.args.temporal[0],
                self.args.temporal[1],
            ),
            need_atl03=True,
            need_atl24=True,
            get_gebco=True,
            beams=self.args.beam_strength,
            atl03_version=self.args.atl03_version,
            atl24_version=self.args.atl24_version,
        )
        acquired = request.get_sliderule_data()
        photons = acquired.photons if isinstance(acquired, DataRequest) else acquired

        bins_gdf = (
            self.process(photons)
            if isinstance(photons, pd.DataFrame) and not photons.empty
            else gpd.GeoDataFrame()
        )

        result = {
            "output_path": self.output_path,
            "config": self.args.model_dump(mode="json"),
            "products": request.products,
            "sources": request.sources,
            "metadata": request.metadata,
            "bins_gdf": bins_gdf,
        }
        result["output_files"] = self.write_outputs(result, photons)
        return result


def run_pipeline(
    args: KdConfig | str | Path | dict[str, Any],
) -> dict[str, Any]:
    """Library-facing API used by notebooks and tests."""
    return AOKPipeline(args).run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the AOK Kd pipeline")
    parser.add_argument("--config", type=Path, default=None)
    cli_args = parser.parse_args()
    try:
        run_pipeline(get_args(cli_args.config))
    except Exception as exc:  # pragma: no cover - CLI guard only
        logger.error("An error occurred: %s", exc)
        raise
