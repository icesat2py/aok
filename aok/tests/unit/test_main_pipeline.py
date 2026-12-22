from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

import aok
from aok.core import main


def test_public_core_imports() -> None:
    assert hasattr(aok, "main")
    assert hasattr(aok.main, "AOKPipeline")
    assert hasattr(aok.main, "run_pipeline")


def test_pipeline_init_and_paths(tmp_path: Path) -> None:
    config = main.KdConfig(workspace_path=tmp_path, output_path="out")

    pipeline = main.AOKPipeline(config)

    assert pipeline.output_path == str(tmp_path / "out")
    assert (tmp_path / "out").is_dir()


def test_write_outputs_creates_notebook_products(tmp_path):
    config = main.KdConfig(output_path=tmp_path)
    pipeline = main.AOKPipeline(config)
    result = {
        "config": config.model_dump(mode="json"),
        "products": ["ATL03"],
        "sources": ["sliderule"],
        "metadata": {},
        "bins_gdf": gpd.GeoDataFrame({"kd": [0.1]}),
    }

    output_files = pipeline.write_outputs(
        result,
        gpd.GeoDataFrame({"time_ns": [1]}),
    )

    assert all(Path(path).is_file() for path in output_files.values())


def test_run_pipeline_wrapper(monkeypatch):
    calls = []

    class Dummy:
        def __init__(self, args):
            calls.append("init")
            self.args = args

        def run(self):
            calls.append("run")

    monkeypatch.setattr(main, "AOKPipeline", Dummy)
    dummy_args = object()
    main.run_pipeline(dummy_args)
    assert calls == ["init", "run"]


def test_pipeline_process_runs_ordered_core_stages(tmp_path):
    count = 40
    photons = pd.DataFrame(
        {
            "srcid": [1] * count,
            "gt": [10] * count,
            "spot": [1] * count,
            "time_ns": np.arange(count),
            "x_atc": np.linspace(0.0, 390.0, count),
            "h_ph": np.linspace(5.0, -5.0, count),
            "geoid": [0.0] * count,
            "solar_elevation": [20.0] * count,
            "high_rate/backg_c": [0.1] * count,
            "background_rate": [0.1] * count,
            "atl03_cnf": [4] * count,
            "ref_elev": [np.deg2rad(20.0)] * count,
            "ref_azimuth": [0.0] * count,
            "reference_photon_lon": [0.0] * count,
            "reference_photon_lat": [61.0] * count,
            "gebco.value": [-20.0] * count,
            "ortho_h": [-10.0] * count,
            "class_ph": [40] * count,
            "low_confidence_flag": [0] * count,
        }
    )
    config = main.KdConfig(
        workspace_path=tmp_path,
        output_path="out",
        solar_bg_filter=False,
        histogram_quality_enabled=False,
    )

    bins_gdf = main.AOKPipeline(config).process(photons)

    assert len(photons) == count
    assert isinstance(bins_gdf, gpd.GeoDataFrame)
    assert len(bins_gdf) >= 1
    assert "photon_indices" in bins_gdf.columns
    assert "histogram_quality_accepted" in bins_gdf.columns
    assert "seabed_depth_m" in bins_gdf.columns
    assert "kd" in bins_gdf.columns


def test_pipeline_run_builds_required_sliderule_request(monkeypatch, tmp_path):
    config = main.KdConfig(
        workspace_path=tmp_path,
        output_path="out",
        spatial=[-150.6, 61.0, -150.3, 61.2],
        temporal=["2025-08-21", "2025-08-22"],
        atl03_version="007",
        atl24_version="001",
    )
    captured_requests = []

    def fake_get_sliderule_data(request):
        captured_requests.append(request)
        request.products = ["ATL03", "ATL09", "GEBCO", "ATL24"]
        request.sources = ["sliderule", "sliderule", "sliderule", "sliderule"]
        request.metadata = {"ATL03": {"n_rows": 2}}
        return request

    monkeypatch.setattr(
        main.DataRequest,
        "get_sliderule_data",
        fake_get_sliderule_data,
    )

    result = main.AOKPipeline(config).run()

    assert len(captured_requests) == 1
    request = captured_requests[0]
    assert request.spatial == [
        {"lon": -150.6, "lat": 61.0},
        {"lon": -150.3, "lat": 61.0},
        {"lon": -150.3, "lat": 61.2},
        {"lon": -150.6, "lat": 61.2},
        {"lon": -150.6, "lat": 61.0},
    ]
    assert request.date_range == (
        datetime(2025, 8, 21),
        datetime(2025, 8, 22),
    )
    assert request.beams == "strong"
    assert request.need_atl03 is True
    assert request.need_atl24 is True
    assert request.get_gebco is True
    assert request.atl03_version == "007"
    assert request.atl24_version == "001"
    assert request.build_atl03_params()["atl09_fields"] == ["high_rate/backg_c"]
    assert request.build_atl03_params()["samples"] == {"gebco": {"asset": "gebco-s3"}}
    assert set(result) == {
        "output_path",
        "config",
        "products",
        "sources",
        "metadata",
        "bins_gdf",
        "output_files",
    }
    assert "bins_gdf" in result
    assert isinstance(result["bins_gdf"], gpd.GeoDataFrame)
    assert result["products"] == ["ATL03", "ATL09", "GEBCO", "ATL24"]
    assert result["metadata"] == {"ATL03": {"n_rows": 2}}


def test_pipeline_run_acquires_processes_and_writes_mocked_data(monkeypatch, tmp_path):
    config = main.KdConfig(output_path="out", workspace_path=tmp_path)
    pipeline = main.AOKPipeline(config)
    photons = pd.DataFrame(
        {
            "time_ns": [1, 2],
            "height": [-1.0, -2.0],
            "x_atc": [0.0, 1.0],
            "spot": [1, 1],
        }
    )

    def get_sliderule_photons(_request: main.DataRequest) -> pd.DataFrame:
        return photons

    def process_photons(_frame: pd.DataFrame) -> gpd.GeoDataFrame:
        return gpd.GeoDataFrame({"kd": [0.1]})

    monkeypatch.setattr(
        main.DataRequest,
        "get_sliderule_data",
        get_sliderule_photons,
    )
    monkeypatch.setattr(pipeline, "process", process_photons)

    result = pipeline.run()

    assert set(result) == {
        "output_path",
        "config",
        "products",
        "sources",
        "metadata",
        "bins_gdf",
        "output_files",
    }
    assert len(photons) == 2
    assert len(result["bins_gdf"]) == 1
    assert set(result["output_files"]) == {
        "bins_gdf",
        "photon_table",
        "metadata",
    }
    assert all(Path(path).is_file() for path in result["output_files"].values())
