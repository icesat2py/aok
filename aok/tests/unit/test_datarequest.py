# pyright: reportMissingImports=false
from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import pytest

from aok.core.datarequest import DataRequest
from aok.tests.column_requirements import (
    REQUIRED_ATL03_COLUMNS,
    REQUIRED_ATL24_COLUMNS,
    REQUIRED_GEBCO_COLUMNS,
)


def return_value(value: Any):
    def getter():
        return value

    return getter


@pytest.fixture
def basic_request() -> DataRequest:
    spatial_extent = [39.6, -76.9, 37.3, -75.6]
    srextent = [
        {"lon": spatial_extent[1], "lat": spatial_extent[0]},
        {"lon": spatial_extent[3], "lat": spatial_extent[0]},
        {"lon": spatial_extent[3], "lat": spatial_extent[2]},
        {"lon": spatial_extent[1], "lat": spatial_extent[2]},
        {"lon": spatial_extent[1], "lat": spatial_extent[0]},
    ]
    return DataRequest(
        spatial=srextent,
    )


@pytest.fixture
def fake_atl03_photons() -> pd.DataFrame:
    photons = pd.DataFrame(
        {column: [None, None, None] for column in REQUIRED_ATL03_COLUMNS}
    )

    photons["time_ns"] = [1, 2, 3]
    photons["x_atc"] = [0.0, 2.0, 3.0]
    photons["height"] = [10.0, 20.0, 30.0]
    photons["atl03_cnf"] = [1, 0, 4]

    return photons.set_index("time_ns")


@pytest.fixture
def fake_atl03_photons_with_gebco(fake_atl03_photons: pd.DataFrame) -> pd.DataFrame:
    photons = fake_atl03_photons.copy()

    photons["gebco.fileid"] = ["gebco_1", "gebco_1", "gebco_1"]
    photons["gebco.time_ns"] = [1, 2, 3]
    photons["gebco.value"] = [-12.5, -13.0, -11.8]

    return photons


@pytest.fixture
def fake_atl24_photons() -> pd.DataFrame:
    photons = pd.DataFrame({column: [None, None] for column in REQUIRED_ATL24_COLUMNS})
    photons["time_ns"] = [1, 3]
    photons["x_atc"] = [0.0, 3.0]
    photons["class_ph"] = [40, 40]
    photons["ortho_h"] = [-5.0, 0.2]

    return photons.set_index("time_ns")


def test_data_request_defaults() -> None:
    """
    Tests if defaults are correct. Note - should revisit default choices.
    """
    req = DataRequest()

    assert req.spatial is None
    assert req.date_range is None
    assert req.time_range is None
    assert req.beams is None
    assert req.need_atl03 is True
    assert req.need_atl24 is True
    assert req.get_gebco is True
    assert req.need_shoreline is True
    assert req.need_jpl_temperature is False
    assert req.atl03_version is None
    assert req.atl24_version is None

    assert req.photons is None
    assert req.metadata == {}
    assert req.sources == []
    assert req.products == []


""" methods tests """


def test_sliderule_time_range_requires_dates(basic_request: DataRequest) -> None:
    basic_request.date_range = None
    with pytest.raises(ValueError, match=r"date_range is required\."):
        basic_request._sliderule_time_range()


def test_sliderule_time_range_defaults(basic_request: DataRequest) -> None:
    basic_request.date_range = ("2018-10-22", "2018-10-26")
    basic_request.time_range = None
    t0, t1 = basic_request._sliderule_time_range()
    assert t0 == "2018-10-22T00:00:00Z"
    assert t1 == "2018-10-26T23:59:59Z"


def test_sliderule_time_range(basic_request: DataRequest) -> None:
    basic_request.date_range = ("2018-10-22", "2018-10-26")
    basic_request.time_range = ("06:00:00", "18:00:00")
    t0, t1 = basic_request._sliderule_time_range()
    assert t0 == "2018-10-22T06:00:00Z"
    assert t1 == "2018-10-26T18:00:00Z"


def test_sliderule_time_range_accepts_datetime_objects(
    basic_request: DataRequest,
) -> None:
    basic_request.date_range = (
        datetime(2025, 8, 21, 6, 30),
        datetime(2025, 8, 22, 18, 45),
    )
    t0, t1 = basic_request._sliderule_time_range()
    assert t0 == "2025-08-21T06:30:00Z"
    assert t1 == "2025-08-22T18:45:00Z"


def test_sliderule_time_range_accepts_iso_strings_with_times(
    basic_request: DataRequest,
) -> None:
    basic_request.date_range = (
        "2025-08-21T06:30:00Z",
        "2025-08-22 18:45:00",
    )
    t0, t1 = basic_request._sliderule_time_range()
    assert t0 == "2025-08-21T06:30:00Z"
    assert t1 == "2025-08-22T18:45:00Z"


def test_build_atl03_params_basic(basic_request: DataRequest) -> None:
    basic_request.date_range = ("2018-10-22", "2018-10-26")
    basic_request.time_range = None
    basic_request.beams = None
    basic_request.variables_atl03 = None

    params = basic_request.build_atl03_params()

    assert params["poly"] == basic_request.spatial
    assert params["t0"] == "2018-10-22T00:00:00Z"
    assert params["t1"] == "2018-10-26T23:59:59Z"
    assert params["srt"] == [0, 1, 2, 3, 4]
    assert params["cnf"] == [0, 1, 2, 3, 4]
    assert params["quality_ph"] == [0]

    assert params["atl03_ph_fields"] == [
        "h_ph",
        "delta_time",
        "dist_ph_along",
    ]

    assert params["atl03_geo_fields"] == [
        "segment_id",
        "ph_index_beg",
        "segment_ph_cnt",
        "segment_dist_x",
        "segment_length",
        "reference_photon_lat",
        "reference_photon_lon",
        "ref_elev",
        "ref_azimuth",
    ]

    assert params["atl03_bckgrd_fields"] == [
        "bckgrd_rate",
    ]

    assert params["atl03_corr_fields"] == [
        "geoid",
    ]
    assert params["atl09_fields"] == [
        "high_rate/backg_c",
    ]


def test_build_atl03_params_adds_gebco(basic_request: DataRequest) -> None:
    basic_request.date_range = ("2018-10-22", "2018-10-26")
    basic_request.time_range = None
    basic_request.beams = None
    basic_request.variables_atl03 = None
    basic_request.get_gebco = True

    params = basic_request.build_atl03_params()

    assert params["samples"] == {"gebco": {"asset": "gebco-s3"}}


def test_build_atl03_params_does_not_add_gebco(basic_request: DataRequest) -> None:
    basic_request.date_range = ("2018-10-22", "2018-10-26")
    basic_request.time_range = None
    basic_request.beams = None
    basic_request.variables_atl03 = None
    basic_request.get_gebco = False

    params = basic_request.build_atl03_params()

    assert "samples" not in params


def test_atl03_photons_with_gebco_have_required_columns(
    fake_atl03_photons_with_gebco: pd.DataFrame,
) -> None:
    required_columns = REQUIRED_ATL03_COLUMNS.union(REQUIRED_GEBCO_COLUMNS)

    missing_columns = required_columns.difference(fake_atl03_photons_with_gebco.columns)

    assert not missing_columns, (
        "ATL03 photons with GEBCO are missing required columns: "
        f"{sorted(missing_columns)}"
    )


def test_get_atl03_data_calls_sliderule_run(
    monkeypatch: pytest.MonkeyPatch,
    basic_request: DataRequest,
    fake_atl03_photons: pd.DataFrame,
) -> None:
    basic_request.date_range = ("2018-10-22", "2018-10-26")

    calls: list[dict[str, Any]] = []

    def fake_run(api: str, params: dict[str, Any]) -> pd.DataFrame:
        calls.append({"api": api, "parms": params})
        return fake_atl03_photons

    monkeypatch.setattr(
        "aok.core.datarequest.sliderule.run",
        fake_run,
    )

    photons = basic_request.get_atl03_data()

    assert photons is fake_atl03_photons
    assert len(calls) == 1
    assert calls[0]["api"] == "atl03x"
    assert calls[0]["parms"]["t0"] == "2018-10-22T00:00:00Z"
    assert calls[0]["parms"]["t1"] == "2018-10-26T23:59:59Z"


def test_get_atl24_data_calls_sliderule_run(
    monkeypatch: pytest.MonkeyPatch,
    basic_request: DataRequest,
    fake_atl24_photons: pd.DataFrame,
) -> None:
    basic_request.date_range = ("2018-10-22", "2018-10-26")

    calls: list[dict[str, Any]] = []

    def fake_run(api: str, params: dict[str, Any]) -> pd.DataFrame:
        calls.append({"api": api, "parms": params})
        return fake_atl24_photons

    monkeypatch.setattr(
        "aok.core.datarequest.sliderule.run",
        fake_run,
    )

    photons = basic_request.get_atl24_data()

    assert photons is fake_atl24_photons
    assert len(calls) == 1
    assert calls[0]["api"] == "atl24x"
    assert calls[0]["parms"]["t0"] == "2018-10-22T00:00:00Z"
    assert calls[0]["parms"]["t1"] == "2018-10-26T23:59:59Z"


# Beam filtering tests
def make_spot_photon_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "spot": [1, 2, 3, 4, 5, 6],
            "height": [-1.0, -2.0, -3.0, -4.0, -5.0, -6.0],
        }
    )


def test_filter_by_beam_strength_none_defaults_to_strong() -> None:
    request = DataRequest(beams=None)

    result = request._filter_by_beam_strength(make_spot_photon_df())

    assert list(result["spot"]) == [1, 3, 5]


def test_filter_by_beam_strength_strong_keeps_strong_spots() -> None:
    request = DataRequest(beams="strong")

    result = request._filter_by_beam_strength(make_spot_photon_df())

    assert list(result["spot"]) == [1, 3, 5]


def test_filter_by_beam_strength_weak_keeps_weak_spots() -> None:
    request = DataRequest(beams="weak")

    result = request._filter_by_beam_strength(make_spot_photon_df())

    assert list(result["spot"]) == [2, 4, 6]


def test_filter_by_beam_strength_all_keeps_all_spots() -> None:
    request = DataRequest(beams="all")

    result = request._filter_by_beam_strength(make_spot_photon_df())

    pd.testing.assert_frame_equal(
        result.reset_index(drop=True),
        make_spot_photon_df(),
    )


def test_get_sliderule_data_filters_atl03_by_beam_strength(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = DataRequest(
        spatial=[-70, 42, -69, 43],
        date_range=("2024-01-01", "2024-01-02"),
        need_atl03=True,
        need_atl24=False,
        get_gebco=False,
        beams="weak",
    )

    raw_atl03 = pd.DataFrame(
        {
            "time_ns": [1, 2, 3, 4, 5, 6],
            "spot": [1, 2, 3, 4, 5, 6],
            "height": [-1.0, -2.0, -3.0, -4.0, -5.0, -6.0],
            "high_rate/backg_c": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
        }
    )

    monkeypatch.setattr(request, "get_atl03_data", return_value(raw_atl03))

    result = request.get_sliderule_data()

    assert result is not None
    assert list(result["spot"]) == [2, 4, 6]
    atl03_nrows = 3
    assert request.metadata["ATL03"]["n_rows"] == atl03_nrows


def test_filter_by_beam_strength_rejects_invalid_value() -> None:
    request = DataRequest(beams="medium")

    with pytest.raises(ValueError, match="beams must be"):
        request._filter_by_beam_strength(make_spot_photon_df())


def test_merge_photons_left_joins_atl24_to_atl03(
    basic_request: DataRequest,
    fake_atl03_photons: pd.DataFrame,
    fake_atl24_photons: pd.DataFrame,
) -> None:
    merged = basic_request._merge_photons(
        atl03_photons=fake_atl03_photons,
        atl24_photons=fake_atl24_photons,
    )

    assert merged.index.name == "time_ns"
    assert list(merged.index) == [1, 2, 3]
    assert list(merged["height"]) == [10.0, 20.0, 30.0]
    assert list(merged["atl03_cnf"]) == [1, 0, 4]
    ortho_h1 = -5.0
    ortho_h3 = 0.2
    assert merged.loc[1, "ortho_h"] == ortho_h1
    assert merged.loc[3, "ortho_h"] == ortho_h3
    assert "x_atc_atl24" in merged.columns


def test_merge_photons_requires_time_ns_in_atl03(
    basic_request: DataRequest,
    fake_atl24_photons: pd.DataFrame,
) -> None:
    atl03 = pd.DataFrame({"height": [10.0, 20.0]})

    with pytest.raises(
        ValueError,
        match="ATL03 photons are missing 'time_ns'",
    ):
        basic_request._merge_photons(
            atl03_photons=atl03,
            atl24_photons=fake_atl24_photons,
        )


def test_merge_photons_requires_time_ns_in_atl24(
    basic_request: DataRequest,
    fake_atl03_photons: pd.DataFrame,
) -> None:
    atl24 = pd.DataFrame({"class_ph": [40, 41]})

    with pytest.raises(
        ValueError,
        match="ATL24 photons are missing 'time_ns'",
    ):
        basic_request._merge_photons(
            atl03_photons=fake_atl03_photons,
            atl24_photons=atl24,
        )


def test_get_sliderule_data_fetches_and_merges_atl03_and_atl24(
    monkeypatch: pytest.MonkeyPatch,
    basic_request: DataRequest,
    fake_atl03_photons: pd.DataFrame,
    fake_atl24_photons: pd.DataFrame,
) -> None:
    basic_request.date_range = ("2018-10-22", "2018-10-26")
    basic_request.need_atl03 = True
    basic_request.need_atl24 = True
    basic_request.get_gebco = False
    basic_request.beams = "all"  # so filtering does not occur in merge test

    init_calls = []
    run_calls = []

    def fake_init(slidrule_url: str) -> None:
        init_calls.append(slidrule_url)

    def fake_run(api: str, params: dict[str, Any]) -> pd.DataFrame:
        run_calls.append({"api": api, "parms": params})

        if api == "atl03x":
            return fake_atl03_photons

        if api == "atl24x":
            return fake_atl24_photons

        msg = f"Unexpected SlideRule API: {api}"
        raise AssertionError(msg)

    monkeypatch.setattr(
        "aok.core.datarequest.sliderule.init",
        fake_init,
    )
    monkeypatch.setattr(
        "aok.core.datarequest.sliderule.run",
        fake_run,
    )

    result = basic_request.get_sliderule_data()
    assert result is not None

    assert init_calls == ["slideruleearth.io"]
    assert [call["api"] for call in run_calls] == ["atl03x", "atl24x"]

    assert list(result.index) == [1, 2, 3]
    assert "x_atc" in result.columns
    assert "height" in result.columns
    assert "class_ph" in result.columns
    assert "x_atc_atl24" in result.columns
    assert "atl03_cnf" in result.columns
    assert "photon_height" not in result.columns
    assert "photon_conf" not in result.columns
    assert "relative_AT_dist" not in result.columns
    assert list(result["class_ph"].isna()) == [False, True, False]

    assert basic_request.products == ["ATL03", "ATL09", "ATL24"]
    assert basic_request.sources == ["sliderule", "sliderule", "sliderule"]

    assert basic_request.metadata["ATL03"]["request_type"] == "atl03"
    atl03_nrows = 3
    assert basic_request.metadata["ATL03"]["n_rows"] == atl03_nrows
    assert set(basic_request.metadata["ATL03"]["columns"]) == set(
        fake_atl03_photons.columns
    )
    assert basic_request.metadata["ATL24"]["request_type"] == "atl24"
    atl24_nrows = 2
    assert basic_request.metadata["ATL24"]["n_rows"] == atl24_nrows
    assert set(basic_request.metadata["ATL24"]["columns"]) == set(
        fake_atl24_photons.columns
    )


def test_get_atl24_data_returns_none_when_product_is_empty(
    monkeypatch: pytest.MonkeyPatch,
    basic_request: DataRequest,
) -> None:
    basic_request.date_range = ("2018-10-22", "2018-10-26")

    def get_empty_atl24(_api: str, _params: dict[str, Any]) -> pd.DataFrame:
        return pd.DataFrame()

    monkeypatch.setattr(
        "aok.core.datarequest.sliderule.run",
        get_empty_atl24,
    )

    assert basic_request.get_atl24_data() is None


def test_get_sliderule_data_continues_with_atl03_when_atl24_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    basic_request: DataRequest,
    fake_atl03_photons: pd.DataFrame,
) -> None:
    basic_request.date_range = ("2018-10-22", "2018-10-26")
    basic_request.need_atl24 = True
    basic_request.get_gebco = False

    def init_sliderule(_url: str) -> None:
        return None

    def get_fake_atl03():
        return fake_atl03_photons

    def get_no_atl24():
        return None

    monkeypatch.setattr(
        "aok.core.datarequest.sliderule.init",
        init_sliderule,
    )
    monkeypatch.setattr(basic_request, "get_atl03_data", get_fake_atl03)
    monkeypatch.setattr(basic_request, "get_atl24_data", get_no_atl24)

    photons = basic_request.get_sliderule_data()

    assert photons is fake_atl03_photons
    assert basic_request.metadata["ATL24"] == {
        "request_type": "atl24",
        "status": "unavailable",
        "n_rows": 0,
        "columns": [],
    }
    assert "ATL24" not in basic_request.products


def test_get_atl03_data_response_requires_geoid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = DataRequest(
        spatial=[-70, 42, -69, 43],
        date_range=("2024-01-01", "2024-01-02"),
        need_atl24=False,
        get_gebco=False,
    )
    missing_geoid = pd.DataFrame(
        {
            "time_ns": [1],
            "high_rate/backg_c": [10.0],
        }
    )
    monkeypatch.setattr(request, "get_atl03_data", return_value(missing_geoid))

    result = request.get_sliderule_data()

    assert result is missing_geoid


def test_get_atl03_data_response_must_not_be_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing ATL03 response means no service result or a failed request."""
    request = DataRequest(
        spatial=[-70, 42, -69, 43],
        date_range=("2024-01-01", "2024-01-02"),
        need_atl24=False,
        get_gebco=False,
    )
    monkeypatch.setattr(request, "get_atl03_data", return_value(pd.DataFrame()))

    with pytest.raises(ValueError, match="ATL03 is required"):
        request.get_sliderule_data()


def test_get_sliderule_data_fails_when_gebco_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = DataRequest(
        spatial=[-70, 42, -69, 43],
        date_range=("2024-01-01", "2024-01-02"),
        need_atl24=False,
        get_gebco=True,
    )
    raw_atl03 = pd.DataFrame(
        {
            "time_ns": [1],
            "height": [-1.0],
            "high_rate/backg_c": [0.1],
            "spot": [1],
        }
    )
    monkeypatch.setattr(request, "get_atl03_data", return_value(raw_atl03))

    with pytest.raises(ValueError, match="GEBCO sample response is missing"):
        request.get_sliderule_data()


def test_get_sliderule_data_fails_when_gebco_samples_are_all_nan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = DataRequest(
        spatial=[-70, 42, -69, 43],
        date_range=("2024-01-01", "2024-01-02"),
        need_atl24=False,
        get_gebco=True,
    )
    raw_atl03 = pd.DataFrame(
        {
            "time_ns": [1],
            "height": [-1.0],
            "high_rate/backg_c": [0.1],
            "spot": [1],
            "gebco.value": [float("nan")],
        }
    )
    monkeypatch.setattr(request, "get_atl03_data", return_value(raw_atl03))

    with pytest.raises(ValueError, match="no usable samples"):
        request.get_sliderule_data()


@pytest.mark.parametrize(
    ("atl03_as_index", "atl24_as_index"),
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_merge_photons_accepts_time_ns_index_or_column_forms(
    basic_request: DataRequest,
    atl03_as_index: bool,
    atl24_as_index: bool,
) -> None:
    atl03 = pd.DataFrame(
        {"time_ns": [1, 2], "height": [10.0, 20.0], "spot": [1, 1]},
    )
    atl24 = pd.DataFrame(
        {"time_ns": [1, 2], "ortho_h": [-5.0, -6.0], "spot": [1, 1]},
    )
    if atl03_as_index:
        atl03 = atl03.set_index("time_ns")
    if atl24_as_index:
        atl24 = atl24.set_index("time_ns")

    merged = basic_request._merge_photons(atl03, atl24)

    assert len(merged) == 2
    assert list(merged["height"]) == [10.0, 20.0]
    assert list(merged["ortho_h"]) == [-5.0, -6.0]


def test_get_sliderule_data_fails_when_required_ancillary_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = DataRequest(
        spatial=[-70, 42, -69, 43],
        date_range=("2024-01-01", "2024-01-02"),
        need_atl24=False,
        get_gebco=False,
    )
    raw_atl03 = pd.DataFrame({"time_ns": [1], "height": [-1.0]})
    monkeypatch.setattr(request, "get_atl03_data", return_value(raw_atl03))

    with pytest.raises(ValueError, match="ATL09 background response"):
        request.get_sliderule_data()
