# pyright: reportMissingImports=false
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
from sliderule import sliderule

logger = logging.getLogger(__name__)
SPATIAL_BOUNDS_LENGTH = 4


@dataclass
class DataRequest:
    """
    Backend request object describing what data should be acquired.

    DataRequest stores the user's requested spatial, temporal, product, and
    run options in a shared format. It provides methods for building SlideRule
    request parameters, fetching ATL03 and/or ATL24 data, optionally merging those
    datasets, and storing the final photon table on the request object itself.

    The final acquired dataset is stored in `photons`. If both ATL03 and ATL24 are
    requested, ATL03 is treated as the left-hand photon table and ATL24 attributes
    are merged onto it using `time_ns`. If only one product is requested, that
    product's photon table is stored directly in `photons`.

    Request attributes
    ------------------
    spatial
        Optional spatial region of interest. This may be a bounding box, polygon
        coordinate list, or another geometry-like object accepted by the downstream
        acquisition method.
    date_range
        Optional tuple of start and end date strings in YYYY-MM-DD format.
    time_range
        Optional tuple of start and end time strings in HH:MM:SS format. If not
        provided, the full day is used for each date in `date_range`.
    beams
        Optional set of beams, "strong", "weak", or "all". Defaults to "strong".
        If set to "strong" spot column will be filtered for [1,3,5] (strong beams).
        If set to "weak" spot column will be filtered for [2,4,6] (weak beams).
        If set to "all" no filtering will take place.

    Product flags
    -------------
    need_atl03
        Whether ATL03 photon data should be requested.
    need_atl24
        Whether ATL24 bathymetry-classified photon data should be requested.
    get_gebco
        Whether GEBCO bathymetry samples should be requested with ATL03.
    need_shoreline
        Whether shoreline data should be used for spatial filtering. This behavior
        is not fully implemented yet.
    need_jpl_temperature
        Whether JPL sea surface temperature data should be requested. This behavior
        is not implemented yet.

    Product options
    ---------------
    atl03_version
        Optional ATL03 product version.
    atl24_version
        Optional ATL24 product version.
    atl24_fields
        Optional additional ATL24 fields.
    shoreline_data
        Optional path to shoreline data used for future spatial filtering.
    land_ocean_mask
        Optional path to land-ocean mask used for creating a shoreline mask

    Result attributes
    -----------------
    photons
        Final acquired photon table. This is usually a pandas DataFrame or
        GeoPandas GeoDataFrame. If both ATL03 and ATL24 are requested, this stores
        the merged photon table.
    metadata
        Dictionary containing acquisition metadata, such as requested products,
        source information, row counts, and column names.
    sources
        List of acquisition sources used to create the final photon table.
    products
        List of products included in the final photon table.
    """

    spatial: Any | None = None
    date_range: tuple[str | date | datetime, str | date | datetime] | None = None
    time_range: tuple[str, str] | None = None
    beams: str | None = None

    need_atl03: bool = True
    need_atl24: bool = True
    get_gebco: bool = True
    need_shoreline: bool = True
    need_jpl_temperature: bool = False

    atl03_version: str | None = None
    atl24_version: str | None = None

    atl24_fields: list[str] | None = None

    shoreline_data: Path | None = None
    land_ocean_mask: Path | None = None

    # outputs
    photons: gpd.GeoDataFrame | pd.DataFrame | None = None
    metadata: dict[str, Any] = field(default_factory=dict[str, Any])
    sources: list[str] = field(default_factory=list[str])
    products: list[str] = field(default_factory=list[str])

    # TODO manage spatial input types (probably in config.py?)
    # to pass something predictable in to DataRequest (possibly use icepyx for this?)
    def _sliderule_spatial_format(self) -> dict[str, list[dict[str, float]]] | list:
        if isinstance(self.spatial, list) and all(
            isinstance(point, dict) and "lon" in point and "lat" in point
            for point in self.spatial
        ):
            return {"poly": self.spatial}
        if (
            isinstance(self.spatial, list)
            and len(self.spatial) == SPATIAL_BOUNDS_LENGTH
        ):
            west, south, east, north = self.spatial
            polygon = [
                {"lon": west, "lat": north},
                {"lon": east, "lat": north},
                {"lon": east, "lat": south},
                {"lon": west, "lat": south},
                {"lon": west, "lat": north},
            ]
            return {"poly": polygon}
        return sliderule.toregion(source=self.spatial)

    def _sliderule_time_range(self) -> tuple[str, str]:
        """Build SlideRule time range parameters
            Converts from strings to datetime objects

        Parameters
        ----------
        DataRequest object
            If self.date_range is None an error is thrown.
            If self.time_range is None, the start and end times are set to 00:00:00,
            and 23:59:59 by default.
            This can be varied by the calling method depending on the data request.
        """
        if self.date_range is None:
            msg = "date_range is required."
            raise ValueError(msg)

        start_value, end_value = self.date_range

        def parse_bound(value: str | date | datetime) -> tuple[datetime, bool]:
            if isinstance(value, datetime):
                return value, True
            if isinstance(value, date):
                return datetime.combine(value, datetime.min.time()), False

            text = str(value).strip()
            if text.endswith("Z"):
                text = f"{text[:-1]}+00:00"
            parsed = datetime.fromisoformat(text)
            has_explicit_time = "T" in text or " " in text
            return parsed, has_explicit_time

        def format_bound(value: datetime) -> str:
            if value.tzinfo is not None:
                value = value.astimezone(UTC).replace(tzinfo=None)
            return value.strftime("%Y-%m-%dT%H:%M:%SZ")

        start, start_has_time = parse_bound(start_value)
        end, end_has_time = parse_bound(end_value)

        if self.time_range is not None:
            start_time, end_time = self.time_range
            start_time_value = datetime.strptime(start_time, "%H:%M:%S").time()
            end_time_value = datetime.strptime(end_time, "%H:%M:%S").time()
            start = datetime.combine(start.date(), start_time_value)
            end = datetime.combine(end.date(), end_time_value)
        else:
            if not start_has_time:
                start = datetime.combine(start.date(), datetime.min.time())
            if not end_has_time:
                end_time_value = datetime.max.time().replace(microsecond=0)
                end = datetime.combine(end.date(), end_time_value)

        return format_bound(start), format_bound(end)

    def build_atl03_params(self) -> dict[str, Any]:
        """
        Builds the parameters for a sliderule.run request from
        DataRequest object.
        """
        t0, t1 = self._sliderule_time_range()

        """
        # Pause on implementing shoreline data until later;
        if self.need_shoreline:
            # create a region mask with sliderule.toregion
            sliderule.toregion(self.spatial, raster)

            in params:
            "region_mask": region['raster']# <- to store shoreline raster
        """

        params: dict[str, Any] = {
            "poly": self._sliderule_spatial_format()["poly"],
            "t0": t0,  # from time range convert function
            "t1": t1,  # from time range convert function
            "srt": [0, 1, 2, 3, 4],  # -1 for atl24 data; surface type for atl03
            "cnf": [0, 1, 2, 3, 4],
            "quality_ph": [0],  # replaces ir/ap filter
        }

        ## Now adding required auxiliary fields
        """
        Note dist_ph_along is possibly already included by
        default in the x_atc which is dist_ph_along +
        segment_distance; ask Chao if his calculations are
        different; note this is used as relative_AT_dist;
        seems that Chao uses distance from first photon.
        """
        atl03_heights = {
            "atl03_ph_fields": [
                "h_ph",  # Photon WGS84 Height; possibly same as "height"
                "delta_time",  # "photon_delta_time" in data_processing.py
                "dist_ph_along",
            ]
        }
        params.update(atl03_heights)

        atl03_geolocation = {
            "atl03_geo_fields": [
                "segment_id",
                "ph_index_beg",
                "segment_ph_cnt",
                "segment_dist_x",  # "Equator_Segment_Distance"
                "segment_length",
                # "delta_time", # "delta_time" in data_processing
                "reference_photon_lat",
                "reference_photon_lon",
                "ref_elev",
                "ref_azimuth",
            ]
        }
        params.update(atl03_geolocation)

        atl03_bckgrd_atlas = {
            "atl03_bckgrd_fields": [  # used to calculate photon_background rate.
                "bckgrd_rate",  # want bckgrd rate flag to false (no atmosphere flag)
                # "delta_time", # called "bckgrd_time"; cannot call multiple delta times
            ],
        }
        params.update(atl03_bckgrd_atlas)

        atl03_geophys_corr = {
            "atl03_corr_fields": ["geoid"],
        }  # height above WGS-84 ref ellipsoid

        params.update(atl03_geophys_corr)

        # per email with atl09 folks, backg_c is the background rate
        params["atl09_fields"] = [
            "high_rate/backg_c",
        ]

        # auxiliary param notes:
        """
        #lat_ph, # already included by default
        #lon_ph, # already included by default
        #signal_conf_ph, # already included as atl03_cnf
        #dist_ph_across, # included by default as y_atc
        #quality_ph, # included by default.
        # solar_elevation, # included by default
        """

        # Add optional call to gebco;
        # returns three columns gebco.fileid, gebco.time_ns
        # and gebco.value
        if self.get_gebco:
            params["samples"] = {"gebco": {"asset": "gebco-s3"}}

        if self.beams is not None:
            params["beams"] = self.beams

        return params

    def build_atl24_params(self) -> dict[str, Any]:
        t0, t1 = self._sliderule_time_range()

        params: dict[str, Any] = {
            "poly": self.spatial,
            "t0": t0,
            "t1": t1,
            "atl24": {"class_ph": ["bathymetry", "sea_surface"], "compact": False},
        }

        if self.beams is not None:
            params["beams"] = self.beams

        if self.atl24_fields is not None:
            params["atl24_fields"] = self.atl24_fields

        return params

    def get_atl03_data(self) -> pd.DataFrame | None:
        params = self.build_atl03_params()
        return sliderule.run("atl03x", params)

    def get_atl24_data(self) -> pd.DataFrame | None:
        """
        Request ATL24 data from SlideRule.

        Returns
        -------
        pd.DataFrame | None
            ATL24 dataframe if available. None if SlideRule cannot return ATL24
            data for the request.
        """
        params = self.build_atl24_params()

        try:
            atl24 = sliderule.run("atl24x", params)
        except Exception as exc:
            logger.warning(
                "ATL24 data could not be retrieved from SlideRule for this request. "
                "Continuing without ATL24 merge. Original error: %s",
                exc,
            )
            return None

        if atl24 is None or atl24.empty:
            logger.warning(
                "SlideRule returned no ATL24 data for this request. "
                "Continuing without ATL24, gebco will be used instead."
            )
            return None

        return atl24

    # evaluate if this is needed, given I don't think SR would return data without it
    @staticmethod
    def _require_fields(
        product: str,
        frame: pd.DataFrame,
        fields: set[str],
    ) -> list[str] | None:
        """Warn about missing fields and return their sorted names, or None."""
        missing = fields.difference(frame.columns)
        if "time_ns" in missing and frame.index.name == "time_ns":
            missing.remove("time_ns")

        sorted_missing = sorted(missing)
        if sorted_missing:
            logger.warning(
                "%s response is missing required fields: %s",
                product,
                sorted_missing,
            )
            return sorted_missing
        return None

    def _merge_photons(
        self,
        atl03_photons: pd.DataFrame,
        atl24_photons: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Merge ATL24 photon information onto ATL03 photons using time_ns.

        ATL03 is treated as the left-most dataframe. The merged result preserves
        ATL03 row order and preserves time_ns as the index when ATL03 uses time_ns
        as its index.
        """
        atl03_has_time_ns_index = atl03_photons.index.name == "time_ns"
        atl24_has_time_ns_index = atl24_photons.index.name == "time_ns"

        atl03_has_time_ns_column = "time_ns" in atl03_photons.columns
        atl24_has_time_ns_column = "time_ns" in atl24_photons.columns

        if not atl03_has_time_ns_index and not atl03_has_time_ns_column:
            msg = (
                "Cannot merge photons: ATL03 photons are missing 'time_ns' "
                "as both a column and an index."
            )
            raise ValueError(msg)

        if not atl24_has_time_ns_index and not atl24_has_time_ns_column:
            msg = (
                "Cannot merge photons: ATL24 photons are missing 'time_ns' "
                "as both a column and an index."
            )
            raise ValueError(msg)

        # Confirm whether this is needed; time uniqueness has been an ongoing issue.
        atl24_time = (
            atl24_photons.index if atl24_has_time_ns_index else atl24_photons["time_ns"]
        )
        if not pd.Index(atl24_time).is_unique:
            msg = (
                "Cannot merge ATL24: 'time_ns' is not unique. "
                "Confirm the product matching key before merging."
            )
            raise ValueError(msg)

        if atl03_has_time_ns_index and atl24_has_time_ns_index:
            merged = atl03_photons.merge(
                atl24_photons,
                left_index=True,
                right_index=True,
                how="left",
                suffixes=("", "_atl24"),
            )

        elif atl03_has_time_ns_index and atl24_has_time_ns_column:
            merged = atl03_photons.merge(
                atl24_photons,
                left_index=True,
                right_on="time_ns",
                how="left",
                suffixes=("", "_atl24"),
            ).set_index("time_ns")

        elif atl03_has_time_ns_column and atl24_has_time_ns_index:
            merged = atl03_photons.merge(
                atl24_photons,
                left_on="time_ns",
                right_index=True,
                how="left",
                suffixes=("", "_atl24"),
            )

        else:
            merged = atl03_photons.merge(
                atl24_photons,
                on="time_ns",
                how="left",
                suffixes=("", "_atl24"),
            )

        if isinstance(atl03_photons, gpd.GeoDataFrame):
            merged = gpd.GeoDataFrame(
                merged,
                geometry=atl03_photons.geometry.name,
                crs=atl03_photons.crs,
            )

        return merged

    def _filter_by_beam_strength(self, photon_df: pd.DataFrame) -> pd.DataFrame:
        """
        Filter photon dataframe by ICESat-2 beam strength.

        None / "strong" -> keep spots 1, 3, 5
        "weak"          -> keep spots 2, 4, 6
        "all"           -> no filtering
        """
        if "spot" not in photon_df.columns:
            msg = (
                "Cannot filter by beam strength: dataframe is missing a 'spot' column."
            )
            raise ValueError(msg)

        beam_strength = self.beams or "strong"
        valid_spots = pd.to_numeric(photon_df["spot"], errors="coerce")
        if valid_spots.notna().sum() == 0:
            return photon_df

        if beam_strength == "strong":
            spots = (1, 3, 5)
        elif beam_strength == "weak":
            spots = (2, 4, 6)
        elif beam_strength == "all":
            return photon_df
        else:
            msg = f"beams must be None, 'strong', 'weak', or 'all'. Got: {self.beams!r}"
            raise ValueError(msg)

        filtered = photon_df.loc[photon_df["spot"].isin(spots)]
        if isinstance(photon_df, gpd.GeoDataFrame):
            return gpd.GeoDataFrame(
                filtered, geometry=photon_df.geometry.name, crs=photon_df.crs
            )
        return filtered

    def get_sliderule_data(self) -> gpd.GeoDataFrame | pd.DataFrame | None:
        """Acquire configured sources and return the combined photon dataframe."""
        sliderule.init("slideruleearth.io")

        atl03_photons = None
        atl24_photons = None

        self.products = []
        self.sources = []
        self.metadata = {}

        if self.need_atl03:
            atl03_photons = self.get_atl03_data()
            if atl03_photons is None or atl03_photons.empty:
                msg = "ATL03 is required but SlideRule returned no data."
                raise ValueError(msg)
            # TODO why are there two calls here, with atl03_photons in each?
            self._require_fields("ATL03", atl03_photons, {"time_ns", "geoid"})
            self._require_fields(
                "ATL09 background",
                atl03_photons,
                {"high_rate/backg_c"},
            )
            atl03_photons = self._filter_by_beam_strength(atl03_photons)

            self.products.append("ATL03")
            self.sources.append("sliderule")
            self.metadata["ATL03"] = {
                "request_type": "atl03",
                "service": "slideruleearth.io",
                "n_rows": len(atl03_photons),
                "columns": list(atl03_photons.columns),
            }

            self.products.append("ATL09")
            self.sources.append("sliderule")
            self.metadata["ATL09"] = {
                "request_type": "atl03x ancillary field",
                "field": "high_rate/backg_c",
                "n_rows": int(atl03_photons["high_rate/backg_c"].notna().sum()),
            }

            if self.get_gebco:
                self._require_fields("GEBCO sample", atl03_photons, {"gebco.value"})
                if atl03_photons["gebco.value"].notna().sum() == 0:
                    msg = (
                        "GEBCO was requested but SlideRule returned no usable samples."
                    )
                    raise ValueError(msg)
                self.products.append("GEBCO")
                self.sources.append("sliderule")
                self.metadata["GEBCO"] = {
                    "request_type": "atl03x sample",
                    "asset": "gebco-s3",
                    "n_rows": int(atl03_photons["gebco.value"].notna().sum()),
                    "columns": [
                        column
                        for column in (
                            "gebco.fileid",
                            "gebco.time_ns",
                            "gebco.value",
                        )
                        if column in atl03_photons.columns
                    ],
                }

        if self.need_atl24:
            atl24_photons = self.get_atl24_data()

            if atl24_photons is not None:
                self._require_fields("ATL24", atl24_photons, {"time_ns"})
                # Filter ATL24 data by beam strength.
                # Default behavior: None -> "strong" -> keep spots 1, 3, 5.
                atl24_photons = self._filter_by_beam_strength(atl24_photons)

                self.products.append("ATL24")
                self.sources.append("sliderule")
                self.metadata["ATL24"] = {
                    "request_type": "atl24",
                    "service": "slideruleearth.io",
                    "n_rows": len(atl24_photons),
                    "columns": list(atl24_photons.columns),
                }
            else:
                self.metadata["ATL24"] = {
                    "request_type": "atl24",
                    "status": "unavailable",
                    "n_rows": 0,
                    "columns": [],
                }

        if atl03_photons is not None and atl24_photons is not None:
            self.photons = self._merge_photons(
                atl03_photons=atl03_photons,
                atl24_photons=atl24_photons,
            )
        elif atl03_photons is not None:
            self.photons = atl03_photons
        elif atl24_photons is not None:
            self.photons = atl24_photons
        else:
            self.photons = None

        return self.photons

    # variables I appear to need for icephotons dataset

    """
    # ATL03
    for each beam in beam list: beams from beam list
    'must-have' attributes
    "altas_beam_type", "atlas_spot_number"

    'good to have'
    geolocation (segment_id, within geolocation)
    heights (delta_time, within heights)
    bckgrd_atlas
    geophys_corr
    orbit_info # orbit orientation at time
    ancillary_data - below is list of keys from ancillary data
        "atlas_sdp_gps_epoch",
        "data_end_utc",
        "data_start_utc",
        "end_cycle",
        "end_geoseg",
        "end_gpssow",
        "end_gpsweek",
        "end_orbit",
        "end_region",
        "end_rgt",
        "granule_end_utc",
        "granule_start_utc",
        "release",
        "start_cycle",
        "start_geoseg",
        "start_gpssow",
        "start_gpsweek",
        "start_orbit",
        "start_region",
        "start_rgt",
        "version",
        "tep"
        "dead_time"
        "first_photon_bias"
    calibrations
        "dead_time"
        "first_photon_bias"
    "atlas_impulse_response"
    "tep_histogram"

    # ATL24
    longitude,
    latitude,
    seafloor_elevation_atl24
    "ortho_h", "class_ph"?? not sure if these are atl24 data
    atl24_raw_bathy

    Actual data needed:
    signal_conf_ph -
    quality_ph - bits 0 are only ones not needed.
      bit 1 (value 2) = possible impulse response effect
      bit 2 (value 4) = possible TEP


    Gebco - just need raster paths


    """
