# Kdph calculation from ICESat-2 ATL03

`Kd_calculation_package`, with the study's ATL09 background
subtraction and retrieval settings. The original `main.py`, `kd_cli_config.py`
and `kd_utils/` layout is retained. Use `run_study.py` to apply the study settings.

Original repository: https://github.com/ChaoEcohydroRS/Kd_calculation_package

Ongoing AOK development: https://github.com/icesat2py/aok

## Install

Use a Python 3.11 virtual environment.

```sh
python -m pip install -r requirements.txt
```

## Run

Provide ATL03 Version 007 or later, matching ATL09 files, a land/shoreline mask,
and bathymetry rasters in the same vertical reference as the photon elevations.
Replace the example paths and ATL03 filename with your inputs.

```sh
python run_study.py \
  --workspace_path /path/to/project \
  --atl03_path /path/to/ATL03 \
  --atl03_file ATL03_YYYYMMDDhhmmss_RRRRCCGG_007_01.h5 \
  --atl09_root /path/to/ATL09 \
  --shoreline_data /path/to/land_mask.shp \
  --gebco_path /path/to/bathymetry \
  --target_beams gt1l \
  --output_path /path/to/results
```

The bathymetry directory must contain rasters named `gebco_*.tif`.
Select the appropriate strong beam for the granule using `--target_beams`.
All original command-line options remain available (`python run_study.py --help`).

## Study settings

- 500 m along-track windows; 0.25 m vertical bins.
- Fixed, scaled ATL09 background-count subtraction before fitting, bootstrap
  estimation and coherent model selection. Missing required ATL09 inputs cause
  an error rather than an uncorrected calculation.
- BMA fitting with a 3 m minimum decay span and a 1.5-residual-SD tail criterion.
- Refraction correction and rebinning; ATL03 afterpulse/impulse-response filtering.
- Zero additional seafloor buffer; coastal minimum mapped water depth of 3 m.
- Poisson-weighted fits; 200 bootstrap iterations; 13-window coherent selection.
- Kdph is the unhalved negative log-count slope per physical metre.

The output `kd_coherent` is the study's spatially coherent estimate. The `kd`
column is the local estimate. They are different outputs; local bootstrap
intervals and the spatial coherent band also describe different quantities.

## Boat and inland profiles

Add `--study_profile boat` for the boat-survey acceptance settings: at least two
populated depth bins, no whole-histogram photon-count or hard depth-range floor,
and no minimum mapped-water-depth cutoff. Piecewise-model requirements remain
unchanged. A two-bin fit does not provide residual uncertainty.

For high-elevation boat surveys, also add `--lake_input`. Binning then uses an
observed surface reference and restores physical elevations before fitting.

For inland sites without suitable bathymetry, use `--study_profile inland` and
`--photon_height_offset_m HEIGHT`, where HEIGHT is a known local orthometric
water-surface elevation. Ocean GEBCO filtering is disabled; bottom depth remains
unknown. `--disable_land_mask` is available when an ocean land mask would
exclude the inland water. Keep the input photons confined to the intended water.

## Regional bathymetry

Add `--regional_bathy_catalog rasters.json --vertical_offsets offsets.json` to
sample regional rasters and apply their supplied vertical-datum offsets, with
GEBCO fallback where the regional rasters have no data.

`rasters.json` is a list of `{"path": "bed.tif", "label": "regional"}` records;
relative paths are relative to that JSON file. `offsets.json` contains ascending
`latitude_nodes`, `longitude_nodes`, and a two-dimensional `offsets_m` array.
Offsets are added to raster values. Optional `patches` use the same three keys.
Supply offsets appropriate to the actual raster and photon vertical references.

## License

The original MIT license is included in `LICENSE`.
