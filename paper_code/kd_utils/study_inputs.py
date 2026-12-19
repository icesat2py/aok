"""Optional lake-height, land-mask and regional-bathymetry inputs."""
import json
from pathlib import Path

import numpy as np


def configure_inputs(study):
    if study.disable_land_mask:
        from kd_utils import data_processing
        data_processing.isolate_sea_land_photons = lambda path, frame: np.zeros(len(frame), dtype=np.int64)
    if study.lake_input:
        configure_lake()
    if study.regional_bathy_catalog:
        configure_regional_bathymetry(study.regional_bathy_catalog, study.vertical_offsets)


def configure_lake():
    from kd_utils import sea_photons_analysis as sea
    from kd_utils import bathy_processing as bath
    original_bin = sea.horizontal_vertical_bin_dataset
    original_depth = bath.discard_shallow_seabed_bins

    def lake_binning(frame, *args, **kwargs):
        heights = frame.photon_height.to_numpy(float)
        finite = heights[np.isfinite(heights)]
        if not len(finite):
            return original_bin(frame, *args, **kwargs)
        labels = np.round(finite * 4) / 4
        values, counts = np.unique(labels, return_counts=True)
        peak = float(values[np.argmax(counts)])
        origin = float(round(peak))
        data = frame.copy()
        data['photon_height'] = data.photon_height - origin
        result = original_bin(data, *args, **kwargs)
        result['photon_height'] = result.photon_height + origin
        if len(result):
            result['height_bins'] = result.height_bins.astype(float) + origin
        return result

    def lake_depth(frame, min_depth_m):
        result = frame.copy()
        result['depth'] = result.sea_surface_height - result.seafloor_elevation
        return original_depth(result, min_depth_m)

    sea.horizontal_vertical_bin_dataset = lake_binning
    bath.discard_shallow_seabed_bins = lake_depth


def configure_regional_bathymetry(catalog_file, offsets_file):
    import rasterio
    from rasterio.windows import Window
    from pyproj import Transformer
    from scipy.interpolate import RegularGridInterpolator
    from kd_utils import bathy_processing as bath

    catalog_file = Path(catalog_file).resolve()
    catalog = json.loads(catalog_file.read_text())
    datum = json.loads(Path(offsets_file).read_text())
    offset = RegularGridInterpolator((datum['latitude_nodes'], datum['longitude_nodes']),
                                     np.array(datum['offsets_m']), bounds_error=True)
    patches = [(p, RegularGridInterpolator((p['latitude_nodes'], p['longitude_nodes']),
                                           np.array(p['offsets_m']), bounds_error=True))
               for p in datum.get('patches', [])]
    original_query = bath.query_gebco_seafloor_elevation

    def datum_offsets(points):
        values = offset(points)
        for patch, model in patches:
            use = ((points[:, 0] >= patch['latitude_nodes'][0]) &
                   (points[:, 0] <= patch['latitude_nodes'][-1]) &
                   (points[:, 1] >= patch['longitude_nodes'][0]) &
                   (points[:, 1] <= patch['longitude_nodes'][-1]))
            if use.any():
                values[use] = model(points[use])
        return values

    def native_values(src, lon, lat):
        transform = Transformer.from_crs('EPSG:4326', src.crs, always_xy=True)
        x, y = transform.transform(lon, lat)
        inv = ~src.transform
        col = np.floor(inv.a*x + inv.b*y + inv.c).astype('int64')
        row = np.floor(inv.d*x + inv.e*y + inv.f).astype('int64')
        inside = (row >= 0) & (row < src.height) & (col >= 0) & (col < src.width)
        answer = np.full(len(lon), np.nan)
        ids = np.flatnonzero(inside)
        if not len(ids):
            return answer
        nb = (src.width + 511) // 512
        blocks = (row[ids] // 512)*nb + col[ids] // 512
        order = np.argsort(blocks, kind='stable')
        ids, blocks = ids[order], blocks[order]
        edges = np.r_[0, np.flatnonzero(np.diff(blocks)) + 1, len(ids)]
        for a, b in zip(edges[:-1], edges[1:]):
            use = ids[a:b]
            rr, cc = int(row[use[0]] // 512)*512, int(col[use[0]] // 512)*512
            z = src.read(1, window=Window(cc, rr, min(512, src.width-cc),
                                         min(512, src.height-rr)), masked=True)
            answer[use] = z[row[use]-rr, col[use]-cc].astype('float64').filled(np.nan)
        return answer

    def regional_query(photons, paths):
        dataset = original_query(photons, paths)
        if dataset.empty:
            return dataset
        lon, lat = dataset.longitude.to_numpy(float), dataset.latitude.to_numpy(float)
        bed = dataset.seafloor_elevation.to_numpy(float).copy()
        source = np.full(len(dataset), 'original_GEBCO', dtype=object)
        for record in catalog:
            path = Path(record['path'])
            if not path.is_absolute():
                path = catalog_file.parent / path
            with rasterio.open(path) as raster:
                values = native_values(raster, lon, lat)
            good = np.isfinite(values)
            if good.any():
                bed[good] = values[good] + datum_offsets(np.column_stack([lat[good], lon[good]]))
                source[good] = record['label']
        dataset['seafloor_elevation'] = bed
        dataset['regional_bathy_source'] = source
        return dataset

    bath.query_gebco_seafloor_elevation = regional_query
