"""Calculate Kdph from ATL03 photons using the study settings."""
import argparse
import functools
import inspect
import sys

from kd_cli_config import get_args


def get_study_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--study_profile', choices=['coastal', 'boat', 'inland'], default='coastal')
    parser.add_argument('--lake_input', action='store_true')
    parser.add_argument('--disable_land_mask', action='store_true')
    parser.add_argument('--regional_bathy_catalog')
    parser.add_argument('--vertical_offsets')
    study, remaining = parser.parse_known_args(argv)
    if '--help' in remaining or '-h' in remaining:
        print('Study options: --study_profile {coastal,boat,inland}, --lake_input,\n'
              '  --disable_land_mask, --regional_bathy_catalog FILE, --vertical_offsets FILE\n')
    previous = sys.argv
    try:
        sys.argv = [previous[0]] + remaining
        args = get_args()
    finally:
        sys.argv = previous
    supplied = {option.split('=', 1)[0] for option in remaining if option.startswith('--')}
    defaults = dict(horizontal_res=500, vertical_res=0.25, kd_fit_method='bma',
                    min_decay_range_m=3.0, seafloor_buffer=0.0,
                    subtract_atl09_background=True, enable_ir_ap_filter=True,
                    poisson_weighted=True, coherent_model_selection=True,
                    spatial_window=13, bootstrap_iterations=200, no_plot=True,
                    enable_gebco_filter=study.study_profile != 'inland',
                    min_seabed_depth=0.0 if study.study_profile == 'boat' else 3.0,
                    min_total_photons=0 if study.study_profile == 'boat' else 30)
    for key, value in defaults.items():
        if '--' + key not in supplied:
            setattr(args, key, value)
    if study.study_profile == 'inland':
        if '--photon_height_offset_m' not in supplied:
            parser.error('The inland profile requires --photon_height_offset_m from a known local water-surface height.')
        if args.enable_gebco_filter:
            parser.error('The inland profile does not use ocean GEBCO bathymetry.')
    if study.lake_input and study.study_profile != 'boat':
        parser.error('--lake_input is used with --study_profile boat.')
    if study.lake_input and args.photon_height_offset_m:
        parser.error('Use --lake_input without an additional --photon_height_offset_m.')
    if bool(study.regional_bathy_catalog) != bool(study.vertical_offsets):
        parser.error('Supply both --regional_bathy_catalog and --vertical_offsets.')
    return study, args


def configure_fitter(boat=False):
    """Apply the 1.5-SD tail rule and optional shallow-profile acceptance."""
    from kd_utils import Kd_analysis as analysis
    source = inspect.getsource(analysis.fit_beers_law_bma)
    needle = '2.0 * decay_resid_std'
    if source.count(needle) != 1:
        raise RuntimeError('The Kd fitting source does not match this study version.')
    selected = source.replace(needle, '1.5 * decay_resid_std')
    exec(compile(selected, analysis.__file__, 'exec'), analysis.__dict__)
    if boat:
        analysis.MIN_DEPTH_BINS_FOR_FIT = 2
        fit = analysis.fit_beers_law_bma

        @functools.wraps(fit)
        def shallow_fit(*args, **kwargs):
            bound = inspect.signature(fit).bind(*args, **kwargs)
            bound.arguments['min_total_photons'] = 0
            bound.arguments['min_total_range_m_floor'] = 0.0
            return fit(*bound.args, **bound.kwargs)

        analysis.fit_beers_law_bma = shallow_fit
    return source, selected


def main(argv=None):
    study, args = get_study_args(argv)
    configure_fitter(boat=study.study_profile == 'boat')
    from kd_utils.study_inputs import configure_inputs
    configure_inputs(study)
    import main as pipeline
    pipeline.run_pipeline(args)


if __name__ == '__main__':
    main()
