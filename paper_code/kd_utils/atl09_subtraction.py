"""The manuscript's ATL09 subtraction, shared by all histogram fit paths.

Raw photons are never randomly deleted to represent background. A real-valued
expected count is subtracted from each depth bin before log transformation.
Existing fitters already exclude nonpositive counts; no positive floor is added.
"""
import numpy as np
import pandas as pd
from kd_utils.SolarBckgrd.atl09_backg_c import bkg_per_hist_bin

BACKGROUND_COLUMN='atl09_background_per_hist_bin'

def histogram_from_photons(group):
    hc=group['height_bins'].value_counts().sort_index()
    bc=hc.index.astype(float)
    hist=pd.DataFrame({'zdepth':bc.max()-bc,'photon_counts':hc.values})
    if BACKGROUND_COLUMN in group:
        b=group[BACKGROUND_COLUMN].to_numpy(float)
        if not len(b) or not np.isfinite(b).all() or (b<0).any() or np.ptp(b)>1e-12:
            raise ValueError('Missing or nonconstant ATL09 subtraction within histogram')
        hist['raw_photon_counts']=hist.photon_counts.to_numpy(float)
        hist['photon_counts']=hist.raw_photon_counts-float(b[0])
        hist['atl09_background_per_hist_bin']=float(b[0])
    return hist

def attach_atl09_background(photons,binned_photons,lookup,vertical_res,horizontal_res):
    """Select median samples within each ORIGINAL bin's latitude range.

    The acquisition layer has already limited ATL09 to the same orbital
    passage, avoiding a second crossing of the same latitude in that orbit.
    """
    rows=[]
    for (beam,bin_id),g in binned_photons.groupby(['beam_id','lat_bins'],observed=True):
        if beam not in lookup or lookup[beam].empty:
            raise ValueError(f'Missing ATL09 data for {beam}; no uncorrected fallback')
        a=lookup[beam]
        a=a[np.isfinite(a.latitude)&np.isfinite(a.backg_c)&a.backg_c.ge(0)&a.backg_c.lt(1e30)]
        lo,hi=float(g.latitude.min()),float(g.latitude.max())
        within=a[a.latitude.between(lo,hi)]
        nearest=within.empty
        if nearest:
            if a.empty:raise ValueError('No valid ATL09 samples')
            within=a.loc[[(a.latitude-(lo+hi)/2).abs().idxmin()]]
        bg=float(within.backg_c.median())
        rows.append(dict(beam_id=beam,lat_bins=int(bin_id),atl09_backg_c=bg,
            atl09_background_per_hist_bin=float(bkg_per_hist_bin(bg,vertical_res,horizontal_res)),
            atl09_samples_used=len(within),atl09_nearest_sample_fallback=nearest,
            histogram_latitude_min=lo,histogram_latitude_max=hi,
            histogram_UTM_northing_min=float(g.lat.min()),histogram_UTM_northing_max=float(g.lat.max()),
            vertical_res_m=vertical_res,horizontal_res_m=horizontal_res))
    diagnostics=pd.DataFrame(rows)
    out=photons.merge(diagnostics[['beam_id','lat_bins',BACKGROUND_COLUMN]],on=['beam_id','lat_bins'],how='left',validate='many_to_one')
    if not out[BACKGROUND_COLUMN].notna().all():raise ValueError('An input histogram has no ATL09 background')
    return out,diagnostics
