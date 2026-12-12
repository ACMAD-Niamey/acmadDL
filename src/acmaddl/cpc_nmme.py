"""ACMAD/CPC pre-formatted NMME seasonal predictors — native, no IRIDL.

CPC publishes the NMME seasonal outlooks as ready-made CPT-format text on its public FTP
(ftp.cpc.ncep.noaa.gov/International/nmme/seasonal_nmme_{hindcast,forecast}_in_cpt_format),
one file per model x variable x IC-month x target-lead. These are exactly the files ACMAD's
operational pipeline ingests, so using them reproduces ACMAD's predictor inputs bit-for-bit
(verified max-abs-diff 0.0) with no IRI Data Library dependency.

Each file is a global 1deg seasonal field already aggregated to the target season: the
hindcast holds one field per training year, the forecast holds the target year. That is a
different data model from the raw NMME adapters (which fetch monthly output and aggregate),
so this is a small self-contained module rather than a fetch()/assemble() adapter. Use it
directly for the CCA predictor:

    hc, fc = acmaddl.cpc_nmme_predictor("cmc1", "sst", region=[-35,35,0,360],
                                        target="ASO", hindcast=(1991,2020), forecast_year=2026)
    # hc: (year, member, lat, lon); fc: (year=[2026], member, lat, lon) -- ready for deepscale

Models are ACMAD's roster names as CPC files them: cfsv2, cmc1, cmc2, nasa, ncar_ccsm4,
ncar_cesm1, nmme. Variables: sst, precip, tmp2m (``temp`` is accepted for tmp2m). CPC
provides six target seasons per IC month, starting one to six months after it, for every
IC month; the file names carry the target's calendar months (``Julic_8-10`` is ASO from a
July start, ``Julic_11-1`` NDJ) and the target's years (a season that starts in the next
calendar year is labelled by that year: ``Decic_1-3_1992-2021`` for JFM from the 1991-2020
December starts). ``ic`` names the IC month; the default is the month before the season.

CPC also posts the monthly ensemble means as netCDF (``netcdf/{mon}{yyyy}ic/{MODEL}/``,
one file per start year with all twelve target months), from which ``cpc_nmme_ensmean``
builds the same (hindcast, forecast) pair for any season. That is the ensemble-mean
fallback for CCSM4, CESM1, CFSv2 and the CanSIPS components when both NMME mirrors are
down (acmadDL #31). Results cache under the nuthatch root.
"""
from __future__ import annotations

import os
import pickle
import re
import tempfile
import urllib.request

import numpy as np
import xarray as xr

_HOST = "https://ftp.cpc.ncep.noaa.gov/International/nmme"
_HCST = f"{_HOST}/seasonal_nmme_hindcast_in_cpt_format"
_FCST = f"{_HOST}/seasonal_nmme_forecast_in_cpt_format"
_NETCDF = f"{_HOST}/netcdf"

_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_INITIALS = "JFMAMJJASOND"
# CPC's CPT files: the target starts one to six months after the IC month.
_LEADS = range(1, 7)
_CPT_MODELS = ("cfsv2", "cmc1", "cmc2", "nasa", "ncar_ccsm4", "ncar_cesm1", "nmme")
_CPT_VARIABLES = {"sst": "sst", "precip": "precip", "tmp2m": "tmp2m", "temp": "tmp2m"}
# legacy table, kept for reference: target season -> (IC month, lead label)
_SEASON = {"ASO": ("Jul", "8-10"), "SON": ("Aug", "9-11"), "OND": ("Sep", "10-12")}

# netCDF ensemble means: directory name per model, file variable per acmaddl variable
# (units as CPC writes them: prate mm/s, tmp2m K, tmpsfc K).
_NC_MODELS = {
    "ccsm4": "NCAR_CCSM4", "ncar_ccsm4": "NCAR_CCSM4",
    "cesm1": "NCAR_CESM1", "ncar_cesm1": "NCAR_CESM1",
    "cfsv2": "CFSv2",
    "canesm5": "CanESM5", "cmc1": "CanESM5",
    "gem5": "GEM5.2_NEMO", "gem5.2_nemo": "GEM5.2_NEMO", "cmc2": "GEM5.2_NEMO",
    "geoss2s": "NASA_GEOS5v2", "nasa": "NASA_GEOS5v2",
}
_NC_VARIABLES = {
    "precip": ("prate", lambda da: da * 86400.0, "mm/day"),
    "temp": ("tmp2m", lambda da: da - 273.15, "C"),
    "tmp2m": ("tmp2m", lambda da: da - 273.15, "C"),
    "sst": ("tmpsfc", lambda da: da, "K"),
}


def _season_months(target):
    """(start_month, end_month) of a contiguous month-initial season code."""
    code = str(target).upper()
    n = len(code)
    if not (2 <= n <= 12) or any(c not in _INITIALS for c in code):
        raise ValueError(f"Unknown season code {target!r}: expected month initials such as 'ASO'.")
    starts = [i for i in range(12) if (_INITIALS * 2)[i:i + n] == code]
    if len(starts) != 1:
        raise ValueError(f"Season code {target!r} does not name a contiguous month run.")
    return starts[0] + 1, (starts[0] + n - 1) % 12 + 1


def _ic_month(ic, start_month):
    """IC month number from a name ('Jul'), a number (7), or None (the month before the season)."""
    if ic is None:
        return start_month - 1 or 12
    if isinstance(ic, (int, np.integer)):
        if not 1 <= int(ic) <= 12:
            raise ValueError(f"ic must be 1..12, got {ic!r}")
        return int(ic)
    name = str(ic)[:3].title()
    if name not in _MONTHS:
        raise ValueError(f"ic must be a month name or number, got {ic!r}")
    return _MONTHS.index(name) + 1


def season_spec(target, ic=None):
    """``(ic_name, lead_label, start_month, end_month, ic_month)`` for a CPC file name.

    ``lead_label`` is the target's calendar months as CPC writes them (``8-10``,
    ``11-1``). CPC only provides seasons starting one to six months after the IC
    month; anything else raises.
    """
    s, e = _season_months(target)
    icm = _ic_month(ic, s)
    lead = (s - icm) % 12
    if lead not in _LEADS:
        raise ValueError(
            f"CPC has no {target} season from a {_MONTHS[icm - 1]} start: the target must "
            f"begin one to six months after the IC month (this one begins {lead} after).")
    return _MONTHS[icm - 1], f"{s}-{e}", s, e, icm


def _file_years(ic_month, start_month, end_month, y0, y1):
    """The year range in a CPC file name for IC years ``y0..y1``.

    CPC labels the file by the target's calendar years: a season that begins in
    the next calendar year adds one to both ends, one that merely ends past the
    new year adds one to the last year only (``Julic_11-1_1991-2021``).
    """
    return y0 + (1 if start_month < ic_month else 0), y1 + (1 if end_month < ic_month else 0)


def _cpt_urls(model, var, target, hindcast, forecast_year, ic=None):
    """(hindcast_url, forecast_url, ic_name, lead_label) for the CPT text files."""
    if model not in _CPT_MODELS:
        raise ValueError(f"model must be one of {_CPT_MODELS}, got {model!r}")
    if var not in _CPT_VARIABLES:
        raise ValueError(f"variable must be one of {sorted(_CPT_VARIABLES)}, got {var!r}")
    cpc_var = _CPT_VARIABLES[var]
    ic_name, lead, s, e, icm = season_spec(target, ic)
    h0, h1 = _file_years(icm, s, e, hindcast[0], hindcast[1])
    f0, f1 = _file_years(icm, s, e, forecast_year, forecast_year)
    return (f"{_HCST}/{model}_{cpc_var}_hcst_{ic_name}ic_{lead}_{h0}-{h1}.txt",
            f"{_FCST}/{model}_{cpc_var}_fcst_{ic_name}ic_{lead}_{f0}-{f1}.txt",
            ic_name, lead)


def _cache_dir():
    """Pickle-cache directory under ~/.nuthatch/acmaddl/cpc_nmme.

    Created on every call (not at import). Import-time ``makedirs`` is not enough:
    callers may replace ``~/.nuthatch`` after import (e.g. symlink onto a Shared
    Drive in Colab), which drops any dirs created at import and leaves
    ``open(..., "wb")`` failing with FileNotFoundError.
    """
    path = os.path.join(os.path.expanduser("~"), ".nuthatch", "acmaddl", "cpc_nmme")
    os.makedirs(path, exist_ok=True)
    return path


def _parse_cpt(text):
    """CPT v10 gridded text -> DataArray(time, lat, lon); missing (-999) -> NaN."""
    lines = text.splitlines()
    fields, times, i = [], [], 0
    while i < len(lines):
        if lines[i].startswith("cpt:field="):
            attrs = dict(re.findall(r"cpt:(\w+)=([^,]+)", lines[i]))
            nrow, ncol = int(attrs["nrow"]), int(attrs["ncol"])
            lons = np.array([v for v in re.split(r"\s+", lines[i + 1].strip()) if v][:ncol], float)
            data = np.full((nrow, ncol), np.nan); lats = np.empty(nrow)
            for r in range(nrow):
                parts = [v for v in re.split(r"\s+", lines[i + 2 + r].strip()) if v]
                lats[r] = float(parts[0]); row = np.array(parts[1:ncol + 1], float)
                data[r, :len(row)] = row
            data[data <= -998.0] = np.nan
            fields.append(xr.DataArray(data, dims=("lat", "lon"), coords={"lat": lats, "lon": lons}))
            times.append(attrs.get("T", str(len(times))).strip()); i += 2 + nrow
        else:
            i += 1
    da = xr.concat(fields, "time") if len(fields) > 1 else fields[0].expand_dims(time=[times[0]])
    return da.assign_coords(time=times).sortby("lat").sortby("lon")


def _download(url):
    return urllib.request.urlopen(url, timeout=90).read().decode("latin-1", "ignore")


def _fetch_global(model, var, target, hindcast, forecast_year, ic=None):
    hc_url, fc_url, ic_name, lead = _cpt_urls(model, var, target, hindcast, forecast_year, ic)
    key = os.path.join(
        _cache_dir(),
        f"{model}_{var}_{ic_name}_{lead}_{hindcast[0]}-{hindcast[1]}_{forecast_year}.pkl",
    )
    if os.path.exists(key):
        with open(key, "rb") as f:
            d = pickle.load(f)
        return xr.DataArray.from_dict(d["hc"]), xr.DataArray.from_dict(d["fc"])
    hc = _parse_cpt(_download(hc_url))
    fc = _parse_cpt(_download(fc_url))
    hc = hc.rename({"time": "year"}).assign_coords(year=list(range(hindcast[0], hindcast[1] + 1)))
    fc = fc.rename({"time": "year"}).assign_coords(year=[forecast_year])
    with open(key, "wb") as f:
        pickle.dump({"hc": hc.to_dict(), "fc": fc.to_dict()}, f)
    return hc, fc


def _crop(da, region):
    lat_s, lat_n, lon_w, lon_e = region
    da = da.sortby("lat").sortby("lon").sel(lat=slice(lat_s, lat_n))
    if lon_w < 0:                                   # request -180..180; CPC source is 0..360
        da = da.assign_coords(lon=((da.lon + 180) % 360) - 180).sortby("lon")
    if lon_w <= lon_e:
        return da.sel(lon=slice(lon_w, lon_e))
    return da.sel(lon=(da.lon >= lon_w) | (da.lon <= lon_e))     # seam-crossing (e.g. TROP_PAC)


def cpc_nmme_predictor(model, variable, region, target="ASO", hindcast=(1991, 2020),
                       forecast_year=2026, regrid_to=None, ic=None):
    """(hindcast, forecast) CCA-ready predictor from CPC's pre-formatted NMME CPT files.

    `variable` in {'sst','precip','tmp2m'} ('temp' is tmp2m); `region` = [lat_s, lat_n,
    lon_w, lon_e]; `target` any season code CPC serves from the IC month (one to six months
    after it); `ic` the IC month name or number, default the month before the season;
    `forecast_year` the IC year of the forecast; `regrid_to` a DataArray (lat/lon) to
    interpolate onto (e.g. the predictand grid). Returns fields with a singleton `member`
    dim so deepscale's ensemble-mean is a no-op (CPC fields are already ensemble means)."""
    hc, fc = _fetch_global(model, variable, target, hindcast, forecast_year, ic)
    hc, fc = _crop(hc, region), _crop(fc, region)
    if regrid_to is not None:
        hc = hc.interp(lat=regrid_to.lat, lon=regrid_to.lon)
        fc = fc.interp(lat=regrid_to.lat, lon=regrid_to.lon)
    return hc.expand_dims(member=[0]), fc.expand_dims(member=[0])


# ---- netCDF monthly ensemble means --------------------------------------------------

_MONTHS_SINCE = re.compile(r"months since (\d{4})-(\d{1,2})")


def _decode_target_months(units, values):
    """Calendar month (1..12) of each 'months since YYYY-MM-DD' target value."""
    m = _MONTHS_SINCE.search(units or "")
    if not m:
        raise ValueError(f"expected 'months since YYYY-MM' target units, got {units!r}")
    base = int(m.group(1)) * 12 + int(m.group(2)) - 1
    return (base + np.rint(np.asarray(values, dtype=float)).astype("int64")) % 12 + 1


def _nc_url(model_dir, nc_var, ic_month, ic_year, start_year):
    return (f"{_NETCDF}/{_MONTHS[ic_month - 1].lower()}{ic_year}ic/{model_dir}/"
            f"{model_dir}.{nc_var}.{start_year:04d}{ic_month:02d}.ENSMEAN.fcst.nc")


def _open_nc(url):
    """Download one CPC netCDF file and return it loaded (decode_times off)."""
    fd, path = tempfile.mkstemp(suffix=".nc", prefix="acmaddl-cpc-")
    os.close(fd)
    try:
        with urllib.request.urlopen(url, timeout=120) as resp, open(path, "wb") as fh:
            fh.write(resp.read())
        with xr.open_dataset(path, decode_times=False) as ds:
            return ds.load()
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def _season_mean_from_nc(ds, months):
    """Mean of the ``fcst`` field over the target months of the season."""
    target_months = _decode_target_months(ds["target"].attrs.get("units"), ds["target"].values)
    keep = np.isin(target_months, months)
    if keep.sum() != len(months):
        raise ValueError(f"file holds target months {target_months.tolist()}, "
                         f"season needs {months}")
    da = ds["fcst"].isel(target=np.where(keep)[0]).mean("target")
    if "initial_time" in da.dims:
        da = da.isel(initial_time=0, drop=True)
    return da.drop_vars([c for c in da.coords if c not in ("lat", "lon")])


def cpc_nmme_ensmean(model, variable, region, init, target, hindcast=(1991, 2020),
                     regrid_to=None):
    """(hindcast, forecast) ensemble-mean predictor from CPC's NMME netCDF directory.

    `model`: a CPC directory name (``NCAR_CCSM4``, ``NCAR_CESM1``, ``CFSv2``, ``CanESM5``,
    ``GEM5.2_NEMO``) or an alias (``ccsm4``, ``cesm1``, ``cfsv2``, ``canesm5``/``cmc1``,
    ``gem5``/``cmc2``). `variable` in {'precip' (mm/day), 'temp' (C), 'sst' (surface
    temperature, K)}. `init` the forecast start as 'YYYY-MM'; the directory of that cycle
    holds every start year of the same calendar month, so the hindcast comes from it too.
    `target` any season code; the twelve target months of each file cover seasons that end
    within a year of the start. Returns (year, member, lat, lon) pairs like
    ``cpc_nmme_predictor``; years are the IC years. One ~3 MB global file per year."""
    model_dir = _NC_MODELS.get(str(model).lower(), model)
    if variable not in _NC_VARIABLES:
        raise ValueError(f"variable must be one of {sorted(_NC_VARIABLES)}, got {variable!r}")
    nc_var, convert, units = _NC_VARIABLES[variable]
    ic_year, ic_month = (int(x) for x in str(init).split("-")[:2])
    s, e = _season_months(target)
    months = list(range(s, e + 1)) if s <= e else list(range(s, 13)) + list(range(1, e + 1))
    key = os.path.join(_cache_dir(),
                       f"nc_{model_dir}_{variable}_{ic_year}{ic_month:02d}_{target}_"
                       f"{hindcast[0]}-{hindcast[1]}.pkl")
    if os.path.exists(key):
        with open(key, "rb") as f:
            d = pickle.load(f)
        hc, fc = xr.DataArray.from_dict(d["hc"]), xr.DataArray.from_dict(d["fc"])
    else:
        years = list(range(hindcast[0], hindcast[1] + 1))
        fields = []
        for year in years + [ic_year]:
            ds = _open_nc(_nc_url(model_dir, nc_var, ic_month, ic_year, year))
            fields.append(_season_mean_from_nc(ds, months))
        stack = xr.concat(fields, "year").assign_coords(year=years + [ic_year])
        stack = convert(stack).sortby("lat").sortby("lon")
        stack.attrs["units"] = units
        hc, fc = stack.sel(year=years), stack.sel(year=[ic_year])
        with open(key, "wb") as f:
            pickle.dump({"hc": hc.to_dict(), "fc": fc.to_dict()}, f)
    hc, fc = _crop(hc, region), _crop(fc, region)
    if regrid_to is not None:
        hc = hc.interp(lat=regrid_to.lat, lon=regrid_to.lon)
        fc = fc.interp(lat=regrid_to.lat, lon=regrid_to.lon)
    return hc.expand_dims(member=[0]), fc.expand_dims(member=[0])
