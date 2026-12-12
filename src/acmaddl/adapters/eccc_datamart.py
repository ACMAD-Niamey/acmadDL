"""Adapter for ECCC's MSC Datamart CanSIPS archive (acmadDL #31, work item 2).

Environment and Climate Change Canada posts CanSIPS, its contribution to the
NMME, on the MSC Datamart on the last day of the month before the start:
eight days before the NMME delivery reaches IRI and CPC on the 8th. The archive
(https://dd.weather.gc.ca/today/model_cansips/100km/) holds the operational
forecasts from July 2024, the first CanSIPS-IC4 start (the directories back to
July 2023 are the previous system, with 20 members), and the IC4 hindcast for
1990-2020 rebuilt in July 2024. There is no start for 2021-01 to 2024-06.

Layout: one GRIB2 file per variable x start x lead::

    forecast/{YYYY}/{MM}/{YYYYMM}_MSC_CanSIPS_{Var}_LatLon1.0_P{LL}M.grib2
    hindcast/{YYYY}/{MM}/{YYYYMM}_MSC_CanSIPS-Hindcast_{Var}_LatLon1.0_P{LL}M.grib2

``P00M`` is the start month itself (its monthly mean), ``P11M`` the twelfth
month. ``{Var}`` is the catalog's ``path_name`` (``AirTemp_AGL-2m``,
``PrecipRate_Sfc``, ``WaterTemp_Sfc``); ``native_name`` is the cfgrib short
name inside the file (``avg_2t``, ``prate``, ``avg_sst``). Each file carries
all 40 members of one monthly mean, about 3.6 MB.

The grid is 1 degree with cell centres on the half degree (-89.5..89.5,
0.5..359.5). The IRI/CCSR copy of the same runs is on integer nodes, so the two
routes carry the same ensemble (same members in the same order: anomaly
correlation 0.99 per member on the December 2026 and January 1990 starts,
ensemble-mean correlation 0.9997) but are not bit-identical.

The adapter resolves the requested (year, init month) starts, downloads the
files of the target season's leads in parallel, decodes each with cfgrib (one at
a time: ecCodes is not thread-safe), crops to the region, averages the leads
and hands ``S/M/Y/X`` to the normalize layer like the other NMME adapters.
"""
import os
import shutil
import tempfile
import threading
import urllib.error
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import xarray as xr

from .base import AdapterBase
from ._robust import _DEFAULT_MAX_RETRIES, _DEFAULT_RETRY_BACKOFF, _with_retry
from ..normalize import select_lon

_MAX_WORKERS = 6
_N_LEADS = 12
# ecCodes keeps global state; decode one file at a time.
_GRIB_LOCK = threading.Lock()


def _parse_month(text):
    """'2024-07' -> (2024, 7)."""
    y, m = str(text).split("-")[:2]
    return int(y), int(m)


def _stream_for(product_config, year, month):
    """Which Datamart tree holds the (year, month) start: 'hindcast',
    'forecast', or None when the archive has no such start.

    The hindcast tree covers ``grid.hindcast_range`` whole years. The forecast
    tree starts at ``forecast_from`` (a 'YYYY-MM'; the first start of the
    current system) when the catalog gives one, else at ``grid.forecast_range``.
    """
    grid = product_config.get("grid") or {}
    hr = grid.get("hindcast_range")
    if hr and hr[0] <= year <= hr[1]:
        return "hindcast"
    forecast_from = product_config.get("forecast_from")
    if forecast_from:
        return "forecast" if (year, month) >= _parse_month(forecast_from) else None
    fr = grid.get("forecast_range")
    if fr and year >= fr[0] and (fr[1] is None or year <= fr[1]):
        return "forecast"
    return None


def _file_url(base, stream, year, month, path_var, lead):
    tag = "CanSIPS" if stream == "forecast" else "CanSIPS-Hindcast"
    return (f"{base}/{stream}/{year:04d}/{month:02d}/"
            f"{year:04d}{month:02d}_MSC_{tag}_{path_var}_LatLon1.0_P{lead:02d}M.grib2")


def _download(url, dest, max_retries, backoff, verbose):
    def go():
        with urllib.request.urlopen(url, timeout=120) as resp, open(dest, "wb") as fh:
            shutil.copyfileobj(resp, fh)
        return dest
    return _with_retry(go, max_retries, backoff,
                       label=f"Datamart {os.path.basename(url)}", verbose=verbose)


def _open_grib(path, native):
    """Load one Datamart GRIB2 as a DataArray(M, Y, X), eagerly."""
    with _GRIB_LOCK:
        ds = xr.open_dataset(path, engine="cfgrib", decode_timedelta=False,
                             backend_kwargs={"indexpath": ""})
        try:
            name = native if native in ds else None
            if name is None:
                data_vars = list(ds.data_vars)
                if len(data_vars) != 1:
                    raise ValueError(
                        f"{os.path.basename(path)}: expected variable {native!r}, "
                        f"found {data_vars}")
                name = data_vars[0]
            da = ds[name].load()
        finally:
            ds.close()
    da = da.rename({"number": "M", "latitude": "Y", "longitude": "X"})
    da = da.drop_vars([c for c in da.coords if c not in ("M", "Y", "X")])
    return da


def _iter(items, desc, enabled):
    if not enabled:
        return items
    try:
        from tqdm.auto import tqdm
        return tqdm(items, desc=desc, total=len(items) if hasattr(items, "__len__") else None)
    except Exception:
        return items


class ECCCDatamartAdapter(AdapterBase):
    def fetch_data(self, product_config, variable, date_range=None, region=None):
        var_cfg = product_config["variables"][variable]
        native = var_cfg["native_name"]
        path_var = var_cfg["path_name"]
        verbose = product_config.get("_verbose", True)
        progress = product_config.get("_progress", True)
        allow_partial = bool(product_config.get("_allow_partial"))
        max_retries = int(product_config.get("_max_retries", _DEFAULT_MAX_RETRIES))
        retry_backoff = float(product_config.get("_retry_backoff", _DEFAULT_RETRY_BACKOFF))
        base = product_config["source_url"].rstrip("/")
        if not date_range:
            raise ValueError(
                "the Datamart route enumerates one file per start: pass init= or "
                "hindcast= so the years are known.")
        y0, y1 = date_range
        months = list(product_config.get("init_months") or range(1, 13))
        leads = product_config.get("target_lead_months")
        # fetch() numbers leads from 1 at the init month; Datamart from P00M.
        lead_idx = [int(m) - 1 for m in leads] if leads else list(range(_N_LEADS))

        starts, absent = [], []
        for year in range(y0, y1 + 1):
            for month in months:
                stream = _stream_for(product_config, year, month)
                if stream is None:
                    absent.append(f"{year:04d}-{month:02d}")
                else:
                    starts.append((year, month, stream))
        if absent:
            grid = product_config.get("grid") or {}
            msg = (f"Datamart has no CanSIPS-IC4 start for {', '.join(absent[:6])}"
                   f"{', ...' if len(absent) > 6 else ''}: the archive holds the hindcast "
                   f"{grid.get('hindcast_range')} and the operational forecasts from "
                   f"{product_config.get('forecast_from') or grid.get('forecast_range')}. "
                   "Use source=\"iri\" for those years, or allow_partial=True to skip them.")
            if not allow_partial:
                raise FileNotFoundError(msg)
            warnings.warn(f"skipping (allow_partial=True): {msg}", stacklevel=2)
        if not starts:
            raise ValueError(f"no Datamart start in {y0}-{y1} for init months {months}")

        jobs = [(year, month, stream, lead)
                for year, month, stream in starts for lead in lead_idx]
        if verbose:
            print(f"[acmaddl:eccc_datamart] {len(jobs)} files: {len(starts)} start(s) x "
                  f"{len(lead_idx)} lead(s) from {base}")

        fields = {}
        failed = {}
        tmpdir = tempfile.mkdtemp(prefix="acmaddl-datamart-")
        try:
            with ThreadPoolExecutor(max_workers=min(_MAX_WORKERS, len(jobs))) as pool:
                futures = {}
                for year, month, stream, lead in jobs:
                    url = _file_url(base, stream, year, month, path_var, lead)
                    dest = os.path.join(tmpdir, os.path.basename(url))
                    fut = pool.submit(_download, url, dest, max_retries, retry_backoff, verbose)
                    futures[fut] = (year, month, lead, url)
                for fut in _iter(as_completed(futures), "Datamart GRIB2", progress):
                    year, month, lead, url = futures[fut]
                    try:
                        path = fut.result()
                    except urllib.error.HTTPError as e:
                        if allow_partial:
                            failed[(year, month)] = f"{url}: HTTP {e.code}"
                            continue
                        raise FileNotFoundError(f"Datamart file missing: {url} (HTTP {e.code})") from e
                    da = _open_grib(path, native)
                    os.remove(path)
                    fields[(year, month, lead)] = self._crop(da, region)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

        if failed:
            warnings.warn("skipping (allow_partial=True) starts with missing files: "
                          + "; ".join(f"{y:04d}-{m:02d} ({why})" for (y, m), why in failed.items()),
                          stacklevel=2)
            starts = [s for s in starts if (s[0], s[1]) not in failed]
            if not starts:
                raise FileNotFoundError("every requested Datamart start had a missing file")

        per_start, s_values = [], []
        for year, month, stream in starts:
            da = xr.concat([fields[(year, month, lead)] for lead in lead_idx], dim="L")
            da = da.assign_coords(L=np.array(lead_idx, dtype="int64"))
            if leads:
                # the other NMME adapters collapse the season's leads inside the
                # cached call too (see fetch._fetch_raw_cached)
                da = da.mean("L", keep_attrs=True)
            per_start.append(da)
            s_values.append(np.datetime64(f"{year:04d}-{month:02d}-01", "ns"))
        sizes = {int(d.sizes["M"]) for d in per_start}
        if len(sizes) > 1:
            raise ValueError(f"Datamart starts disagree on the member count {sorted(sizes)}; "
                             "a request must not straddle a system change.")
        out = xr.concat(per_start, dim="S").assign_coords(S=("S", np.array(s_values)))
        out = out.transpose("S", "M", *(["L"] if "L" in out.dims else []), "Y", "X")
        ds = out.to_dataset(name=native)
        if failed:
            ds.attrs["missing_starts"] = ", ".join(f"{y:04d}-{m:02d}" for y, m in sorted(failed))
        return ds

    @staticmethod
    def _crop(da, region):
        """Wrap longitude to [-180, 180] and crop to the bbox, as the CCSR adapter does."""
        x = da["X"].values
        if np.nanmax(x) > 180.0:
            da = da.assign_coords(X=(((x + 180.0) % 360.0) - 180.0)).sortby("X")
        da = da.sortby("Y")
        if region:
            lat_s, lat_n, lon_w, lon_e = region
            da = da.sel(Y=slice(lat_s, lat_n))
            da = select_lon(da, lon_w, lon_e, lon_name="X")
        return da

    def health_check(self, product_config, probe_remote=False):
        url = product_config.get("source_url")
        if not url:
            return {"healthy": False, "kind": "config",
                    "message": "Missing source_url in Datamart product config.",
                    "probe_remote": bool(probe_remote)}
        missing = [v for v, cfg in (product_config.get("variables") or {}).items()
                   if not cfg.get("path_name")]
        if missing:
            return {"healthy": False, "kind": "config",
                    "message": f"Datamart variables need a path_name: {missing}",
                    "probe_remote": bool(probe_remote)}
        if not probe_remote:
            return {"healthy": True, "kind": "config",
                    "message": "Datamart adapter config is valid.",
                    "probe_remote": False}
        grid = product_config.get("grid") or {}
        hr = grid.get("hindcast_range") or [1990, 2020]
        probe_cfg = next(iter(product_config["variables"].values()))
        probe = _file_url(url.rstrip("/"), "hindcast", hr[0], 1, probe_cfg["path_name"], 0)
        try:
            req = urllib.request.Request(probe, method="HEAD")
            with urllib.request.urlopen(req, timeout=30) as resp:
                size = resp.headers.get("Content-Length")
            return {"healthy": True, "kind": "remote",
                    "message": f"Datamart file reachable ({size} bytes): {probe}",
                    "probe_remote": True}
        except Exception as e:
            return {"healthy": False, "kind": "remote",
                    "message": f"Datamart probe failed: {e}", "probe_remote": True}
