"""CPC raw big-endian GrADS binary grids (monthly or daily), native (no IRIDL).

CPC serves some legacy merged-analysis products (e.g. CAMS-OPI v0208) only as raw
GrADS "template" binaries on its public FTP/HTTP, one file per month, holding N
float32 fields on a fixed lon/lat grid with a sentinel UNDEF. This adapter reads
that format natively so those products need no IRI Data Library dependency.

Catalog config (see obs/cams-opi):
    adapter: cpc_binary
    source_url: <directory URL>
    file_pattern: "cams_opi_merged.{year}{month:02d}"   # one file per month
    binary: {nx, ny, x0, dx, y0, dy, n_fields, dtype: ">f4", undef: -999.0}
    variables:
        precip: {native_name: prcp, field_index: 3, units, target_units}

`field_index` selects which of the file's N sequential fields is the variable
(CAMS-OPI: 3 = `comb`, the blended CAMS+OPI merged precip = IRIDL's .mean/.prcp).
Older months may be gzip-compressed (`.gz`); both are tried.

Daily products (see obs/arc2-daily, obs/rfe2-daily): a `{day...}` field in
`file_pattern` switches to one file per calendar day, e.g.
"daily_clim.bin.{year}{month:02d}{day:02d}.gz". Every day of the requested years
is enumerated (pruned to `init_months`, i.e. fetch(months=...)), never later than
yesterday (UTC), and each grid is stamped with its date. A day the server does not
have (HTTP 404, a tiny body) or whose grid is entirely UNDEF (how ARC2 marks the
days in its ARC2_missing_dates.txt) is left out rather than failing the pull, and
listed in ``ds.attrs["missing_dates"]`` (ISO dates) so a caller can tell an
incomplete period apart. Any other failure (timeout, 5xx) is retried and then
raises, unless the caller passed allow_partial=True, in which case that day is
listed as missing too. Downloads run `max_workers` at a time (default 2 for daily,
8 for monthly).
"""
from __future__ import annotations

import calendar
import gzip
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import xarray as xr

from .base import AdapterBase
from ._robust import _DEFAULT_MAX_RETRIES, _DEFAULT_RETRY_BACKOFF, _with_retry, user_agent
from ..normalize import select_lon

_DEFAULT_LAG_MONTHS = 2
_MONTHLY_MAX_WORKERS = 8
# A daily pull is ~30 files per month requested, against a public NOAA FTP
# mirror: keep the default concurrency low.
_DAILY_MAX_WORKERS = 2
# Without hindcast=, a daily product returns this many trailing days.
_DEFAULT_DAYS = 10
_TIMEOUT = 60


def _layout(product_config):
    b = product_config["binary"]
    nx, ny, nfld = int(b["nx"]), int(b["ny"]), int(b["n_fields"])
    lat = b["y0"] + b["dy"] * np.arange(ny)
    lon = b["x0"] + b["dx"] * np.arange(nx)
    return nx, ny, nfld, b.get("dtype", ">f4"), float(b.get("undef", -999.0)), lat, lon


def _max_workers(product_config, default):
    """Concurrent downloads for this product.

    The catalog's ``max_workers`` (the key the http adapter reads too) wins, then
    a caller-injected ``_max_workers``, then the cadence default.
    """
    cap = product_config.get("max_workers", product_config.get("_max_workers"))
    return max(1, int(default if cap is None else cap))


def _daily_dates(date_range, months, today):
    """The calendar days a daily fetch requests, oldest first.

    Every day of ``date_range``'s years, restricted to ``months`` when given,
    and never later than the day before ``today`` (the latest a daily feed can
    have published). Without a range: the trailing ``_DEFAULT_DAYS`` days.
    """
    last = today - timedelta(days=1)
    if not date_range:
        days = [last - timedelta(days=k) for k in range(_DEFAULT_DAYS - 1, -1, -1)]
        return [d for d in days if not months or d.month in months]
    y0, y1 = date_range
    out = []
    for y in range(int(y0), int(y1) + 1):
        for m in sorted(months or range(1, 13)):
            for d in range(1, calendar.monthrange(y, m)[1] + 1):
                day = date(y, m, d)
                if day > last:
                    return out
                out.append(day)
    return out


def _cropper(lat, lon, region):
    """``(crop, lat, lon)``: the monthly path's region crop, planned once.

    ``crop`` applies it to one 2-D field, so a long daily pull holds only the
    cropped cells of each day rather than ~2.4 MB full-domain grids.
    """
    if not region:
        return (lambda f: f), lat, lon
    lat_s, lat_n, lon_w, lon_e = region
    idx = xr.Dataset({"ilat": ("lat", np.arange(lat.size)), "ilon": ("lon", np.arange(lon.size))},
                     coords={"lat": lat, "lon": lon})
    idx = idx.sortby("lat").sel(lat=slice(lat_s - 1.0, lat_n + 1.0))
    idx = select_lon(idx, lon_w, lon_e, lon_name="lon")
    ilat, ilon = idx["ilat"].values, idx["ilon"].values
    return (lambda f: f[np.ix_(ilat, ilon)]), idx["lat"].values, idx["lon"].values


def _get(url):
    """Gunzipped body of ``url``; None if the server does not have it (404/410,
    or a tiny body). Any other failure raises, for the caller to retry."""
    req = urllib.request.Request(url, headers={"User-Agent": user_agent()})
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as e:
        if e.code in (404, 410):
            return None
        raise
    if len(raw) < 100:          # FTP 404/partial bodies are tiny HTML/text
        return None
    return gzip.decompress(raw) if url.endswith(".gz") else raw


class _Skipped(RuntimeError):
    """A day not requested because an earlier day of a strict pull had failed."""


class CPCBinaryAdapter(AdapterBase):
    def fetch_data(self, product_config, variable, date_range=None, region=None):
        if "{day" in product_config["file_pattern"]:
            return self._fetch_daily(product_config, variable, date_range, region)

        nx, ny, nfld, dtype, undef, lat, lon = _layout(product_config)
        var_cfg = product_config["variables"][variable]
        fld = int(var_cfg["field_index"])
        native = var_cfg.get("native_name", variable)
        base = product_config["source_url"].rstrip("/")
        pattern = product_config["file_pattern"]
        verbose = product_config.get("_verbose", True)

        if date_range:
            y0, y1 = date_range
        else:
            recent = pd.Timestamp.today() - pd.DateOffset(months=_DEFAULT_LAG_MONTHS)
            y0 = y1 = recent.year
        months = [(y, m) for y in range(y0, y1 + 1) for m in range(1, 13)]

        def one(ym):
            y, m = ym
            data = self._download(f"{base}/{pattern.format(year=y, month=m)}")
            if data is None:
                return None
            arr = np.frombuffer(data, dtype=dtype)
            if arr.size < nfld * ny * nx:
                return None
            f = arr.reshape(nfld, ny, nx)[fld].astype("float32").copy()
            f[f <= undef + 1e-3] = np.nan
            return np.datetime64(f"{y:04d}-{m:02d}"), f

        if verbose:
            print(f"[acmaddl:cpc_binary] fetching {len(months)} monthly grids from {base}")
        workers = _max_workers(product_config, _MONTHLY_MAX_WORKERS)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            recs = [r for r in ex.map(one, months) if r is not None]
        recs.sort(key=lambda r: r[0])
        if not recs:
            raise RuntimeError(f"cpc_binary: no files found for {y0}-{y1} at {base}/{pattern}")
        times = np.array([t for t, _ in recs])
        cube = np.stack([a for _, a in recs])
        ds = xr.Dataset({native: (("time", "lat", "lon"), cube)},
                        coords={"time": times, "lat": lat, "lon": lon})
        if region:
            lat_s, lat_n, lon_w, lon_e = region
            ds = ds.sortby("lat").sel(lat=slice(lat_s - 1.0, lat_n + 1.0))
            ds = select_lon(ds, lon_w, lon_e, lon_name="lon")
        return ds.load()

    def _fetch_daily(self, product_config, variable, date_range, region, today=None):
        nx, ny, nfld, dtype, undef, lat, lon = _layout(product_config)
        var_cfg = product_config["variables"][variable]
        fld = int(var_cfg.get("field_index", 0))
        native = var_cfg.get("native_name", variable)
        base = product_config["source_url"].rstrip("/")
        pattern = product_config["file_pattern"]
        verbose = product_config.get("_verbose", True)
        allow_partial = bool(product_config.get("_allow_partial", False))
        max_retries = int(product_config.get("_max_retries", _DEFAULT_MAX_RETRIES))
        backoff = float(product_config.get("_retry_backoff", _DEFAULT_RETRY_BACKOFF))

        today = today or datetime.now(timezone.utc).date()
        days = _daily_dates(date_range, product_config.get("init_months"), today)
        if not days:
            raise ValueError(
                f"cpc_binary: nothing to fetch for {date_range} (months "
                f"{product_config.get('init_months')}): a daily feed has nothing "
                f"after yesterday ({today - timedelta(days=1)})."
            )
        crop, out_lat, out_lon = _cropper(lat, lon, region)
        # Set on the first hard failure of a strict pull, so the days not yet
        # started are skipped instead of sending thousands more requests.
        stop = threading.Event()

        def one(day):
            if stop.is_set():
                return day, None, _Skipped("not requested after an earlier failure")
            url = f"{base}/{pattern.format(year=day.year, month=day.month, day=day.day)}"
            try:
                data = _with_retry(lambda: self._download(url, strict=True),
                                   max_retries, backoff, label=f"cpc_binary {url}",
                                   verbose=verbose)
                if data is None:
                    return day, None, None
                arr = np.frombuffer(data, dtype=dtype)
                if arr.size != nfld * ny * nx:
                    raise ValueError(
                        f"{url} holds {arr.size} values; the catalog's binary block "
                        f"expects n_fields*ny*nx = {nfld}*{ny}*{nx} = {nfld * ny * nx}")
                f = arr.reshape(nfld, ny, nx)[fld].astype("float32")
                f[f <= undef + 1e-3] = np.nan
                if np.isnan(f).all():
                    return day, None, None      # the source's own "missing day" marker
                return day, crop(f), None
            except Exception as e:
                if not allow_partial:
                    stop.set()
                return day, None, e

        workers = _max_workers(product_config, _DAILY_MAX_WORKERS)
        if verbose:
            print(f"[acmaddl:cpc_binary] fetching {len(days)} daily grids "
                  f"({days[0]}..{days[-1]}) from {base} (workers={workers})")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(one, days))

        failures = [(d, e) for d, _, e in results if e is not None]
        if failures and not allow_partial:
            first = next((f for f in failures if not isinstance(f[1], _Skipped)), failures[0])
            raise RuntimeError(
                f"cpc_binary: {len(failures)}/{len(days)} daily file(s) failed; refusing "
                f"to return partial data (pass allow_partial=True to fetch() to "
                f"override). First failure: {first[0]}: {first[1]}"
            ) from first[1]
        for d, e in failures:
            print(f"[acmaddl:cpc_binary] {d}: {e} (left out, allow_partial=True)")

        recs = [(d, f) for d, f, _ in results if f is not None]
        missing = [d.isoformat() for d, f, _ in results if f is None]
        if not recs:
            raise RuntimeError(
                f"cpc_binary: none of the {len(days)} daily files for "
                f"{days[0]}..{days[-1]} exist at {base}/{pattern}")
        if missing and verbose:
            shown = ", ".join(missing[:5]) + (", ..." if len(missing) > 5 else "")
            print(f"[acmaddl:cpc_binary] {len(missing)} of {len(days)} day(s) "
                  f"missing: {shown} (see ds.attrs['missing_dates'])")
        times = np.array([pd.Timestamp(d).to_datetime64() for d, _ in recs],
                         dtype="datetime64[ns]")
        ds = xr.Dataset({native: (("time", "lat", "lon"), np.stack([f for _, f in recs]))},
                        coords={"time": times, "lat": out_lat, "lon": out_lon})
        ds.attrs["missing_dates"] = missing
        return ds

    @staticmethod
    def _download(url, strict=False):
        """Raw (gunzipped) bytes of ``url``, or None when the file is not there.

        The plain name is tried first, then ``.gz``. With ``strict`` (the daily
        path) a URL already ending in ``.gz`` is fetched once and gunzipped,
        only an HTTP 404/410 or a tiny body counts as "not there", and any other
        failure raises so it can be retried rather than recorded as a missing
        day. Without it (monthly, unchanged), any failure counts as "not there".
        """
        if strict:
            for u in ([url] if url.endswith(".gz") else [url, url + ".gz"]):
                data = _get(u)
                if data is not None:
                    return data
            return None
        for u, gz in ((url, False), (url + ".gz", True)):
            try:
                raw = urllib.request.urlopen(u, timeout=60).read()
                if len(raw) < 100:        # FTP 404/partial bodies are tiny HTML/text
                    continue
                return gzip.decompress(raw) if gz else raw
            except Exception:
                continue
        return None

    def health_check(self, product_config, probe_remote=False):
        return {"healthy": True, "kind": "config",
                "message": "cpc_binary adapter config present.", "probe_remote": bool(probe_remote)}
