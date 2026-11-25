import calendar
import os
import re
import shutil
import tempfile
import zipfile
from datetime import date, datetime, timedelta, timezone

import xarray as xr
from .base import AdapterBase
from .._paths import get_tmpdir



# CDS collections with no `download_format` option; requests to these must not
# carry the key. Checked against each collection's form.json (2026-09-15).
NO_DOWNLOAD_FORMAT = frozenset({
    "seasonal-monthly-single-levels",
    "seasonal-original-single-levels",
    "s2s-forecasts",
    "s2s-reforecasts",
})

# Derived daily statistics, computed by CDS from the hourly reanalysis on request.
# Their form.json (checked 2026-11-25) takes ONE year and ONE month per request
# (single-choice widgets), a day list and three statistic keys (daily_statistic,
# time_zone, frequency), and offers neither data_format nor download_format. The
# adapter therefore sends one request per (year, month) and concatenates them;
# the statistic keys come from the entry's `cds_request` block.
DAILY_STATISTICS = frozenset({
    "derived-era5-land-daily-statistics",
})
# Days behind today (UTC) the newest daily statistic is requested. On 2026-11-25
# the collection's constraints.json listed 2026-11-19 as its newest day. A catalog
# `latency_days` overrides it.
_DAILY_LATENCY_DAYS = 6


class CDSAdapter(AdapterBase):
    def health_check(self, product_config, probe_remote=False):
        required = ["cds_dataset", "variables"]
        missing = [k for k in required if k not in product_config]
        if missing:
            return {
                "healthy": False,
                "kind": "config",
                "message": f"Missing required config keys: {missing}",
                "probe_remote": bool(probe_remote),
            }

        if not probe_remote:
            return {
                "healthy": True,
                "kind": "config",
                "message": "CDS adapter config is valid.",
                "probe_remote": False,
            }

        try:
            import cdsapi

            cdsapi.Client()
            return {
                "healthy": True,
                "kind": "remote",
                "message": "CDS client initialized successfully.",
                "probe_remote": True,
            }
        except Exception as e:
            return {
                "healthy": False,
                "kind": "remote",
                "message": f"CDS client init failed: {e}",
                "probe_remote": True,
            }

    def fetch_data(self, product_config, variable, date_range=None, region=None):
        verbose = product_config.get("_verbose", True)
        import cdsapi
        # cdsapi's defaults are retry_max=500, sleep_max=120 — designed for long
        # production queues, but they hide real errors behind ~17h of silent retry.
        # 12 × 30s = 6min max covers legit queue waits while failing fast enough to
        # surface the underlying CDS response.
        # Allow products to override the CDS endpoint URL — ECDS
        # (ecds.ecmwf.int) carries S2S data on a different endpoint than the
        # standard Copernicus CDS.
        client_kwargs = dict(retry_max=12, sleep_max=30, timeout=60,
                             quiet=not verbose)
        if "cds_url" in product_config:
            client_kwargs["url"] = product_config["cds_url"]
        client = cdsapi.Client(**client_kwargs)
        var_cfg = product_config["variables"][variable]
        dataset = product_config["cds_dataset"]
        # Reforecast mode: ECDS exposes the on-the-fly hindcast suite as a
        # separate collection (`s2s-reforecasts`, plural). The realtime
        # `s2s-forecasts` collection's `forecast_type=reforecast` option is
        # broken upstream (MARS routing error class=s2 ambiguous). Switching
        # the collection routes through ECDS's working reforecast pipeline.
        if product_config.get("_reforecast") and dataset == "s2s-forecasts":
            dataset = "s2s-reforecasts"
        if dataset in DAILY_STATISTICS:
            return self._fetch_daily_statistics(client, product_config, var_cfg,
                                                dataset, date_range, region, verbose)

        request = {
            "variable": var_cfg["native_name"],
            "data_format": "netcdf",
        }
        # `download_format` exists only on the collections that advertise it in
        # their form.json (the ERA5 family). The seasonal and s2s collections
        # have no such option, and sending the key anyway makes CDS log
        # "Download format not supported for this dataset. Defaulting to
        # as_source." at WARNING on every live request -- which `quiet=True`
        # does not suppress, because the client's quiet mode is level WARNING,
        # not silence. The delivered bytes are the same either way (the zip
        # branch below handles them), so the key is simply omitted where it
        # means nothing.
        if dataset not in NO_DOWNLOAD_FORMAT:
            request["download_format"] = "unarchived"

        if dataset in ("s2s-forecasts", "s2s-reforecasts"):
            # Sub-seasonal forecasts have a different request shape than the
            # seasonal datasets handled below: single-day issuance, forecast_type
            # selector, Mars-style leadtime range, `origin` not `originating_centre`.
            init_date = product_config.get("_init_date")
            if not init_date:
                raise ValueError(
                    "s2s-forecasts requires _init_date (YYYY-MM-DD) in product "
                    "config; pass it via fetch(..., init='YYYY-MM-DD')."
                )
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(init_date)):
                raise ValueError(
                    f"_init_date must be YYYY-MM-DD format, got {init_date!r}. "
                    f"Example: '2026-05-12'."
                )
            y, m, d = init_date.split("-")
            request["year"] = y
            request["month"] = m
            request["day"] = d
            if dataset == "s2s-reforecasts":
                # Reforecast collection uses a different forecast_type vocabulary;
                # `perturbed_reforecast` returns the 10-member ensemble we need
                # for BCSD/CCA/rank-analog training. Catalog can override.
                request["forecast_type"] = product_config.get(
                    "reforecast_type", "perturbed_reforecast"
                )
                # Pin the hindcast years rather than trusting the ECDS default.
                # Without hyear/hmonth/hday the collection happens to return the
                # full ~20-year suite, so this looked fine -- but the training
                # period of every downstream calibration was then an unpinned
                # dependency on a server-side default that could change silently
                # and would only show up as a different number of `year` values.
                # date_range is resolved upstream in fetch() from the init year
                # (init_year-20 .. init_year-1) or from an explicit hindcast=.
                if date_range:
                    y0, y1 = int(date_range[0]), int(date_range[1])
                    request["hyear"] = [str(y) for y in range(y0, y1 + 1)]
                    request["hmonth"] = m
                    request["hday"] = d
            else:
                request["forecast_type"] = product_config.get(
                    "forecast_type", "perturbed_forecast"
                )
            request["time"] = product_config.get("forecast_time", "00:00")
            if "cds_model" in product_config:
                request["origin"] = product_config["cds_model"]
            # Leadtime spec, most specific first: per-variable, then per-product,
            # then the MARS range shorthand.
            #
            # The two forms are NOT interchangeable, and each fails on the other's
            # variables (verified 2026-09-04 against s2s-forecasts, init 2026-08-31):
            #   * Accumulated fields (precip) need the shorthand "0/to/1104/by/24".
            #     Passing explicit "0_24"-style periods makes MARS return no data
            #     at all (MarsNoDataError).
            #   * Instantaneous fields (sst) need the explicit list. With the
            #     shorthand ECDS silently returns only step 24 — one lead instead
            #     of 46, no error — so it presents as missing data rather than a
            #     malformed request.
            # Hence the per-variable override, set on sst in the catalog.
            leadtime = var_cfg.get(
                "leadtime_hour",
                product_config.get("leadtime_hour", ["0/to/1104/by/24"]),
            )
            request["leadtime_hour"] = [str(h) for h in leadtime]
            # level_type is required by ECDS — without it the MARS request lands
            # in a test partition (marsth-ecmwf) with no data, producing
            # MarsNoDataError. Surface variables use "single_level"; pressure
            # variables would override with "pressure" via the catalog.
            request["level_type"] = product_config.get("level_type", "single_level")
            if region:
                lat_s, lat_n, lon_w, lon_e = region
                request["area"] = [lat_n, lon_w, lat_s, lon_e]
            if verbose:
                print(f"[acmaddl:cds] s2s request dataset={dataset} "
                      f"init={init_date} forecast_type={request['forecast_type']}")
            tmpdir = get_tmpdir()
            with tempfile.NamedTemporaryFile(
                suffix=".nc", delete=False, dir=tmpdir
            ) as tmp:
                download_path = tmp.name
            extract_dir = None
            try:
                client.retrieve(dataset, request, download_path)
                if verbose:
                    print("[acmaddl:cds] download complete")
                if zipfile.is_zipfile(download_path):
                    extract_dir = tempfile.mkdtemp(prefix="acmaddl_cds_", dir=tmpdir)
                    with zipfile.ZipFile(download_path) as zf:
                        zf.extractall(extract_dir)
                    ncs = sorted(
                        os.path.join(extract_dir, f)
                        for f in os.listdir(extract_dir)
                        if f.endswith(".nc")
                    )
                    if not ncs:
                        raise RuntimeError(
                            f"CDS returned a zip with no .nc files: "
                            f"{os.listdir(extract_dir)}"
                        )
                    if len(ncs) == 1:
                        with xr.open_dataset(ncs[0], decode_timedelta=False) as opened:
                            ds = opened.load()
                    else:
                        with xr.open_mfdataset(
                            ncs, decode_timedelta=False, combine="by_coords"
                        ) as opened:
                            ds = opened.load()
                else:
                    with xr.open_dataset(download_path, decode_timedelta=False) as opened:
                        ds = opened.load()
                # ECDS reforecasts label the historical-issuance axis as `time`
                # (datetime64 values, one per hindcast year). Rename to `hdate`
                # so the normalize layer's existing `hdate → year` transform
                # converts to integer years, and so `valid_time → time` can
                # rename downstream without colliding.
                if dataset == "s2s-reforecasts" and "time" in ds.dims:
                    ds = ds.rename({"time": "hdate"})
                return ds
            finally:
                try:
                    os.unlink(download_path)
                except OSError:
                    pass
                if extract_dir is not None:
                    shutil.rmtree(extract_dir, ignore_errors=True)

        for key in ("product_type", "system"):
            if key in product_config:
                request[key] = product_config[key]

        if date_range:
            years = [str(y) for y in range(date_range[0], date_range[1] + 1)]
        else:
            from datetime import datetime
            years = [str(datetime.now().year)]
        request["year"] = years

        if "init_months" in product_config:
            request["month"] = [f"{m:02d}" for m in product_config["init_months"]]
        else:
            request["month"] = [f"{m:02d}" for m in range(1, 13)]

        if product_config.get("product_type") == "monthly_averaged_reanalysis":
            request["time"] = "00:00"

        if "cds_model" in product_config:
            request["originating_centre"] = product_config["cds_model"]

        if dataset == "seasonal-original-single-levels":
            request["day"] = "01"

        if "leadtime_hour" in product_config:
            request["leadtime_hour"] = [str(h) for h in product_config["leadtime_hour"]]
        elif "leadtime_month" in product_config:
            request["leadtime_month"] = [str(m) for m in product_config["leadtime_month"]]
        elif "cds_model" in product_config:
            request["leadtime_hour"] = [str(h) for h in range(24, 24 * 215, 24)]

        if region:
            lat_s, lat_n, lon_w, lon_e = region
            request["area"] = [lat_n, lon_w, lat_s, lon_e]

        if verbose:
            print(f"[acmaddl:cds] request dataset={dataset} years={len(request['year'])}")
        tmpdir = get_tmpdir()
        with tempfile.NamedTemporaryFile(
            suffix=".nc", delete=False, dir=tmpdir
        ) as tmp:
            download_path = tmp.name
        extract_dir = None
        try:
            client.retrieve(dataset, request, download_path)
            if verbose:
                print("[acmaddl:cds] download complete")
            # CDS silently delivers a zip for datasets that don't support
            # `download_format: unarchived` (e.g. seasonal-original-single-levels
            # daily requests). Detect by magic bytes, extract, and combine.
            if zipfile.is_zipfile(download_path):
                extract_dir = tempfile.mkdtemp(prefix="acmaddl_cds_", dir=tmpdir)
                with zipfile.ZipFile(download_path) as zf:
                    zf.extractall(extract_dir)
                ncs = sorted(
                    os.path.join(extract_dir, f)
                    for f in os.listdir(extract_dir)
                    if f.endswith(".nc")
                )
                if not ncs:
                    raise RuntimeError(
                        f"CDS returned a zip with no .nc files: {os.listdir(extract_dir)}"
                    )
                if verbose:
                    print(f"[acmaddl:cds] extracted {len(ncs)} netCDF file(s) from zip")
                # decode_timedelta=False works around an xarray 2025.1.0 assertion
                # that fails when pandas returns timedelta64[us] instead of [ns].
                if len(ncs) == 1:
                    open_kwargs = {"decode_timedelta": False}
                    with xr.open_dataset(ncs[0], **open_kwargs) as opened:
                        ds = opened.load()
                else:
                    with xr.open_mfdataset(
                        ncs, decode_timedelta=False, combine="by_coords"
                    ) as opened:
                        ds = opened.load()
            else:
                with xr.open_dataset(download_path, decode_timedelta=False) as opened:
                    ds = opened.load()
            # Eager load + close detaches ds from any on-disk file. Required for
            # the nuthatch cache: pickling a lazy ds stores only a reopen recipe
            # pointing at this temp file, which gets cleaned up by macOS and
            # breaks the cache across sessions (issue #24).
            return ds
        finally:
            try:
                os.unlink(download_path)
            except OSError:
                pass
            if extract_dir is not None:
                shutil.rmtree(extract_dir, ignore_errors=True)

    def _fetch_daily_statistics(self, client, product_config, var_cfg, dataset,
                                date_range, region, verbose, today=None):
        """One request per (year, month) for a DAILY_STATISTICS collection.

        Days run from the 1st to the month's end, stopping ``latency_days``
        before today (UTC) so the current month asks only for what exists.
        Months are pruned by ``init_months`` (fetch(months=...)). Without a
        range, the month holding the newest available day.
        """
        today = today or datetime.now(timezone.utc).date()
        latest = today - timedelta(days=int(product_config.get("latency_days",
                                                               _DAILY_LATENCY_DAYS)))
        months = product_config.get("init_months")
        if date_range:
            years = range(int(date_range[0]), int(date_range[1]) + 1)
            months = months or range(1, 13)
        else:
            years = [latest.year]
            months = months or [latest.month]
        fixed = dict(product_config.get("cds_request") or {})
        parts = []
        for y in years:
            for m in sorted(months):
                days = [d for d in range(1, calendar.monthrange(y, m)[1] + 1)
                        if date(y, m, d) <= latest]
                if not days:
                    continue
                request = {
                    "variable": [var_cfg["native_name"]],
                    "year": str(y),
                    "month": f"{m:02d}",
                    "day": [f"{d:02d}" for d in days],
                    **fixed,
                }
                if region:
                    lat_s, lat_n, lon_w, lon_e = region
                    request["area"] = [lat_n, lon_w, lat_s, lon_e]
                if verbose:
                    print(f"[acmaddl:cds] request dataset={dataset} {y}-{m:02d} "
                          f"days={len(days)}")
                parts.append(self._retrieve_open(client, dataset, request, verbose))
        if not parts:
            raise ValueError(
                f"{dataset}: nothing to request for {date_range} (months "
                f"{product_config.get('init_months')}); the newest available day "
                f"is about {latest}.")
        if len(parts) == 1:
            return parts[0]
        tdim = "valid_time" if "valid_time" in parts[0].dims else "time"
        return xr.concat(parts, dim=tdim)

    @staticmethod
    def _retrieve_open(client, dataset, request, verbose):
        """Retrieve one request to scratch, open it (zip or bare NetCDF), load, clean up."""
        tmpdir = get_tmpdir()
        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False, dir=tmpdir) as tmp:
            download_path = tmp.name
        extract_dir = None
        try:
            client.retrieve(dataset, request, download_path)
            if verbose:
                print("[acmaddl:cds] download complete")
            paths = [download_path]
            if zipfile.is_zipfile(download_path):
                extract_dir = tempfile.mkdtemp(prefix="acmaddl_cds_", dir=tmpdir)
                with zipfile.ZipFile(download_path) as zf:
                    zf.extractall(extract_dir)
                paths = sorted(os.path.join(extract_dir, f)
                               for f in os.listdir(extract_dir) if f.endswith(".nc"))
                if not paths:
                    raise RuntimeError(
                        f"CDS returned a zip with no .nc files: {os.listdir(extract_dir)}")
            if len(paths) == 1:
                with xr.open_dataset(paths[0], decode_timedelta=False) as opened:
                    return opened.load()
            with xr.open_mfdataset(paths, decode_timedelta=False,
                                   combine="by_coords") as opened:
                return opened.load()
        finally:
            try:
                os.unlink(download_path)
            except OSError:
                pass
            if extract_dir is not None:
                shutil.rmtree(extract_dir, ignore_errors=True)
