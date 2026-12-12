import numpy as np
import pandas as pd
import xarray as xr
from .base import AdapterBase
from ..normalize import decode_months_since, lon_selection_bounds, select_lon
from ._robust import (_DEFAULT_MAX_RETRIES, _DEFAULT_RETRY_BACKOFF, _with_retry,
                      reject_if_degenerate)


# IRI Data Library's Ingrid convention: the variable is a path segment and the
# dataset is served from a `/dods` suffix. Most of the catalog is IRIDL, so this
# stays the default, but a catalog entry may override it — a THREDDS server
# (e.g. NOAA PSL) serves a whole NetCDF at one URL with no variable segment.
_DEFAULT_URL_TEMPLATE = "{base}/.{native_name}/dods"


def _build_url(product_config, native_name, base, year=None):
    template = product_config.get("url_template", _DEFAULT_URL_TEMPLATE)
    return template.format(base=base, native_name=native_name, year=year)


def _is_per_year(product_config):
    """True when the catalog serves one file per calendar year.

    NOAA PSL files high-resolution daily products this way (one
    ``sst.day.mean.YYYY.nc`` per year) rather than as a single aggregate, and
    THREDDS exposes no aggregation endpoint for them. Such an entry carries a
    ``{year}`` placeholder in its ``url_template``.
    """
    return "{year}" in product_config.get("url_template", _DEFAULT_URL_TEMPLATE)


def _sort_ascending(ds, *coords):
    """Sort the named 1-D coords ascending, leaving already-ascending ones alone."""
    for coord in coords:
        if coord not in ds.coords or ds[coord].ndim != 1 or ds.sizes[coord] < 2:
            continue
        values = ds[coord].values
        if values[0] > values[-1]:
            ds = ds.sortby(coord)
    return ds


# A DAP2 response larger than the server's cap comes back truncated. netCDF4
# prints "DAP DATADDS packet is apparently too short" to stderr and hands us a
# zero-filled array WITHOUT raising — so a 30-year SST request silently becomes
# 30 years of 0 degC, land mask and all. Requesting in chunks keeps each
# response under any plausible cap; `_reject_degenerate` catches the rest.
_DEFAULT_MAX_REQUEST_YEARS = 5

# A year cap alone cannot bound a DAP response: the size of one time step
# depends on how many CELLS the caller asked for, so the same
# `max_request_years` that is safe for 2deg ERSST is hopeless for a global
# 0.25deg OISST request. Measured against NOAA PSL 2026-09-02 with contiguous
# global 0.25deg requests (1,036,800 cells/step): 6.2M values (24.9 MB) came
# back fine, 8.3M (33.2 MB) came back zero-filled -- a ~32 MiB server cap. The
# budget below is set near half of the observed ceiling, and is high enough that
# every existing entry keeps its current single-request-per-year-block behaviour
# (ERSST's 5-year block is ~960k values).
_DEFAULT_MAX_REQUEST_VALUES = 4_000_000
# Per-year daily products (OISST 0.25 deg) blow the same DAP response cap one
# axis down: a single year of a modest box is ~50 MB, which comes back as a
# "NetCDF: DAP failure". Load in day blocks instead. 90 days of a 15x30 deg box
# at 0.25 deg is a few MB -- comfortably under any plausible cap.
_DEFAULT_MAX_REQUEST_DAYS = 90


def _reject_degenerate(ds, variable, label):
    """Reject a bitwise-constant or all-NaN multi-step OPeNDAP response (a truncated DAP packet).

    Thin wrapper over :func:`acmaddl.adapters._robust.reject_if_degenerate` (the shared detector
    used across all adapters and the fetch cache path); ``reject_all_nan=True`` keeps the stricter
    obs-chunk policy — an observed field over its valid domain is never entirely missing.
    """
    reject_if_degenerate(ds, variable, label, reject_all_nan=True)


def _steps_per_chunk(window, variable, max_years, max_values):
    """Time steps per DAP request: the year cap, tightened by a size budget.

    Returns whichever is smaller — the steps implied by ``max_request_years`` at
    this product's cadence, or the steps that fit in ``max_values`` given how
    many cells the caller's region actually covers. Never zero: a single step
    over budget is still attempted, and the degenerate guard reports it, rather
    than looping forever on an empty slice.
    """
    n_time = int(window.sizes["time"])
    da = window[variable] if variable in window else window
    cells = 1
    for dim, size in da.sizes.items():
        if dim != "time":
            cells *= int(size)

    years = pd.DatetimeIndex(window["time"].values).year
    span = max(1, int(years.max()) - int(years.min()) + 1)
    steps_per_year = max(1, int(round(n_time / span)))

    by_years = steps_per_year * max_years
    by_values = max_values // max(1, cells)
    return max(1, min(n_time, by_years, by_values))


def _load_obs_chunks(ds, variable, y0, y1, max_years, verbose, label,
                     max_values=None):
    """Load ``[y0, y1]`` in request-sized blocks, validating each in turn.

    Blocks are sized by :func:`_steps_per_chunk`, so a wide region is split into
    sub-year requests instead of overflowing one response. Chunk labels stay
    year-ranged, which is what the guard's error message reports.
    """
    window = ds.sel(time=slice(f"{y0}-01-01", f"{y1}-12-31"))
    if window.sizes.get("time", 0) == 0:
        raise RuntimeError(f"OPeNDAP: {label} has no data in {y0}-{y1}")
    if max_values is None:
        max_values = _DEFAULT_MAX_REQUEST_VALUES

    n_time = int(window.sizes["time"])
    steps = _steps_per_chunk(window, variable, max_years, max_values)
    chunks = []
    for start in range(0, n_time, steps):
        piece = window.isel(time=slice(start, start + steps))
        stamps = pd.DatetimeIndex(piece["time"].values)
        span = f"{stamps.year.min()}-{stamps.year.max()}"
        if verbose:
            print(f"[acmaddl:opendap] loading {span} "
                  f"({piece.sizes['time']} step(s) from {str(stamps[0])[:7]})")
        piece = piece.load()
        _reject_degenerate(piece, variable, f"{label} ({span})")
        chunks.append(piece)
    return xr.concat(chunks, dim="time") if len(chunks) > 1 else chunks[0]


def _eager_empty(ds):
    """Rebuild a Dataset with no init times as a plain numpy-backed Dataset.

    An OPeNDAP-backed dataset whose S axis was filtered down to nothing keeps
    its lazy arrays, and those desync from the declared dims under the later
    reductions and concats (a 0-length outer dim leaves the underlying data
    5-D after L is reduced to 4-D, and select_lon's concat of two longitude
    slices raises on the member dim). Confirmed against the live IRI endpoint
    on the CanSIPS-IC4 2024 split year: the hindcast segment has no July 2024
    start. An empty segment carries no data, so replace it with an eager empty
    Dataset of the same dims and coords before anything else touches it.
    """
    data_vars = {name: (var.dims, np.empty(var.shape, dtype=var.dtype))
                 for name, var in ds.data_vars.items()}
    coords = {name: ds[name].values for name in ds.coords}
    out = xr.Dataset(data_vars, coords=coords)
    for name in ds.coords:
        out[name].attrs = dict(ds[name].attrs)
    return out


class OPeNDAPAdapter(AdapterBase):
    def health_check(self, product_config, probe_remote=False):
        url = product_config.get("source_url")
        if not url:
            return {
                "healthy": False,
                "kind": "config",
                "message": "Missing source_url in product config.",
                "probe_remote": bool(probe_remote),
            }

        if not probe_remote:
            return {
                "healthy": True,
                "kind": "config",
                "message": "OPeNDAP adapter config is valid.",
                "probe_remote": False,
            }

        # split_streams entries carry a `{stream}` placeholder; probe the hindcast
        # endpoint (always present) so the literal braces don't reach the server.
        probe_url = url.format(stream="HINDCAST") if product_config.get("split_streams") else url
        try:
            ds = xr.open_dataset(probe_url, engine="netcdf4")
            ds.close()
            return {
                "healthy": True,
                "kind": "remote",
                "message": "OPeNDAP dataset opened successfully.",
                "probe_remote": True,
            }
        except Exception as e:
            return {
                "healthy": False,
                "kind": "remote",
                "message": f"OPeNDAP probe failed: {e}",
                "probe_remote": True,
            }

    def fetch_data(self, product_config, variable, date_range=None, region=None):
        # Resolve the request into one or more (stream, sub_range) segments. A
        # single segment reproduces today's start-year routing exactly; an
        # `append_streams` product spanning the hindcast/forecast boundary yields
        # two segments that we fetch separately and stitch on S.
        segments = self._resolve_streams(product_config, date_range)
        parts = [self._fetch_one_stream(product_config, variable, stream, rng, region)
                 for stream, rng in segments]
        if len(parts) == 1:
            return parts[0]
        # validate concat compatibility, then stitch on S. Segments are allowed to
        # be empty or smaller than their nominal year span -- e.g. under the
        # cfsv2 boundary-year overlap (see _resolve_streams), the forecast
        # segment for a Jan-init request has no Jan-2011 init and simply
        # contributes nothing for that year; this is expected, not an error.
        ref = parts[0]
        for p in parts[1:]:
            for d in ("Y", "X", "M", "L"):
                if d in ref.dims and d in p.dims and ref.sizes[d] != p.sizes[d]:
                    raise ValueError(
                        f"append_streams: stream segments disagree on dim {d!r} "
                        f"({ref.sizes[d]} vs {p.sizes[d]}); cannot concat.")
        combined = xr.concat(parts, dim="S")
        # Defensive dedup: the two streams shouldn't share an init (S value) for
        # any given month, but if a boundary-year overlap ever causes both
        # streams to return the same init (e.g. a catalog edge case), a
        # duplicate S value must never double-count downstream (mean/ensemble
        # math). Keep the first occurrence.
        if "S" in combined.coords:
            _, unique_idx = np.unique(combined["S"].values, return_index=True)
            if len(unique_idx) != combined.sizes["S"]:
                combined = combined.isel(S=np.sort(unique_idx))
        return combined

    def _fetch_per_year(self, product_config, variable, date_range, region):
        """Open one file per calendar year and concatenate along time.

        Each year is region-sliced *before* loading, so a DAP request carries only
        the requested box rather than the global grid — at 0.25 deg daily the
        difference is several GB per year versus a few MB.
        """
        verbose = product_config.get("_verbose", True)
        max_retries = int(product_config.get("_max_retries", _DEFAULT_MAX_RETRIES))
        retry_backoff = float(product_config.get("_retry_backoff", _DEFAULT_RETRY_BACKOFF))
        var_cfg = product_config["variables"][variable]
        native_name = var_cfg["native_name"]
        base = product_config["source_url"].rstrip("/")

        if not date_range:
            raise ValueError(
                f"{product_config.get('_product_name', 'product')} is filed one "
                "file per year; fetch requires a date_range to know which years "
                "to open.")
        y0, y1 = date_range
        decode_times = bool(product_config.get("decode_times", True))

        pieces, missing = [], []
        for year in range(int(y0), int(y1) + 1):
            url = _build_url(product_config, native_name, base, year=year)
            try:
                ds = _with_retry(
                    lambda u=url: xr.open_dataset(u, engine="netcdf4",
                                                  decode_times=decode_times),
                    max_retries, retry_backoff,
                    label=f"OPeNDAP open {url}", verbose=verbose,
                )
            except Exception:
                # A year the provider has not published yet (or has retired) must
                # not sink the whole request — the caller gets the years that do
                # exist, and the gap is reported.
                missing.append(year)
                if verbose:
                    print(f"[acmaddl:opendap] year {year} unavailable, skipping")
                continue
            if region:
                lat_s, lat_n, lon_w, lon_e = region
                lat_name = "Y" if "Y" in ds.dims else "lat"
                lon_name = "X" if "X" in ds.dims else "lon"
                ds = _sort_ascending(ds, lat_name, lon_name)
                ds = ds.sel({lat_name: slice(lat_s, lat_n)})
                ds = select_lon(ds, lon_w, lon_e, lon_name=lon_name)
            # A whole year of a 0.25 deg daily box overruns the DAP response cap
            # (netCDF4 raises "NetCDF: DAP failure"), so load in day blocks. Same
            # hazard `max_request_years` guards for the aggregated products, one
            # axis down: there the unit is years of 2 deg monthly, here days of
            # 0.25 deg daily.
            block = int(product_config.get("max_request_days", _DEFAULT_MAX_REQUEST_DAYS))
            n_time = ds.sizes.get("time", 0)
            if verbose:
                print(f"[acmaddl:opendap] loading {year} "
                      f"({n_time} steps in blocks of {block})")
            blocks = []
            for start in range(0, n_time, block):
                piece = ds.isel(time=slice(start, min(start + block, n_time))).load()
                _reject_degenerate(piece, native_name, f"{url} ({year} +{start})")
                blocks.append(piece)
            if not blocks:
                missing.append(year)
                continue
            pieces.append(xr.concat(blocks, dim="time") if len(blocks) > 1 else blocks[0])

        if not pieces:
            raise RuntimeError(
                f"OPeNDAP: no data for any year in {y0}-{y1} "
                f"(tried {y1 - y0 + 1} files under {base})")
        if missing and verbose:
            print(f"[acmaddl:opendap] {len(pieces)} of {y1 - y0 + 1} years "
                  f"loaded; missing: {missing}")
        combined = xr.concat(pieces, dim="time") if len(pieces) > 1 else pieces[0]
        return combined.sortby("time")

    def _fetch_one_stream(self, product_config, variable, stream, date_range, region):
        if _is_per_year(product_config):
            return self._fetch_per_year(product_config, variable, date_range, region)
        verbose = product_config.get("_verbose", True)
        max_retries = int(product_config.get("_max_retries", _DEFAULT_MAX_RETRIES))
        retry_backoff = float(product_config.get("_retry_backoff", _DEFAULT_RETRY_BACKOFF))
        var_cfg = product_config["variables"][variable]
        native_name = var_cfg["native_name"]
        base = product_config["source_url"].rstrip("/")
        # Stream routing: a split_streams entry carries a `{stream}` placeholder in
        # its source_url; the (HINDCAST/FORECAST) token is now chosen upstream by
        # `_resolve_streams` and passed in as `stream`. Mirrors the CCSR adapter's
        # split-stream routing, for the IRI NMME models that file hindcast and
        # forecast at sibling .HINDCAST/.FORECAST paths.
        if product_config.get("split_streams"):
            base = base.format(stream=stream.upper())
        url = _build_url(product_config, native_name, base)
        if verbose:
            print(f"[acmaddl:opendap] opening remote dataset: {url}")
        # NMME's "months since" time encoding is not CF-decodable by xarray, so
        # opening raw is the default and `decode_months_since` handles it below.
        # An observational source with an ordinary "days since" axis opts in, so
        # that its date_range can be sliced with real timestamps.
        decode_times = bool(product_config.get("decode_times", False))
        ds = _with_retry(
            lambda: xr.open_dataset(url, engine="netcdf4", decode_times=decode_times),
            max_retries, retry_backoff,
            label=f"OPeNDAP open {url}", verbose=verbose,
        )
        if "S" in ds.coords:
            # NMME OPeNDAP: S is encoded as "months since YYYY-MM-DD"
            units = ds["S"].attrs.get("units", "")
            if "months since" in units:
                s_years, s_months = decode_months_since(units, ds.S.values)
                mask = np.ones(len(ds.S), dtype=bool)
                if date_range:
                    y0, y1 = date_range
                    mask &= (s_years >= y0) & (s_years <= y1)
                if "init_months" in product_config:
                    mask &= np.isin(s_months, product_config["init_months"])
                ds = ds.sel(S=ds.S[mask])
                if verbose:
                    n = int(mask.sum())
                    print(f"[acmaddl:opendap] filtered S to {n} init times")
                if ds.sizes.get("S", 1) == 0:
                    ds = _eager_empty(ds)
        # IRIDL observational monthly axis: T is "months since YYYY-MM-DD" (a
        # non-CF encoding xarray cannot decode, same as NMME's S). Decode it to
        # real monthly timestamps and expose as `time`, so the year-slice /
        # chunk-load / seasonal-mean path below treats it exactly like a PSL
        # "days since" obs source. Mirrors the S handling above.
        if "T" in ds.coords and "S" not in ds.coords:
            t_units = ds["T"].attrs.get("units", "")
            if "months since" in t_units:
                t_years, t_months = decode_months_since(t_units, ds["T"].values)
                times = np.array([np.datetime64(f"{y:04d}-{m:02d}")
                                  for y, m in zip(t_years, t_months)])
                ds = ds.rename({"T": "time"}).assign_coords(time=times)
                if verbose:
                    print(f"[acmaddl:opendap] decoded IRIDL T ('months since') "
                          f"to {len(times)} monthly timestamps")
        # An observational time axis is chunk-loaded after the region slice, so
        # each DAP request carries only the cells the caller asked for.
        obs_years = None
        if "S" not in ds.coords and date_range:
            y0, y1 = date_range
            if "year" in ds.dims or "year" in ds.coords:
                ds = ds.sel(year=slice(y0, y1))
            elif "time" in ds.coords:
                obs_years = (y0, y1)
        lon_segments = None
        obs_lon_name = None
        if region:
            lat_s, lat_n, lon_w, lon_e = region
            lat_name = "Y" if "Y" in ds.dims else "lat"
            lon_name = "X" if "X" in ds.dims else "lon"
            # A descending axis (NOAA PSL files lat 88N -> 88S) makes an
            # ascending `slice` select nothing at all — silently, and with no
            # error. Sort first so the slice means what it says.
            ds = _sort_ascending(ds, lat_name, lon_name)
            # Longitude selection is convention-aware (−180..180 vs 0..360) and
            # wrap-safe; a naive slice(lon_w, lon_e) silently under-selects when the
            # request and the source disagree on convention. See normalize.select_lon.
            ds = ds.sel({lat_name: slice(lat_s, lat_n)})
            if obs_years is not None and ds.sizes.get(lon_name, 0):
                # DEFER the longitude selection for the chunk-loaded obs path.
                # select_lon answers a seam-crossing box by concatenating two
                # LAZY slices; over DAP that is one malformed request, which
                # NOAA PSL answers with a zero-filled array at every size
                # (probe-verified 2026-09-02 — the same cells load fine as one
                # contiguous request). Plan the segments here and request each
                # one separately below.
                lon_segments = lon_selection_bounds(ds[lon_name].values, lon_w, lon_e)
                obs_lon_name = lon_name
            else:
                ds = select_lon(ds, lon_w, lon_e, lon_name=lon_name)

        if obs_years is not None:
            max_years = int(product_config.get(
                "max_request_years", _DEFAULT_MAX_REQUEST_YEARS))
            chunk_args = (native_name, obs_years[0], obs_years[1], max_years,
                          verbose, url)
            if not lon_segments:
                ds = _load_obs_chunks(ds, *chunk_args)
            else:
                # One contiguous DAP request per longitude segment, joined after
                # loading. A non-seam box has exactly one segment, so this is the
                # previous behaviour for everything else.
                parts = []
                for start, stop in lon_segments:
                    segment = ds.sel({obs_lon_name: slice(start, stop)})
                    if segment.sizes.get(obs_lon_name, 0) == 0:
                        continue
                    parts.append(_load_obs_chunks(segment, *chunk_args))
                if not parts:
                    raise RuntimeError(
                        f"OPeNDAP: {url} has no cells in longitude "
                        f"[{lon_w}, {lon_e}] (segments tried: {lon_segments}). "
                        f"Check the longitude convention of the request."
                    )
                ds = (parts[0] if len(parts) == 1
                      else xr.concat(parts, dim=obs_lon_name))

        # Select and average only the target-season lead months when specified.
        # NMME PENTAD_SAMPLES/.MONTHLY uses L = (lead_month - 0.5) half-integer
        # convention: L=0.5 → month 1 after init, L=1.5 → month 2, etc.
        # Without this, all 10 leads are returned and callers get an annual mean
        # instead of the correct seasonal mean.
        if "target_lead_months" in product_config and "L" in ds.dims:
            lead_months = product_config["target_lead_months"]
            target_L = [m - 0.5 for m in lead_months]
            avail_L = np.asarray(sorted(float(v) for v in ds.L.values))
            # Match on nearest value (tolerant of OPeNDAP float decoding noise)
            # rather than exact `in` membership, which can spuriously miss.
            sel_L = [lt for lt in target_L
                     if avail_L.size and np.min(np.abs(avail_L - lt)) < 1e-6]
            # A stream segment can legitimately have zero init times after the S
            # filter above -- e.g. under the cfsv2 boundary-year overlap (see
            # _resolve_streams / catalog.yaml), the FORECAST segment for a
            # Jan-init request has no Jan-2011 init at all. Such a segment was
            # rebuilt eagerly right after the S filter (_eager_empty), so the
            # lead reduction below works on it like on any numpy array and
            # yields the 4-D shape the populated segment has. L goes even when no
            # lead matched: the segment holds nothing, and the populated segment
            # it is stitched to has had L reduced.
            if ds.sizes.get("S", 1) == 0:
                ds = ds.mean("L")
            elif sel_L:
                idx_L = [int(np.argmin(np.abs(avail_L - lt))) for lt in sel_L]
                ds = ds.isel(L=idx_L).mean("L").load()
            # If none of the target leads are available (and S is non-empty)
            # fall through unchanged (caller's existing post-processing handles it)

        return ds
