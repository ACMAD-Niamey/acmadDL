# Troubleshooting

## Credentials setup

### Copernicus CDS (`c3s/*` except s2s, `obs/era5*`)

`~/.cdsapirc`:
```
url: https://cds.climate.copernicus.eu/api
key: <your-key>
```
Then accept each dataset's licence once in the CDS web UI (a 403 error names the missing dataset licence). acmadDL creates the cdsapi client with `retry_max=12, sleep_max=30, timeout=60` — cdsapi's defaults (500 retries / 120 s sleep) would hide real errors behind ~17 hours of retrying.

### ECMWF Data Store / ECDS (`c3s/ecmwf-s2s`)

A **separate** service from Copernicus CDS — CDS credentials do not work. Create an ECDS account, then point credentials at `https://ecds.ecmwf.int/api` via `~/.cdsapirc` or the `CDSAPI_URL`/`CDSAPI_KEY` env vars. Two licence layers must be accepted: the site-wide Terms of Use and the per-dataset licence. `weather-skills/ecmwf-s2s` uses the same setup: acmadDL maps `~/.ecmwfdatastoresrc` (the bare key alone, or `url:`/`key:` lines) or an ECDS-pointing `~/.cdsapirc` / `CDSAPI_*` onto the `ECMWF_DATASTORES_URL`/`ECMWF_DATASTORES_KEY` variables the skill requires in its environment (or set those directly).

### NASA Earthdata (`weather-skills/imerg-daily*`, `weather-skills/smap-daily`)

Free account at `urs.earthdata.nasa.gov`; IMERG additionally needs the "NASA GESDISC DATA ARCHIVE" application approved on the account (401 otherwise). **Token only**: generate an Earthdata Login user token (~60-day life) and either set `EARTHDATA_TOKEN` or put the bare token, alone on one line, in `~/.earthdatarc` (`chmod 600`); acmadDL maps the file onto the variable for each call. `EARTHDATA_USERNAME`/`EARTHDATA_PASSWORD` and `~/.netrc` are refused on purpose. The check runs before the skill — the IMERG script's own login would otherwise fall through to an interactive prompt and hang.

### IRI Data Library (`c3s/ecmwf-seas51c`, iridl adapter)

The NMME routes (`nmme/*` with `source="iri"`, the default, via the `opendap` adapter) need **no** login: the `.Models/.NMME` datasets are open. Only the `iridl`-adapter product below needs the key. IRI did not sunset in October 2026 as once announced; the NMME datasets are live and carry a cycle's starts a day or more before the CCSR mirror. If IRI does become unavailable, `source="ccsr"` (or `assemble(..., source="ccsr")`) switches the whole NMME set to the mirror without any other change; CFSv2 has no mirror.

**CanSIPS-IC4 before the NMME delivery day.** ECCC posts the start on its Datamart on the last day of the previous month: `fetch("nmme/cansipsic4", ..., source="eccc")` reads it there (GRIB2 via cfgrib, already a dependency). The route raises for starts in 2021-01..2024-06, which Datamart does not hold; take those from `source="iri"`. Its grid is on half-degree centres, so do not mix the two routes inside one hindcast.

**Both NMME hosts down.** `acmaddl.cpc_nmme_predictor` (CPT files, any season, any IC month) and `acmaddl.cpc_nmme_ensmean` (CPC's netCDF ensemble means) give ensemble-mean predictors for CCSM4, CESM1, CFSv2 and the CanSIPS components from CPC's FTP: enough for CCA and Logit, not for the member-based components.

Needs `~/.pycpt_dlauth` — create an IRI account and run `cptdl.setup_dlauth("<email>")`. A missing file raises `FileNotFoundError`; an HTML response means auth failed. acmadDL writes a temporary `~/.dodsrc`. IRIDL is expected to sunset around Oct 2026 (`c3s/ecmwf-seas51c` is deprecated after 2026-04-30; successor `c3s/ecmwf-monthly`).

### ECMWF legacy MARS (S2S reforecast fallback)

Needs `~/.ecmwfapirc`. The adapter raises unless called with `reforecast=True` and both `hindcast` and `region`.

### S3 products

The s3 adapter shells out to the **AWS CLI** (`aws s3 ls/cp`) — configure `aws` itself; boto3 is not used for fetching (the `[s3]` extra's boto3 is only for icechunk profile handling and s3fs saving).

## Common errors

| Symptom | Cause / fix |
|---|---|
| 403 from CDS naming a dataset | Licence not accepted — accept it in the CDS web UI |
| `ServerBlockedError` (HTTP 403 / 429, "Automated bulk download detected", or no answer) from data.chc.ucsb.edu | The address is blocked (CHC blocks above ~2 requests/second). acmadDL has already waited out any brief 429 three times; it stops and does not retry further. Stop every download to CHC from this network (other scripts and machines share the IP) and wait a few hours; do not rerun straight away. Or switch to the `obs/chirps-*-rhiza` mirrors |
| `RuntimeError: N/M file(s) failed; refusing to return partial data` | Default `allow_partial=False`; pass `allow_partial=True` for best-effort, or retry |
| `cpc_binary: N/M daily file(s) failed` (`obs/arc2-daily`, `obs/rfe2-daily`) | A day timed out or got a 5xx from CPC's FTP mirror after `max_retries`; the pull stopped sending requests. Retry later, or pass `allow_partial=True` to keep the rest (the failed days are then listed in `ds.attrs["missing_dates"]`). A day CPC simply does not have is never this error: it is left out and listed there anyway |
| Fewer daily steps than days asked for (`obs/arc2-daily`, `obs/rfe2-daily`) | Expected when the source lacks a day: see `ds.attrs["missing_dates"]`. ARC2 marks its gap days as all -999 (e.g. most of January 1983); RFE2 has no file for 2004-07-24, 2007-11-13 and 2019-06-16; yesterday's file is posted during today |
| A current-month TAMSAT / CHIRPS pentad or dekad fetch raises on 404 | The periods not yet published are 404s; pass `allow_partial=True` |
| `ValueError` on `region=` | Product is non-gridded (no lat/lon dims) — spatial subset impossible |
| `ImportError` mentioning `acmadDL[geo]` | Shapefile/geometry region needs the `geo` extra (geopandas, rasterio) |
| `NotImplementedError` from `seasonal="mean"` | Wraparound season (NDJ/DJF) not supported by seasonal averaging |
| `ValueError`: `grid_res` and `regrid_to` | Mutually exclusive; `grid_res` also requires `region` |
| `KeyError` from `catalog.info` | Unknown product id — check `catalog.list_products()` |
| `DeprecationWarning` on fetch | Product is an alias or date-deprecated — see `catalog.info(p)` for `successor` |
| 401 / interactive auth prompt / fsspec `Protocol not known` touching `gs://sheerwater-datalake/...` | Ambient nuthatch config shadowing — see below |
| GRIB decode errors | MARS/S2S need `cfgrib` + `eccodeslib` (installed by default); acmaddl uses `decode_timedelta=False` to avoid an xarray non-nanosecond-timedelta assertion |
| `ERR: DAP DATADDS packet is apparently too short` printed to **stderr** | An OPeNDAP server (seen with NOAA PSL/THREDDS) truncated a large request; netCDF4 then returns a **plausible zero-filled array** — right shape/dtype, wrong data. See the silent-truncation guard section below for what is and isn't caught automatically. |
| `DegenerateResponseError` | acmaddl's guard rejected a bitwise-constant / zero-filled (or, on the OPeNDAP obs path, all-NaN) response before it reached the cache. For OPeNDAP obs (`obs/ersst-v5`, `obs/ersst-v6`, `obs/cmap`, `obs/oisst-v2-highres`) this is always on — commonly it means a truncated chunk, or (for the ocean-only SST products) a **land-only bbox** that is legitimately all-NaN (request an ocean-containing region). On the general path it only fires when you passed `degenerate_attempts>1`; acmaddl already retried with the cache bypassed, so a persistent error means the source itself is returning bad data. |
| `AttributeError` on sheerwater's `chirps_raw_live` | Upstream sheerwater removed the near-real-time function; `obs/chirps-live-rhiza` fails until it is restored — for current-season CHIRPS use the native CHC products (subject to their rate limits) |
| Timeouts or 403 on **every** CHC path including the site root | The block is site-wide and time-limited (hours) — wait it out; retrying adds to the traffic and can extend it |
| `WeatherSkillsNotInstalled` | The `weather-skills/*` products need the Rhiza provider packages: `uv sync --group weather-skills` (uv only — see Install notes) |
| `WeatherSkillError: ... embargo` / `no data for this init` | ecmwf-fetch refused the init: real-time ECMWF S2S is embargoed 2 days — pick an older `init`, or use the credential-free `weather-skills/ifs-ens-46d` |
| `WeatherSkillError: ... ECMWF Data Store credentials` | `weather-skills/ecmwf-s2s` needs an ECDS token (`ECMWF_DATASTORES_URL`/`KEY`, `~/.ecmwfdatastoresrc`, or an ECDS-pointing `~/.cdsapirc`); a Copernicus CDS key is a different token |
| `WeatherSkillError: this product needs NASA Earthdata credentials` | `weather-skills/imerg-daily*` and `weather-skills/smap-daily` require an Earthdata Login token (`EARTHDATA_TOKEN`, or the bare token in `~/.earthdatarc`) before running the skill; username/password and `.netrc` are refused — imerg-fetch's own login would otherwise wait on an interactive prompt |
| `Final chunk of Zarr array must be the same size or smaller than the first` on `weather-skills/gefs-35d` `temp` | Upstream dynamical-fetch bug at the pinned commit: the GEFS temperature subset straddles the source's chunk edges for some boxes (2S-2N fails, 0-4N works). Shift the box slightly; `precip` is unaffected |
| `ValueError: lead_time is in months` from `weather_skills.to_standard_dataset` | Their lead axis is a timedelta; a monthly lead has no fixed length. Collapse the lead first (`year_index=True`, africas2s `lead_window_reduce`) and convert the result |
| `ValueError: a 'year' axis has no place in their vocabulary` | An africas2s hindcast needs `init_month=` (and `lead=`) so each year becomes an `init_time` |
| `ValueError: no time axis: pass init=` | A bare `(member, lat, lon)` field needs its issuance date to become their forecast layout |
| `ValueError: variable 'precip' looks like a precipitation/temperature kind, which their skills require units for` | Set `attrs["units"]` on the variable before `weather_skills.run` |
| `ValueError: <skill> has no flag --x; valid flags: ...` | Keywords to `weather_skills.run` are the skill's own flags, underscores for hyphens (`to_standard=True`, `time_dim="time"`) |
| `Mixing chunked array types ... pint.Quantity ... dask` from `downscale` / `coarsen` | Fails on their own Zarr too at the pinned versions (xarray-regrid vs pint-xarray); upstream issue, no acmadDL workaround yet |
| `unit-convert ... has no units attr` with `--to-units` | Their `--to-units` path; use `to_standard=True` (`--to-standard`), which works |
| Figure PNG "disappeared" | Without `output=` the file is moved to acmadDL's scratch dir (`ACMADDL_TMP_DIR`, default `~/.nuthatch/acmaddl/_tmp`) as `acmaddl-<skill>-<id>.png` and the `Path` returned; pass `output=` to choose the location. `output=` on a transform or tool is refused: those return their result |
| Their figure scripts pin `matplotlib<3.10` | That pin governs `uv run --script`; in-process they run acmadDL's matplotlib (3.11 at the time of writing) and the figure tests pass on it. If a plot skill misbehaves after a matplotlib upgrade, that is the first suspect |
| `WeatherSkillError: ... need at least 2 points on 'time'` | Their analysis/monthly fetchers cannot stamp an interval from one time point — widen the window (two days, or two months for `weather-skills/cmip6`) |
| `ValueError: observation window ... not published yet` | The requested months lie past the skill's `--probe-latest` day — ask for an earlier month or drop `hindcast` for the trailing window |
| `ValueError: ... pass init='YYYY-MM-DD'` on a `weather-skills/*` forecast | These are issuance-keyed: a full date, one issuance per fetch; there is no reforecast stream |
| `MemoryError` on `weather-skills/chirps-daily` / `weather-skills/imerg-daily*` | Their skill loads the full global grid per day; acmaddl chunks by `window_days` (10) and crops per chunk — pass `months=` or a one-year `hindcast`, never a decade |

## OPeNDAP silent truncation and the degenerate-response guard

A large OPeNDAP request against NOAA PSL / THREDDS can be truncated server-side: netCDF4 prints `ERR: DAP DATADDS packet is apparently too short` to **stderr** and then hands back a **plausible zero-filled array** (right shape and dtype, wrong data) with **no exception**. Left unchecked it reaches the cache and re-serves on retry.

acmadDL now ships a guard (`reject_if_degenerate` / `DegenerateResponseError`) that detects a bitwise-constant, zero-filled, or all-NaN response. **It is not universal — know which path you are on:**

- **OPeNDAP observational chunk path** (`obs/ersst-v5`, `obs/ersst-v6`, `obs/cmap`, `obs/oisst-v2-highres`): the guard is **always on** and strict (`reject_all_nan=True`). Requests are bounded by `max_request_years` (5, or 2 for 0.25° OISST) **and** a response-size budget (4M values), and a seam-crossing region is issued as one contiguous request per segment; every piece is validated. A truncated *or* all-NaN chunk raises `DegenerateResponseError` before caching. This is why a **land-only bbox for `obs/ersst-v5`, `obs/ersst-v6` or `obs/oisst-v2-highres`** (ocean-only SST fields) raises — request ocean cells.
- **General fetch path** (every other product/adapter): the guard is **opt-in**. With the default `degenerate_attempts=1` acmaddl does **not** validate — a truncated response can still poison the cache. Pass `degenerate_attempts>1` on a fetch you don't trust to turn on validation (cache-miss responses validated before caching, cache hits re-validated to catch pre-existing poison) plus that many cache-bypass retries.
- **CCSR NMME** models use a related mechanism: entries with `single_year_fetch: true` chunk per year because the full-range request overflows the CCSR server and silently zero-fills.

If you suspect a poisoned entry from before you enabled the guard, purge it with `acmaddl cache clear --product X` and re-fetch with `degenerate_attempts>1`. Independent of the guard, sanity-check any large remote pull (non-zero variance, expected land/ocean mask) before trusting it.

The guard protects the *cache*; the complementary per-field check for a *workflow* is `acmaddl.usable(field, variable=...)` (see api.md): it strips fill and non-finite cells and reports whether what remains is non-empty, not all zero, and physically plausible (unit-aware, with a 0.1 % outlier tolerance). Run it on every model's `(hindcast, forecast)` before calibration — CCSR has served all-fill precipitation for whole targets, and which model does so changes month to month — and drop a failing model with a printed reason.

## Cache issues

- Cache root: `~/.nuthatch/caches` (override with `ACMADDL_CACHE_DIR` **before importing acmaddl**; power users: `NUTHATCH_ROOT_FILESYSTEM` / `NUTHATCH_LOCAL_FILESYSTEM`, which acmaddl only `setdefault`s). Scratch downloads: `~/.nuthatch/acmaddl/_tmp` (`ACMADDL_TMP_DIR`) — deliberately not the system tempdir, because macOS reaps `/var/folders/.../T/` and breaks pickled lazy datasets.
- Cache key: `(product, variable, date_range, region-bbox, init_months, init_date, target_months)` under namespace `acmaddl`, versioned by `_CACHE_VERSION` (currently **9**). A version bump invalidates all cached entries. Version 9 landed with the fix below, because it changes adapter output for an existing key. Polygon geometries never enter the key.
- `cache=False` bypasses nuthatch entirely (straight to adapter).
- Daily feeds that stop at their newest published day (`obs/arc2-daily`, `obs/rfe2-daily`, `obs/era5-land-daily`, like the `weather-skills/*` observations) fold today's UTC date into the `init_date` key slot when the requested window ends within 10 days of today, so a partly published month is re-fetched the next day instead of being served from cache forever. Older windows keep a stable key.
- Inspect / clear: `acmaddl cache list`, `acmaddl cache clear [--product X] [--yes]` (wraps `python -m nuthatch list/delete --namespace acmaddl`).
- **Sheerwater shadowing gotcha:** when `sheerwater` is co-installed, nuthatch's upward config search can escape `site-packages/acmaddl/` and adopt sheerwater's `nuthatch.toml`, which points the cache root at a private GCS bucket (`gs://sheerwater-datalake/...`) → 401s or fsspec crashes for users without those credentials. acmadDL defends twice: it ships a shadow `src/acmaddl/nuthatch.toml` (`filesystem = "file://~/.nuthatch/caches"`) and pins the env vars at import. If you still see GCS errors, check for an ambient `~/.nuthatch.toml` or env vars pointing at GCS. If nuthatch tries the private bucket first and **prompts interactively** (fatal in scripts/CI), skip it explicitly so reads fall through to the public anonymous mirror:

  ```toml
  # ~/.nuthatch.toml
  [tool.nuthatch]
  skipped_filesystems = ["gs://sheerwater-datalake/caches"]
  ```
- Datasets are **eagerly loaded** (`.load()`) before caching on purpose: pickling a lazy dataset stores only a "reopen this temp file" recipe that breaks across sessions.

## HTTP-product gotchas

- **Longitude convention on a 0..360 `http` source (fixed in `_CACHE_VERSION` 9).** The `http` adapter crops to the region inside each per-file download, *before* normalize sees the data. That crop used a plain `slice(lon_w, lon_e)`, so a bbox written in -180..180 against a 0..360 grid kept only its eastern half — a West African `[-8, 8]` request returned three longitudes instead of six — and normalize could not recover cells already dropped. It now selects longitude through `normalize.select_lon`, the same convention-aware helper the OPeNDAP adapter uses, and matches `obs/cmap` cell-for-cell. `obs/gpcp-v2-3` is the first `http` product on a 0..360 grid (CHIRPS and TAMSAT are both -180..180), which is why this surfaced now. **Any cache entry written before version 9 for a seam-crossing bbox holds the truncated domain** — the version bump retires them.
- **`FileNotFoundError: no file matching 'gpcp_v02r03_monthly_d2026NN_*.nc'`.** The requested month exists only as NCEI's `-preliminary` stream; `obs/gpcp-v2-3` deliberately matches the final product only. Request an earlier month, or add a `-prelim` entry.
- **`DegenerateResponseError` from a NOAA PSL product (what used to cause it, and what to check now).** Two separate defects made PSL zero-fill a request; both are fixed, and the always-on guard meant neither could ever return silent zeros.

  1. **A seam-crossing region was one malformed request.** `select_lon` covers a box spanning the source's longitude seam by concatenating two slices; lazily, over DAP, that became a single request PSL zero-filled **at every size** — an 80°×90° OISST box truncated even at 230k values, while the identical cells loaded fine (up to 2.76M values) as one contiguous request. The adapter now plans segments with `normalize.lon_selection_bounds` and issues one contiguous request per segment. This was the real cause of "large OISST requests fail"; region *size* was a red herring.
  2. **A year cap cannot bound a response.** One time step's size depends on the region's cell count, so `max_request_years: 2` is ~25M values globally at 0.25°. Requests are now also bounded by a size budget of 4M values — about half the measured ceiling (6.2M/24.9 MB loaded, 8.3M/33.2 MB truncated: a ~32 MiB server cap).

  If you still see this: check the region isn't land-only for an SST product (legitimately all-NaN, see above), and that the source itself isn't serving a bad period.
- **GPCC time axes.** Both `obs/gpcc-*` entries set `time_from_pattern`, taking time from the filename because their in-file axes are unusable (`day as %Y%m%d.%f`, and an unpadded `months since` that raises on decode). If you point a *new* product at that key, remember it assumes exactly one time step per file and raises otherwise.

## Install notes

- `pip install acmadDL`; `import acmaddl`. Python ≥ 3.12.
- Under **uv**, `[tool.uv] override-dependencies = ["zarr>=3.1.0", "xarray>=2026.7"]` resolves sheerwater's stale `zarr==2.18.3` / `xarray==2025.1.0` pins against icechunk (`zarr>=3`) and the Rhiza weather-skills group (`xarray>=2026.7`). Under plain pip, the `icechunk` extra is opt-in and the `weather-skills` group cannot be installed at all.
- **Rhiza weather-skills** (`weather-skills/*`): `uv sync --group weather-skills`. A dependency *group*, not an extra, because the three provider packages are git-pinned and PyPI rejects git URLs in published metadata. Pins live in `[tool.uv.sources]`; **moving a pin** means re-capturing `tests/fixtures/weather_skills` (`uv run python scripts/capture_weather_skills_fixtures.py`, `--real` with ECDS/Earthdata credentials) and bumping `fetch._CACHE_VERSION`, because the raw-fetch cache key cannot see the pin. Their scripts declare Python `<3.13` for `uv run --script`; acmaddl imports them instead, so 3.12-3.14 all work.
- Extras: `geo` (shapefile/geometry regions, geotiff band descriptions), `s3`, `icechunk`, `demo` (matplotlib, cartopy, rasterio), `dev` (pytest).
- Tests: `pytest` runs unit tests; markers `integration`, `cds`, `network` gate live-network suites.
