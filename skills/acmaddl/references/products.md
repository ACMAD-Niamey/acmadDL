# Product catalog

The catalog lives at `src/acmaddl/catalog.yaml`. Enumerate at runtime with `catalog.list_products()`; inspect any entry with `catalog.info("<product>")`. Canonical variables are always `precip`, `temp`, `sst` (availability varies per product). Below is the full catalog as of v0.1.0.

## NMME seasonal models (`nmme/*`) — no credentials

| Product | Routes (`source=`; default first) | Variables | Notes |
|---|---|---|---|
| `nmme/cfsv2` | `iri` (opendap) | precip, temp, sst | IRI only (CCSR does not serve CFSv2). 1° global; split+append hindcast [1982-2011] / forecast [2011-now]; targeted precip rate converted to seasonal `mm`; 24 populated members preserved (4 all-NaN trailing slots removed) |
| `nmme/ccsm4` | `iri` (opendap), `ccsr` | precip, temp, sst | IRI: one combined series 1982-now. CCSR: `single_year_fetch`; native names pr/tas/tos |
| `nmme/cesm1` | `iri` (opendap), `ccsr` | precip, temp, sst | IRI: one combined series 1982-now. CCSR: `single_year_fetch`; hindcast [1982-2026], forecast [2017-now] |
| `nmme/geoss2s` | `iri` (opendap), `ccsr` | precip, temp, sst | split streams on both; forecast M=10, hindcast M=4 (ends 2017); no start after Oct 2026 (GEOS-S2S-2 retired) |
| `nmme/spear` | `iri` (opendap), `ccsr` | precip, temp, sst | split streams on both; IRI has every monthly start 2020-12..2026-10, CCSR's forecast stream has gaps |
| `nmme/spearb` | `ccsr` | sst | |
| `nmme/cansipsic4` | `iri` (opendap), `ccsr`, `eccc` (eccc_datamart) | precip, temp, sst | split streams on all three (IRI split at 2024-06/07); SST is Kelvin on IRI. `eccc` is ECCC's own Datamart: the same runs posted on the last day of the previous month (8 days before NMME delivery), 1990–2020 hindcast plus starts from 2024-07 only, on half-degree cell centres (not bit-identical to the NMME copy; same members, same order) |

**Routes.** The NMME models are served by two hosts that both receive the NMME delivery: the IRI Data Library (no login for these datasets) and Columbia's CCSR, which mirrors the IRI ingest. Checked on the December 2026 cycle, the starts were on IRI the morning of the 8th (the NMME delivery day) while CCSR still ended at November; CCSR lagged a day or more in November as well. The catalog therefore sets `default_source: iri`, which is what `fetch(source="auto")` takes; `source="ccsr"` pins the mirror. Data fetched through a route other than the entry's own (`ccsr` for these entries) is cached under `<product>@<source>`. `catalog.sources("nmme/ccsm4")` lists the routes. Neither host serves CFSv2 except IRI, and neither has a GEOSS2S or SPEAR start after October 2026 (see the `default_source` comments in `catalog.yaml`).

CanSIPS-IC4 has a third route, `source="eccc"`: ECCC's MSC Datamart (`https://dd.weather.gc.ca/today/model_cansips/100km/`), the provider's own outlet, where a start is posted on the last day of the previous month (30 Nov 12:36 UTC for December 2026), eight days before IRI/CCSR. One GRIB2 per variable x start x lead (about 3.6 MB, all 40 members), read with cfgrib; a 1991-2020 three-month season is 90 files. It is not the default because the archive has no start for 2021-01..2024-06 (the hindcast is 1990-2020; the forecast directories before 2024-07 are the previous system with 20 members and are excluded by `forecast_from`), so a request touching those years raises and names `source="iri"` (or skips them with `allow_partial=True`), and because its grid is on half-degree centres where the NMME copy is on integer nodes: same members in the same order (anomaly correlation 0.99 per member, ensemble-mean correlation 0.9997 on the December 2026 and January 1990 starts), but not bit-identical. Use it for the current start when the NMME hosts do not have it yet, with the 1991-2020 hindcast from the same route.

SPEAR's issuance is irregular (GFDL contributes quarterly since July 2025; no November or December 2026 start anywhere) and GEOSS2S is retired (GEOS-S2S-2 discontinued in 2026; the successor is not in the NMME). A packer should drop a missing start of either rather than fail; see the notes in `catalog.yaml`.

**CPC ensemble-mean predictors (no NMME host at all).** `acmaddl.cpc_nmme_predictor(model, variable, region, target, hindcast, forecast_year, ic=None)` reads CPC's pre-formatted CPT seasonal files for any target season starting one to six months after the IC month (`ic`, default the month before the season), for `cfsv2`, `cmc1`, `cmc2`, `nasa`, `ncar_ccsm4`, `ncar_cesm1`, `nmme` and `sst`/`precip`/`tmp2m`. `acmaddl.cpc_nmme_ensmean(model, variable, region, init, target, hindcast)` reads CPC's monthly ensemble-mean netCDF directory (`netcdf/{mon}{yyyy}ic/{MODEL}/`, one 3 MB file per start year) for `NCAR_CCSM4`, `NCAR_CESM1`, `CFSv2`, `CanESM5`, `GEM5.2_NEMO` (aliases `ccsm4`, `cesm1`, `cfsv2`, `cmc1`, `cmc2`) and any season. Both return `(hindcast, forecast)` with a singleton `member`: usable for CCA and Logit, not for eReg, Kharin or analogues.

Deprecated aliases (emit `DeprecationWarning`, resolve to base products): `nmme/cfsv2-forecast`, `nmme/ccsm4-iri`, `nmme/ccsm4-hindcast`, `nmme/geoss2s-forecast`, `nmme/geoss2s-hindcast`, `nmme/cesm1-hindcast`, `nmme/spear-hindcast`, `nmme/spearb-hindcast`, `nmme/cansipsic4-hindcast`.

The CCSR adapter also normalizes longitude from 0-360 to [-180, 180]. Entries marked `single_year_fetch: true` (`nmme/ccsm4`, `nmme/cesm1`, `nmme/geoss2s`, `nmme/spear`) issue one DAP request per year: the full-range hindcast request overflows the CCSR server and silently zero-fills, so acmaddl chunks it. This is the CCSR analogue of the OPeNDAP `max_request_years` guard (see the NOAA PSL products below).

CanSIPS-IC4 precipitation uses different CCSR dataset paths by stream: `hindcast/prcp` and `forecast/pr` (both contain the native variable `pr`). The catalog records this with a stream-specific `path_name` mapping.

Two practical caveats from operational use:

- **Real-time vs hindcast availability differ per model and drift over time** — a model can have a full 1991-2020 hindcast but publish no current-month forecast (SPEAR in mid-2026), or a hindcast too short for a 30-year baseline (GEOSS2S ends 2017). Probe before committing a roster: `check_product(p, probe_remote=True)` or a cheap single-year fetch of the current init.
- **Collapsed targeted precip is delivered in `mm`** — this is uniform across NMME, C3S/CDS, and IRI when using `year_index=True` or `assemble()`. Lead-resolved fetches retain per-step units. CFSv2 without `target=` remains `mm/day` because no accumulation window exists.

## C3S seasonal models (`c3s/*`) — Copernicus CDS credentials (`~/.cdsapirc`)

All fetch precip/temp/sst, monthly or daily cadence via the `cds` adapter:

`c3s/ecmwf`, `c3s/ecmwf-monthly`, `c3s/eccc-cansips`, `c3s/eccc-cansipsv3`, `c3s/eccc-daily`, `c3s/meteofrance`, `c3s/meteofrance-daily`, `c3s/cmcc`, `c3s/cmcc-daily`, `c3s/cmcc-sps4`, `c3s/cmcc-sps4-daily`, `c3s/dwd`, `c3s/dwd-daily`, `c3s/dwd-gcfs21`, `c3s/ukmo`, `c3s/ukmo-daily`, `c3s/jma`, `c3s/jma-cps2`.

Notes:
- `year_index=True` / `assemble()` calendar-weights monthly rates or sums deaccumulated daily leads, returning seasonal precipitation in `mm`. A lead-resolved fetch remains `mm/day`.
- Each dataset's licence must be accepted once in the CDS web UI; a 403 error names the missing licence.
- Some entries have retired real-time streams (hindcasts still fetch; no new forecasts) — check `catalog.info(p)` for `deprecated_after` / `deprecation_note`.
- `c3s/ecmwf-seas51c` uses the **iridl** adapter (needs `~/.pycpt_dlauth`), is deprecated after 2026-04-30 with successor `c3s/ecmwf-monthly`, and carries precip/sst only.
- CDS accumulated-precip variables are deaccumulated over `lead_time` automatically (`accumulated: true` in the catalog).

## Sub-seasonal (S2S)

| Product | Adapter | Credentials | Notes |
|---|---|---|---|
| `c3s/ecmwf-s2s` | cds (ECDS endpoint `https://ecds.ecmwf.int/api`) | ECDS account — **separate from Copernicus CDS** | precip, sst; 1.5°; date-keyed via `init="YYYY-MM-DD"`; `reforecast=True` switches to the `s2s-reforecasts` collection (on-the-fly hindcasts) |

A legacy MARS adapter exists as an S2S reforecast-only fallback (needs `~/.ecmwfapirc`); it raises unless used with `reforecast=True` plus `hindcast` and `region`.

## Reanalysis (`obs/era5*`) — Copernicus CDS credentials

| Product | CDS dataset | Variables | Resolution | Range |
|---|---|---|---|---|
| `obs/era5` | reanalysis-era5-single-levels-monthly-means | temp, precip, sst | 0.25° | 1940-2025 |
| `obs/era5-land-monthly` | reanalysis-era5-land-monthly-means | precip, temp, **pev** | 0.1° | 1950-2025 (no sst) |
| `obs/era5-land-daily` | derived-era5-land-daily-statistics | temp (daily mean, °C) | 0.1° | 1950-present (~6-day lag) |

`obs/era5-land-daily` is the daily mean of the 24 hourly 2 m temperatures of each UTC day, computed by CDS on request (`daily_statistic: daily_mean`, `time_zone: utc+00:00`, `frequency: 1_hourly`, from the entry's `cds_request` block). That collection takes one year and one month per request, so the adapter sends one request per (year, month) and concatenates them; a multi-year pull is many CDS jobs, each queued separately (verified 2026-11-25: one month over a Kenya box was queued ~1.5 min and computed ~2 min). The current month is requested only up to 6 days before today (UTC). `time` is stamped at 00:00 of each day; aggregate to dekads downstream.

## CHIRPS native (UCSB, `http` adapter) — no credentials, heavily rate-limited

All precip-only, 0.05°, `fill_value: -9999`:

| Product | Format | Cadence |
|---|---|---|
| `obs/chirps-v2-monthly` / `obs/chirps-v3-monthly` | COG | monthly |
| `obs/chirps-v2-daily` / `obs/chirps-v3-daily` | NetCDF | daily (**v3 daily ≈ 23.5 GiB/file** — downloaded whole, then cropped) |
| `obs/chirps-v2-pentad` / `obs/chirps-v3-pentad` | COG | pentad |
| `obs/chirps-v2-dekad` / `obs/chirps-v3-dekad` | COG | dekad |
| `obs/chirps-v3-dekad-tif` | TIF (range-readable) | dekad — **final** gauge-corrected stream, 1981-~2025 |
| `obs/chirps-v3-dekad-prelim` | TIF | dekad — **preliminary** near-real-time (~1-dekad lag), rolling `forecast_range: [2024, null]` |
| `obs/chirps-v3-pentad-tif` | TIF (range-readable) | pentad — **final** gauge-corrected stream, 1981-present (~1-month lag) |
| `obs/chirps-v3-pentad-prelim` | TIF | pentad — **preliminary** near-real-time (~1-pentad lag), rolling `forecast_range: [2024, null]` |
| `obs/chirps-v2-annual` / `obs/chirps-v3-annual` | TIF | annual |

`obs/chirps-v3-dekad-tif` / `-prelim` and `obs/chirps-v3-pentad-tif` / `-prelim` are 0.05° GeoTIFF streams, one raster per calendar dekad or pentad, stamped at the period start (dekads day 1/11/21; pentads 1/6/11/16/21/26, pentad 6 running to month end), with `request_interval: 3.0`, `fill_value: -9999` and precip in `mm` per period. In each pair the tif stream is the completed, gauge-corrected archive; the prelim stream fills the current-season tail before the final product catches up. Splice prelim onto the tif stream (prelim for the trailing periods, tif for everything settled) for a continuous near-real-time record. Verified 2026-11-25: one prelim pentad (2026-11 pentad 4, Africa box) took 104 s through the paced range reader, stamped `2026-11-16`, ocean masked to NaN.

`data.chc.ucsb.edu` enforces two per-IP limits, published in CHC's own downloader ([chc-ucsb/chc-data-download](https://github.com/chc-ucsb/chc-data-download), "Downloading Politely"): clients that keep sending more than **about 2 requests/second** (directory listings included) are **blocked for several hours**, and more than 20 open connections get HTTP 429. CHC asks for about 1 request/second in total, from one connection. The limits count everything behind the same public IP. The catalog sets `request_interval: 3.0` on the COG/TIF entries, and `1.0` with `max_workers: 2` on the NetCDF ones. For COG/TIF the interval spaces each range request (acmadDL reads these with its own paced reader, a few requests per file, not GDAL's `/vsicurl/`, which sent ~60 unpaced requests per file). The server also sends plain HTTP 429s well below the published rate (seen 2026-11-12 at spacings from 1 s to 30 s, cause unknown); acmadDL waits each one out (15, 30, 60 s) and carries on at up to one request per 10 s, so a pull can take much longer than the file count suggests. A 403, a persistent 429 or no answer raises `ServerBlockedError` and stops the pull. Native pentad/dekad/annual keep `mm` totals rather than `mm/day`.

## Rhiza / Sheerwater mirrors (`sheerwater` adapter, public GCS Zarr, 0.25°) — no credentials

| Product | Source | Notes |
|---|---|---|
| `obs/chirps-v3-daily-rhiza` | chirps_v3 | preferred over native v3 daily for routine use. 0.25° (coarsened from native 0.05°); archive covers ~2000 to mid-2024 — no current-season data |
| `obs/chirps-v2-dekadal-rhiza` | chirps_v2 (`agg_days: 10`) | 10-day **rolling** aggregate — NOT calendar dekads (native `obs/chirps-v2-dekad` is calendar); used by the deepscale S2S testbed |
| `obs/chirps-live-rhiza` | chirps.chirps_raw_live | 0.05°, near-real-time (~8-day lag), `recompute`/`cache_mode: write`; used by the deepscale S2S testbed. **Known issue:** upstream sheerwater removed `chirps_raw_live` (AttributeError) — see troubleshooting |
| `obs/imerg` | imerg_final | satellite precip |
| `obs/ghcn` | ghcn_avg | station-derived temp |

Sheerwater reads public GCS anonymously (a benign gcsfs "Could not determine bucket type" warning is filtered). Bbox regions become a global lazy fetch + client-side crop. The sheerwater adapter adds no cache of its own (sheerwater is already nuthatch-cached upstream).

## NOAA PSL OPeNDAP observations (`opendap` adapter) — no credentials

Whole-file NetCDF served over NOAA PSL's THREDDS/OpenDAP endpoint. The PSL server silently zero-fills (and prints `ERR: DAP DATADDS packet is apparently too short` to stderr) rather than erroring when a request is one it can't answer, so the adapter requests the record in pieces and validates each. This obs-chunk path runs the **always-on** degenerate-response guard (`reject_all_nan=True`) — a zero-filled *or* all-NaN chunk raises `DegenerateResponseError` before it can be cached.

Two things bound a request, and both are needed (probe-verified 2026-09-02):

- **`max_request_years`** (catalog, 5 for the 2°/2.5° products, 2 for 0.25° OISST) — an upper bound on years per request.
- **A response-size budget** (4M values, ~half the observed ~32 MiB PSL cap) — because the size of one time step depends on how many cells the region covers, the same year count that is safe at 2° is hopeless at 0.25°. A wide region is therefore split into sub-year requests automatically, so any region size works, global included.

**A seam-crossing region becomes two separate requests.** `select_lon` answers a box spanning the source's longitude seam (e.g. an Africa box -30..60 on a 0..360 grid) by concatenating two slices; done lazily that is a single malformed DAP request, which PSL zero-fills **at every size** — an 80°×90° OISST box truncated even at 230k values, while the same cells loaded fine as one contiguous request. The adapter now plans the segments with `normalize.lon_selection_bounds` and issues one contiguous request per segment, joining the loaded results.

| Product | Variable | Native → canonical | Resolution | Coverage | Notes |
|---|---|---|---|---|---|
| `obs/ersst-v5` | sst | `sst` degC → C | 2.0° monthly | ~1954-present | NOAA Extended Reconstructed SST v5. Reference SST for the 1991-2020 WMO baseline (ONI/RONI/IOD verification). Latitude stored N→S upstream; the adapter sorts it ascending. |
| `obs/ersst-v6` | sst | `sst` degC → C | 2.0° monthly | ~1954-present | NOAA Extended Reconstructed SST v6, the successor to `obs/ersst-v5` on the same PSL server, grid and file layout (upstream record starts 1850; catalogued from 1954 like v5). A different reconstruction (Huang et al. 2025), so values differ from v5 — do not mix the two within one baseline or index series. |
| `obs/cmap` | precip | `precip` mm/day (native) | 2.5° monthly | ~1979-present | CPC Merged Analysis of Precipitation (gauge+satellite), the natively-served NetCDF sibling of the IRIDL-only CAMS-OPI. |
| `obs/oisst-v2-highres` | sst | `sst` degC → C | 0.25° monthly | Sep 1981-present | NOAA OISST v2.1 (AVHRR-only high-res), the fine-grid sibling of `obs/ersst-v5`. PSL also publishes the whole record as one ~2.2 GB HTTP file; this entry deliberately uses OPeNDAP so requests are subset server-side. `max_request_years: 2`, further tightened by the response-size budget — a global month is ~1.04M cells, 64× ERSST's. Any region size works, global included. |

**GOTCHA (SST land mask):** because the obs-chunk guard rejects all-NaN chunks, requesting a **land-only** bbox for `obs/ersst-v5`, `obs/ersst-v6` or `obs/oisst-v2-highres` (ocean-only SST fields) raises `DegenerateResponseError` — the chunk is legitimately all-NaN over land. Request an ocean-containing region.

## TAMSAT (`http` adapter, JASMIN public) — no credentials

| Product | Variable | Native → canonical | Resolution | Coverage | Notes |
|---|---|---|---|---|---|
| `obs/tamsat` | precip | `rfe` → precip, **mm/month** | 0.0375° monthly | ~1983-2025 | TAMSAT v3.1 monthly rainfall estimate (Reading), one NetCDF per (year, month) on JASMIN's public server (`request_interval: 0.5`, `fill_value: -999`). **Africa land-only.** |
| `obs/tamsat-pentad` | precip | `rfe` → precip, **mm** per pentad | 0.0375° pentad | 1983-present (~1-day lag) | One NetCDF per pentad (`pentadal/{year}/{month}/rfe{year}_{month}-pt{1..6}.v3.1.nc`). |
| `obs/tamsat-dekad` | precip | `rfe` → precip, **mm** per dekad | 0.0375° dekad | 1983-present (~1-day lag) | One NetCDF per dekad (`dekadal/.../rfe{year}_{month}-dk{1..3}.v3.1.nc`). |
| `obs/tamsat-pentad-anomaly` | precip | `rfe` → precip, **mm anomaly** | 0.0375° pentad | 1983-present (~1-day lag) | Departure from TAMSAT's 1983-2012 pentad climatology (`pentadal-anomalies/`). |
| `obs/tamsat-dekad-anomaly` | precip | `rfe` → precip, **mm anomaly** | 0.0375° dekad | 1983-present (~1-day lag) | Departure from TAMSAT's 1983-2012 dekad climatology (`dekadal-anomalies/`). |

TAMSAT keeps `mm/month` totals (`target_units: mm/month`) rather than converting to `mm/day` — check `attrs["units"]` before mixing with rate-based products. The native grid is ~3.7M cells; coarsen (`grid_res=`/`regrid_to=`) before CCA or any dense operation.

**Pentad/dekad time stamps.** Each TAMSAT pentad/dekad file holds one step stamped at the period **end** (Oct dekad 1 → `2026-10-10`, Oct pentad 6 → `2026-10-31`). The four entries set `time_from_pattern: true`, so acmadDL restamps each file to the period **start** (dekads day 1/11/21; pentads 1/6/11/16/21/26), the convention every sub-monthly acmadDL product uses. TAMSAT days begin 06:15 UTC. The files declare `_FillValue -9999` (masked on open; the entries also set `fill_value: -9999`) and carry `rfe_filled` beside `rfe`, which passes through unused. A period posts the day after it ends, so a fetch of the current month needs `allow_partial=True` for the periods not yet published.

## NOAA CPC Africa daily rainfall (`cpc_binary` adapter, CPC FTP over HTTPS) — no credentials

The FEWS NET daily estimates CPC publishes as raw big-endian float32 binaries, the same family `obs/cams-opi` (CAMS-OPI v0208, monthly, 2.5°, field 3 of 7) is read from, but one gzipped file per **day** holding a single field.

| Product | Variable | Native → canonical | Resolution | Coverage | Notes |
|---|---|---|---|---|---|
| `obs/arc2-daily` | precip | field 0 → precip, mm/day | 0.1° daily | 1983-present (~1-day lag) | Africa Rainfall Climatology v2: 3-hourly GPI + GTS gauges only, homogeneous by design — the one for climatologies and anomalies. |
| `obs/rfe2-daily` | precip | field 0 → precip, mm/day | 0.1° daily | 2001-present (~1-day lag) | Operational Rainfall Estimate v2: gauges + GPI + SSM/I + AMSU. Inputs changed over time; CPC warns some 2005 pixels exceed 300 mm/day. |

Both: 751 × 801 cells, lon -20..55, lat -40..40, rows stored south to north, missing = -999 → NaN. Each day runs 06Z-06Z starting on the file's date; `time` is that date. Georeferencing verified 2026-11-25: the 2026-10-15 grids of both products read through `acmaddl.fetch` are bitwise identical, cell for cell (601,551 cells), to CPC's own GeoTIFFs of that day (`.../arc2/geotiff/africa_arc.YYYYMMDD.tif.zip`, `.../rfe2/geotiff/africa_rfe.YYYYMMDD.tif.zip`).

**Missing days are left out, not fatal.** A daily fetch enumerates every day of the requested years (pruned by `months=`), never past yesterday (UTC); without `hindcast` it returns the trailing 10 days. A day the server lacks (HTTP 404, a tiny body) or whose grid is entirely -999 is skipped and listed in `ds.attrs["missing_dates"]` (ISO strings), so `ds.sizes["time"] + len(ds.attrs["missing_dates"])` is always the number of days asked for. Check it before summing days into a pentad or dekad. ARC2 publishes a file for every date but marks its missing days (listed in `ARC2_missing_dates.txt`, e.g. 20 of the 31 days of January 1983) as all -999; RFE2 has three dates with no file at all (2004-07-24, 2007-11-13, 2019-06-16, as of 2026-11-25). Any other failure (timeout, 5xx) is retried (`max_retries`) and then raises, unless `allow_partial=True`, which lists that day as missing too. Downloads run two at a time (`max_workers: 2`); each file is ~0.25-0.65 MB gzipped (a month took ~25-35 s on 2026-11-25). Each day is cropped to `region` as it arrives, but an uncropped year is ~0.9 GB in memory, so pass a region for long pulls. `missing_dates` is a list in memory; written to NetCDF, a one-element list reads back as a plain string.

## GPCC gauge analyses (`http` adapter, DWD open data) — no credentials

Monthly **gauge-only** 1° analyses from the Global Precipitation Climatology Centre, served as gzipped NetCDF on DWD's open-data server. Gauge-only, so they complement the satellite-merged products (`obs/cmap`, `obs/gpcp-v2-3`) rather than duplicating them.

| Product | Variable | Native → canonical | Resolution | Coverage | Notes |
|---|---|---|---|---|---|
| `obs/gpcc-monitoring-v2020` | precip | `p` → precip, **mm/month** | 1.0° monthly | 1982-present (~2-month lag) | The quality-controlled monitoring analysis. Carries seven further fields beside `p` (gauge count `s`, interpolation/gauge errors, solid+liquid fractions) which pass through unused. |
| `obs/gpcc-first-guess` | precip | `p` → precip, **mm/month** | 1.0° monthly | **2013**-present (~1-month lag) | Near-real-time first guess from far fewer stations; superseded by the monitoring product once it catches up. |

Both keep native monthly **totals** as `mm/month` (the `obs/tamsat` convention) rather than dividing by a flat 30 into a fake daily rate. Latitude is stored north-to-south upstream; normalize sorts it ascending.

**COVERAGE CAVEAT (`obs/gpcc-first-guess`):** the year directories on DWD go back to 2004, but 2004-2012 hold **only** legacy GrADS binaries (`gpcc_first_guess_MM_YYYY.gz`). The `.nc.gz` files this entry fetches begin in **2013**, which is where `hindcast_range` starts. Use `obs/gpcc-monitoring-v2020` for anything earlier.

**Why both declare `time_from_pattern`:** neither in-file time axis is usable as served. `monitoring_v2020` writes `20240301.0` with units `day as %Y%m%d.%f` — a GrADS convention, not CF `"<unit> since <epoch>"`, so nothing decodes it. `first_guess` writes `0` with units `months since 2024-3-1` — unpadded, so `decode_times=True` raises outright, and since every file says `0` against its own reference month, concatenating them without per-file stamping collapses the whole record onto a single date. The adapter therefore takes the `(year, month)` that built each URL as the authority. The files are also gzipped, which the adapter expands before opening.

## GPCP v2.3 (`http` adapter, NOAA NCEI) — no credentials

| Product | Variable | Native → canonical | Resolution | Coverage | Notes |
|---|---|---|---|---|---|
| `obs/gpcp-v2-3` | precip | `precip` mm/day (native) | 2.5° monthly | 1979-present (~3-month lag) | Satellite-gauge merged precipitation from the producing archive (NCEI). Native `mm/day`, matching `obs/cmap`. Files carry `precip_error` and CF bounds variables alongside `precip`; the bounds are dropped on the way out. |

NCEI stamps every filename with its processing date (`gpcp_v02r03_monthly_d202403_c20240607.nc`), which no static pattern can predict, so the entry's `file_pattern` ends in a `*` and the adapter resolves it against the directory listing (one listing per year, so a 45-year pull costs 45 listings, not 540). If a month was reprocessed and appears twice, the later `_c<date>` wins.

**GOTCHA (preliminary stream):** the same directory holds a `gpcp_v02r03-preliminary_monthly_…` stream for months the final product hasn't reached yet. The literal part of the pattern excludes it, so `obs/gpcp-v2-3` is always the settled product — a request for a month that only exists as preliminary raises `FileNotFoundError` rather than quietly returning a provisional estimate. Add a separate `-prelim` entry if the current-season tail is ever needed, the way `obs/chirps-v3-dekad-tif` / `-prelim` are paired.

## CHC CHIRPS-GEFS short-range forecasts (`http` adapter, issuance-keyed) — no credentials

These carry an `issuance` catalog block: they are keyed by an issuance date, not a season. Fetch with `init="YYYY-MM-DD"` (a single issuance) or a **sequence** of `YYYY-MM-DD` dates (many issuances stacked on `init_time`). A season `target` cannot be combined with them; select the target window from `lead_time` afterwards. See `references/data-conventions.md` for the `init_time`/`lead_time`/`valid_time` output layout.

| Product | Variable | Resolution | Leads | Coverage | Notes |
|---|---|---|---|---|---|
| `chc/chirps-gefs-daily` | precip mm/day | 0.05° daily | 16 daily leads (`leads: [0, 15]`, lead 0 = issuance day) | hindcast 2001-2019, forecast 2021-present — **2020 absent** | CHIRPS3-GEFS daily precip forecast, issued daily. Aggregate to dekads/pentads downstream rather than fetching CHC's separately-keyed dekad product. |
| `chc/chirps-gefs-15day` | precip mm | 0.05°, 15-day accumulation | single lead (`leads: [0, 0]`) | hindcast 2001-2019, forecast 2021-present | One accumulated 15-day total per issuance. **GOTCHA:** `valid_time` marks the window's **start** (the [init, init+15d) window), not its end. |

Both share the CHC rate limit (`request_interval: 3.0`; blocked for hours above ~2 req/s). The 2001-2019 window is the GEFSv12 reforecast era.

## Weather skills (`weather-skills/*`, `weather-skills` adapter) — `uv sync --group weather-skills`

The `weather-skills/*` products run [Rhiza Research's weather-skills](https://github.com/weather-skills/weather-skills-catalog) fetcher scripts **unmodified, in-process**, and reshape only their output. Install the dependency group first (`uv sync --group weather-skills`; see [Installation](#installation)). What they share:

- **Forecasts are one issuance per fetch**: `init="YYYY-MM-DD"`. There is no reforecast stream, so they cannot feed `assemble()` hindcast tuples; for ECMWF S2S reforecasts keep using `c3s/ecmwf-s2s` with `reforecast=True`.
- **Member 0 is the control run** and is kept; `forecast_members` counts it.
- **`lead_time` is a `timedelta64` of native steps** (daily for ECMWF S2S, 3-6 hourly for IFS-ENS and GEFS, one step for a SubC outlook); `time` is the derived valid time. Aggregate downstream.
- **Observation windows** come from `hindcast=(y, y)` plus `months=[...]`, clipped to the skill's own published latest day; without `hindcast` you get the trailing 10 days. `weather-skills/chirps-daily` and `weather-skills/imerg-daily*` load the full global grid per day upstream, so acmadDL fetches them in 10-day chunks and crops each chunk as it loads — keep those windows short.
- **Provenance** travels with the data: their `weather_skills_history` and `weather_skills_source` attributes stay on the output (so their `provenance` skill reads our files), plus `weather_skills_name`, `weather_skills_version` and `weather_skills_pin` (the provider commit).
- `weather-skills/ifs-ens-46d` is the same ECMWF extended-range ensemble as `weather-skills/ecmwf-s2s`, served credential-free and without the 2-day embargo from the dynamical.org open catalog.
- The ICON-EU and MRMS entries are regional (Europe, CONUS); an African bounding box returns an empty selection. They are catalogued for completeness. dynamical.org's HRDPS and HRRR datasets sit on projected grids, which their fetcher refuses, so they are not catalogued.

Entry knobs (`adapter: weather_skills`): `provider` (distribution, default `weather-skills`; `chc-skills` for SubC), `skill` (the `skills/<skill>/scripts/*.py` to run), `entrypoint` (default `fetch`), `argv` (CLI template with `{init}` `{bbox}` `{start}` `{end}` `{variable}`; `{init}` marks a forecast, `{start}`/`{end}` an observation window), `requires_region`, `window_days` (chunk + crop for global observation fetchers), `credentials: ecds`, `probe_latest` (`true` or a token list; also clips observation windows), `allow_future` (CMIP6), `end_exclusive` (dynamical-fetch analyses slice their time axis to `--end-time 00:00`; acmaddl asks for end+1 and trims back so the last day keeps its sub-daily steps). The provider packages are pinned to commits in `pyproject.toml` `[tool.uv.sources]`; moving a pin re-captures `tests/fixtures/weather_skills` (`scripts/capture_weather_skills_fixtures.py`) and bumps `fetch._CACHE_VERSION`.

**Forecasts**

| Product | Skill (dataset) | Variables | Cadence | Members | Credentials |
|---|---|---|---|---|---|
| `weather-skills/ecmwf-s2s` | ecmwf-fetch | precip, temp, sst, d2m, mx2t6, mn2t6, u10, v10, msl, cape, tcw | daily | 101 | ECDS |
| `weather-skills/ifs-ens-15d` | dynamical-fetch (`ecmwf-ifs-ens-forecast-15-day-0-25-degree`) | precip, temp | 3-6 hourly | 51 | none |
| `weather-skills/ifs-ens-46d` | dynamical-fetch (`ecmwf-ifs-ens-forecast-46-day-daily-1-5-degree`) | precip, temp, tmax, tmin, sst | daily | 101 | none |
| `weather-skills/ifs-ens-46d-6h` | dynamical-fetch (`ecmwf-ifs-ens-forecast-46-day-6-hourly-1-5-degree`) | precip, tmax, tmin | 6 hourly | 101 | none |
| `weather-skills/aifs-ens` | dynamical-fetch (`ecmwf-aifs-ens-forecast`) | precip, temp | 6 hourly | 51 | none |
| `weather-skills/aifs-single` | dynamical-fetch (`ecmwf-aifs-single-forecast`) | precip, temp | 6 hourly | - | none |
| `weather-skills/gefs-35d` | dynamical-fetch (`noaa-gefs-forecast-35-day`) | precip, temp | 3-6 hourly | 31 | none |
| `weather-skills/gfs` | dynamical-fetch (`noaa-gfs-forecast`) | precip, temp | 3 hourly | - | none |
| `weather-skills/icon-eu-5d` | dynamical-fetch (`dwd-icon-eu-forecast-5-day`) | precip, temp | hourly | - | none |
| `weather-skills/subc-mme-7d` | subc-mme-fetch (`7d`) | precip, temp, sst, tasmax, tasmin, tdps | 7-day outlook | - | none |
| `weather-skills/subc-mme-15d` | subc-mme-fetch (`15d`) | precip, temp, sst, tasmax, tasmin, tdps | 15-day outlook | - | none |
| `weather-skills/subc-mme-30d` | subc-mme-fetch (`30d`) | precip, temp, sst, tasmax, tasmin, tdps | 30-day outlook | - | none |

**Observations and analyses**

| Product | Skill (dataset) | Variables | Cadence | Members | Credentials |
|---|---|---|---|---|---|
| `weather-skills/gefs-analysis` | dynamical-fetch (`noaa-gefs-analysis`) | precip, temp | 3 hourly | - | none |
| `weather-skills/gfs-analysis` | dynamical-fetch (`noaa-gfs-analysis`) | precip, temp | hourly | - | none |
| `weather-skills/imerg-early-30min` | dynamical-fetch (`nasa-imerg-analysis-early`) | precip | half-hourly | - | none |
| `weather-skills/imerg-late-30min` | dynamical-fetch (`nasa-imerg-analysis-late`) | precip | half-hourly | - | none |
| `weather-skills/mrms-hourly` | dynamical-fetch (`noaa-mrms-conus-analysis-hourly`) | precip | hourly | - | none |
| `weather-skills/chirps-daily` | chirps-fetch | precip | daily | - | none |
| `weather-skills/imerg-daily` | imerg-fetch (`late`) | precip | daily | - | Earthdata |
| `weather-skills/imerg-daily-final` | imerg-fetch (`final`) | precip | daily | - | Earthdata |
| `weather-skills/era5` | arco-era5-fetch | precip, temp, sst | hourly | - | none |
| `weather-skills/oisst-daily` | oisst-fetch | sst | daily | - | none |
| `weather-skills/smap-daily` | smap-fetch | soil_moisture | daily | - | Earthdata |
| `weather-skills/cmip6` | cmip6-fetch (`ssp245`) | precip, temp | monthly | - | none |

`weather-skills/cmip6` pins one model/scenario (`GFDL-CM4`, `ssp245`, `Amon`); other combinations are a copied catalog block with different `argv`. Request at least two months (their skill needs two time points to stamp an interval). Not catalogued (round two): station-shaped skills (GHCN, TAHMO, OpenAQ — `(time, station_id)` is a new shape for acmaddl), ecmwf-fetch pressure-level fields (`vertical` dim), kenya-forecast-fetch, and the CHC image fetchers.

## Catalog entry anatomy

Each variable block in a product declares:

```yaml
variables:
  precip:
    native_name: prate      # upstream name (short_name optional fallback)
    units: kg m-2 s-1       # source units
    target_units: mm/day    # canonical output units
    accumulated: true       # optional: deaccumulate over lead_time
    fill_value: -9999       # optional: masked to NaN
    scale: -1.0             # optional: multiplier applied AFTER the conversion
                            # and AFTER fill_value masking. For a source whose
                            # SIGN convention differs from acmaddl's — ERA5-Land
                            # pev is a negative upward flux.
```

Product-level keys of interest: `adapter`, `grid`, `hindcast`/`forecast` year ranges, split-stream config, `member_reduce`, `request_interval`, `max_workers`, `alias_of`, `deprecated_after`, `successor`, `deprecation_note`, `pending_url`.

Two `http`-adapter keys are worth knowing:

- **`time_from_pattern: true`** — take the time coordinate from the `(year, month)` that built each filename instead of the file's own axis, stamped per file **before** the concat, and skip CF time decoding entirely. For sources whose in-file encoding is undecodable or not self-contained (both GPCC streams). A file holding more than one time step raises rather than being mislabelled.
- **`*` in `file_pattern`** — resolved against the server's directory listing, for filenames carrying something unpredictable (NCEI's processing-date suffix). No match raises `FileNotFoundError`; several matches take the lexically greatest name.

A `.gz` URL is gunzipped automatically — no key needed, since the suffix is unambiguous.

`cpc_binary` entries describe the raw grid in a `binary` block (`nx`, `ny`, `x0`, `dx`, `y0`, `dy`, `n_fields`, `dtype`, `undef`) and pick the field with the variable's `field_index`. A `{day:02d}` field in `file_pattern` makes the entry daily (see the NOAA CPC section).

`cds` entries on a `DAILY_STATISTICS` collection (`derived-era5-land-daily-statistics`) take a `cds_request` block of fixed request keys (`daily_statistic`, `time_zone`, `frequency`) and an optional `latency_days` (default 6).
