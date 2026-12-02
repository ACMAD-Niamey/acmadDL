"""Daily path of the cpc_binary adapter (obs/arc2-daily, obs/rfe2-daily).

No network: `CPCBinaryAdapter._download` (the adapter's network boundary) is
monkeypatched to serve synthetic big-endian float32 grids per URL. Enumeration,
the missing-day contract, cropping, stamping and the monthly path's regression
are the real adapter code.
"""
import sys
import urllib.error
from datetime import date, datetime, timezone

import numpy as np
import pytest

import acmaddl
from acmaddl import catalog
from acmaddl.adapters import cpc_binary
from acmaddl.adapters.cpc_binary import CPCBinaryAdapter, _daily_dates

NX, NY = 4, 3
UNDEF = -999.0


def _config(**extra):
    cfg = {
        "adapter": "cpc_binary",
        "source_url": "https://ftp.example.invalid/arc2/bin",
        "file_pattern": "daily_clim.bin.{year}{month:02d}{day:02d}.gz",
        "binary": {"nx": NX, "ny": NY, "x0": 30.0, "dx": 1.0, "y0": -1.0, "dy": 1.0,
                   "n_fields": 1, "dtype": ">f4", "undef": UNDEF},
        "variables": {"precip": {"native_name": "precip", "field_index": 0,
                                 "units": "mm/day", "target_units": "mm/day"}},
        "_verbose": False,
        "_max_retries": 0,
    }
    cfg.update(extra)
    return cfg


def _grid(day, ny=NY, nx=NX):
    """Row r, column c holds day*100 + r*10 + c, as big-endian float32 bytes."""
    r, c = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    return (day * 100.0 + r * 10.0 + c).astype(">f4").tobytes()


def _serve(monkeypatch, responses=None, requested=None, default=None):
    """Patch _download: a per-day override from `responses` (bytes, None for
    'not there', or an exception to raise), else `default(day)` (a small
    synthetic grid unless given)."""
    responses = responses or {}
    default = default or _grid

    def fake(url, strict=False):
        assert strict, "the daily path must ask for strict downloads"
        stamp = url.rsplit(".", 2)[-2]          # ...bin.YYYYMMDD.gz
        if requested is not None:
            requested.append(stamp)
        if stamp in responses:
            value = responses[stamp]
            if isinstance(value, Exception):
                raise value
            return value
        return default(int(stamp[-2:]))

    monkeypatch.setattr(CPCBinaryAdapter, "_download", staticmethod(fake))


# ── Enumeration ──────────────────────────────────────────────────────────────

def test_every_day_of_the_requested_months_is_enumerated():
    days = _daily_dates((2024, 2024), [2], today=date(2026, 1, 1))
    assert days[0] == date(2024, 2, 1) and days[-1] == date(2024, 2, 29)
    assert len(days) == 29                     # leap year


def test_months_prune_the_enumeration_across_years():
    days = _daily_dates((2020, 2021), [6, 7], today=date(2026, 1, 1))
    assert {(d.year, d.month) for d in days} == {(2020, 6), (2020, 7), (2021, 6), (2021, 7)}
    assert len(days) == 2 * (30 + 31)


def test_enumeration_never_goes_past_yesterday():
    days = _daily_dates((2026, 2026), [11, 12], today=date(2026, 11, 25))
    assert days[-1] == date(2026, 11, 24)
    assert len(days) == 24


def test_without_a_range_the_trailing_ten_days_end_yesterday():
    days = _daily_dates(None, None, today=date(2026, 3, 3))
    assert days[0] == date(2026, 2, 21) and days[-1] == date(2026, 3, 2)
    assert len(days) == 10


# ── The daily fetch ──────────────────────────────────────────────────────────

def test_each_grid_is_stamped_with_its_date_and_oriented_south_up(monkeypatch):
    _serve(monkeypatch)
    ds = CPCBinaryAdapter().fetch_data(_config(init_months=[2]), "precip",
                                       date_range=(2024, 2024))
    assert ds["precip"].dims == ("time", "lat", "lon")
    assert ds.sizes["time"] == 29
    assert ds["time"].values[0] == np.datetime64("2024-02-01", "ns")
    assert ds["time"].values[-1] == np.datetime64("2024-02-29", "ns")
    # row 0 of the file is y0 (the south edge): lat -1 holds r=0, lat 1 holds r=2
    np.testing.assert_array_equal(ds["lat"].values, [-1.0, 0.0, 1.0])
    np.testing.assert_array_equal(ds["lon"].values, [30.0, 31.0, 32.0, 33.0])
    assert float(ds["precip"].sel(time="2024-02-05", lat=1.0, lon=31.0)) == 5 * 100 + 2 * 10 + 1
    assert ds.attrs["missing_dates"] == []


def test_a_day_the_server_lacks_is_skipped_and_listed(monkeypatch):
    _serve(monkeypatch, {"20240203": None})
    ds = CPCBinaryAdapter().fetch_data(_config(init_months=[2]), "precip",
                                       date_range=(2024, 2024))
    assert ds.sizes["time"] == 28
    assert np.datetime64("2024-02-03", "ns") not in ds["time"].values
    assert ds.attrs["missing_dates"] == ["2024-02-03"]


def test_an_all_undef_grid_counts_as_a_missing_day(monkeypatch):
    """ARC2 publishes every date, but marks its missing days as all -999."""
    blank = np.full((NY, NX), UNDEF, dtype=">f4").tobytes()
    _serve(monkeypatch, {"20240210": blank})
    ds = CPCBinaryAdapter().fetch_data(_config(init_months=[2]), "precip",
                                       date_range=(2024, 2024))
    assert ds.attrs["missing_dates"] == ["2024-02-10"]
    assert ds.sizes["time"] == 28


def test_undef_cells_inside_a_real_day_become_nan(monkeypatch):
    field = np.frombuffer(_grid(4), dtype=">f4").copy()
    field[0] = UNDEF
    _serve(monkeypatch, {"20240204": field.astype(">f4").tobytes()})
    ds = CPCBinaryAdapter().fetch_data(_config(init_months=[2]), "precip",
                                       date_range=(2024, 2024))
    day = ds["precip"].sel(time="2024-02-04")
    assert np.isnan(float(day.sel(lat=-1.0, lon=30.0)))
    assert int(np.isnan(day.values).sum()) == 1
    assert "2024-02-04" not in ds.attrs["missing_dates"]


def test_only_the_requested_months_are_downloaded(monkeypatch):
    requested = []
    _serve(monkeypatch, requested=requested)
    CPCBinaryAdapter().fetch_data(_config(init_months=[3]), "precip", date_range=(2023, 2023))
    assert len(requested) == 31
    assert all(stamp.startswith("202303") for stamp in requested)


def test_the_region_is_cropped_per_day(monkeypatch):
    _serve(monkeypatch)
    ds = CPCBinaryAdapter().fetch_data(_config(init_months=[2]), "precip",
                                       date_range=(2024, 2024), region=[-0.5, 0.5, 31.5, 32.5])
    np.testing.assert_array_equal(ds["lon"].values, [32.0])
    assert ds.sizes["lat"] == NY               # the lat crop keeps a 1-degree buffer, as monthly


def test_a_transient_failure_fails_the_pull_by_default(monkeypatch):
    _serve(monkeypatch, {"20240207": TimeoutError("timed out")})
    with pytest.raises(RuntimeError, match="2024-02-07.*timed out"):
        CPCBinaryAdapter().fetch_data(_config(init_months=[2]), "precip",
                                      date_range=(2024, 2024))


def test_allow_partial_lists_a_failed_day_as_missing(monkeypatch):
    _serve(monkeypatch, {"20240207": TimeoutError("timed out"), "20240208": None})
    ds = CPCBinaryAdapter().fetch_data(_config(init_months=[2], _allow_partial=True),
                                       "precip", date_range=(2024, 2024))
    assert ds.attrs["missing_dates"] == ["2024-02-07", "2024-02-08"]
    assert ds.sizes["time"] == 27


def test_a_grid_of_the_wrong_size_is_a_config_error(monkeypatch):
    _serve(monkeypatch, {"20240201": _grid(1, ny=NY + 1)})
    with pytest.raises(RuntimeError, match="n_fields\\*ny\\*nx"):
        CPCBinaryAdapter().fetch_data(_config(init_months=[2]), "precip",
                                      date_range=(2024, 2024))


def test_nothing_published_raises(monkeypatch):
    _serve(monkeypatch, {f"202402{d:02d}": None for d in range(1, 30)})
    with pytest.raises(RuntimeError, match="none of the 29 daily files"):
        CPCBinaryAdapter().fetch_data(_config(init_months=[2]), "precip",
                                      date_range=(2024, 2024))


def test_daily_concurrency_defaults_to_two_and_follows_the_catalog():
    assert cpc_binary._max_workers({}, cpc_binary._DAILY_MAX_WORKERS) == 2
    assert cpc_binary._max_workers({"max_workers": 1}, 2) == 1
    assert cpc_binary._max_workers({"_max_workers": 3}, 2) == 3
    assert cpc_binary._max_workers({}, cpc_binary._MONTHLY_MAX_WORKERS) == 8


# ── The download seam ────────────────────────────────────────────────────────

def test_strict_download_fetches_a_gz_url_once(monkeypatch):
    seen = []
    monkeypatch.setattr(cpc_binary, "_get", lambda u: seen.append(u))
    assert CPCBinaryAdapter._download("https://x.invalid/f.20240101.gz", strict=True) is None
    assert seen == ["https://x.invalid/f.20240101.gz"]


def test_strict_download_falls_back_to_gz_for_a_plain_url(monkeypatch):
    seen = []
    monkeypatch.setattr(cpc_binary, "_get", lambda u: seen.append(u) or (b"x" if u.endswith(".gz") else None))
    assert CPCBinaryAdapter._download("https://x.invalid/f.20240101", strict=True) == b"x"
    assert seen == ["https://x.invalid/f.20240101", "https://x.invalid/f.20240101.gz"]


def _raise_http(code):
    def fake(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, code, "x", {}, None)
    return fake


def test_get_treats_404_as_missing_and_raises_on_5xx(monkeypatch):
    monkeypatch.setattr(cpc_binary.urllib.request, "urlopen", _raise_http(404))
    assert cpc_binary._get("https://x.invalid/a.gz") is None
    monkeypatch.setattr(cpc_binary.urllib.request, "urlopen", _raise_http(503))
    with pytest.raises(urllib.error.HTTPError):
        cpc_binary._get("https://x.invalid/a.gz")


def test_get_gunzips_a_gz_body(monkeypatch):
    import gzip
    import io
    # random values, so the gzipped body is not mistaken for a tiny error page
    payload = np.random.default_rng(0).random(256).astype(">f4").tobytes()

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(cpc_binary.urllib.request, "urlopen",
                        lambda req, timeout=None: _Resp(gzip.compress(payload)))
    assert cpc_binary._get("https://x.invalid/a.gz") == payload


# ── Monthly behaviour is unchanged (obs/cams-opi) ────────────────────────────

def test_monthly_path_still_reads_field_index_and_stamps_months(monkeypatch):
    cfg = dict(catalog.get("obs/cams-opi"))
    cfg["_verbose"] = False
    b = cfg["binary"]
    nx, ny, nf = b["nx"], b["ny"], b["n_fields"]
    calls = []

    def fake(url):                             # monthly calls the one-argument form
        calls.append(url)
        month = int(url[-2:])
        cube = np.zeros((nf, ny, nx), dtype=">f4")
        cube[3] = month                        # field 3 = "comb"
        return cube.tobytes()

    monkeypatch.setattr(CPCBinaryAdapter, "_download", staticmethod(fake))
    ds = CPCBinaryAdapter().fetch_data(cfg, "precip", date_range=(2020, 2020))
    assert len(calls) == 12
    assert ds.sizes["time"] == 12
    assert str(ds["time"].values[0])[:7] == "2020-01"
    assert float(ds["prcp"].isel(time=4).mean()) == 5.0
    assert "missing_dates" not in ds.attrs


# ── Through acmaddl.fetch ────────────────────────────────────────────────────

def test_fetch_of_arc2_daily_keeps_missing_dates_and_georeferencing(monkeypatch):
    """The catalog grid end to end: cell (r, c) of the file is lat -40+0.1r, lon -20+0.1c."""
    cfg = catalog.get("obs/arc2-daily")
    nx, ny = cfg["binary"]["nx"], cfg["binary"]["ny"]
    r, c = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    grid = (r * 1000.0 + c).astype(">f4").tobytes()
    _serve(monkeypatch, {f"202002{d:02d}": grid for d in range(1, 30)} | {"20200214": None})
    ds = acmaddl.fetch("obs/arc2-daily", "precip", hindcast=(2020, 2020), months=[2],
                       region=[-1.0, 1.0, 36.0, 38.0], cache=False, verbose=False, progress=False)
    assert ds["precip"].attrs["units"] == "mm/day"
    assert ds.sizes["time"] == 28
    assert list(ds.attrs["missing_dates"]) == ["2020-02-14"]
    lat, lon = 0.5, 37.3                       # r = 405, c = 573
    assert float(ds["precip"].sel(lat=lat, lon=lon, method="nearest").isel(time=0)) == 405 * 1000 + 573


def test_cache_key_folds_today_for_daily_windows_reaching_the_present(monkeypatch):
    fetch_mod = sys.modules["acmaddl.fetch"]
    seen = []

    def fake_cached(product, variable, config, date_range, region, init_months=None,
                    init_date=None, target_months=None, **kw):
        seen.append(init_date)
        return CPCBinaryAdapter().fetch_data(config, variable, date_range=date_range, region=region)

    monkeypatch.setattr(fetch_mod, "_fetch_raw_cached", fake_cached)
    b = catalog.get("obs/arc2-daily")["binary"]
    full = np.ones((b["ny"], b["nx"]), dtype=">f4").tobytes()
    _serve(monkeypatch, default=lambda day: full)
    monkeypatch.setattr(cpc_binary, "_DEFAULT_DAYS", 2)
    today = datetime.now(timezone.utc).date()
    box = [-1.0, 1.0, 36.0, 38.0]
    kw = dict(region=box, verbose=False, progress=False)
    acmaddl.fetch("obs/arc2-daily", "precip", **kw)                                   # trailing
    if today.day > 1:
        acmaddl.fetch("obs/arc2-daily", "precip", hindcast=(today.year, today.year),
                      months=[today.month], **kw)
    acmaddl.fetch("obs/arc2-daily", "precip", hindcast=(2020, 2020), months=[3], **kw)  # historical
    expected = [today.isoformat()] + ([today.isoformat()] if today.day > 1 else []) + [None]
    assert seen == expected
