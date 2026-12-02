"""Pentad/dekad and daily entries added for 5- and 10-day rainfall (offline).

TAMSAT v3.1 pentad/dekad totals and anomalies, CHIRPS v3 pentad GeoTIFFs
(final + prelim), NOAA CPC ARC2/RFE2 daily, and ERA5-Land daily statistics:
each entry resolves, carries the fields its adapter needs, and enumerates the
filenames its source actually uses. Live fetches are recorded in the PR, not
here (no network in this suite).
"""
import shutil
from datetime import date

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import acmaddl
from acmaddl import catalog
from acmaddl.adapters import get_adapter
from acmaddl.adapters.cds import DAILY_STATISTICS, CDSAdapter
from acmaddl.adapters.http import _enumerate_timeseries

TAMSAT = ["obs/tamsat-pentad", "obs/tamsat-dekad",
          "obs/tamsat-pentad-anomaly", "obs/tamsat-dekad-anomaly"]
CHIRPS_PENTAD = ["obs/chirps-v3-pentad-tif", "obs/chirps-v3-pentad-prelim"]
CPC_DAILY = ["obs/arc2-daily", "obs/rfe2-daily"]
NEW = TAMSAT + CHIRPS_PENTAD + CPC_DAILY + ["obs/era5-land-daily"]


@pytest.mark.parametrize("product", NEW)
def test_new_entries_resolve_and_pass_the_config_health_check(product):
    assert product in catalog.list_products()
    cfg = catalog.get(product)
    assert cfg["adapter"] in ("http", "cpc_binary", "cds")
    get_adapter(cfg["adapter"])                       # the adapter is registered
    assert acmaddl.check_product(product)["healthy"]
    var = "temp" if product == "obs/era5-land-daily" else "precip"
    catalog.require_variable(product, var, config=cfg)


def _names(product, months, years=(2026, 2026)):
    cfg = dict(catalog.get(product), init_months=months)
    return _enumerate_timeseries(cfg["file_pattern"], years, cfg)


# ── TAMSAT v3.1 ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("product", TAMSAT)
def test_tamsat_entries_restamp_to_period_start_in_mm(product):
    cfg = catalog.get(product)
    assert cfg["format"] == "netcdf"
    assert cfg["time_from_pattern"] is True
    assert cfg["source_url"].startswith("https://gws-access.jasmin.ac.uk/public/tamsat/rfe/data/v3.1/")
    v = cfg["variables"]["precip"]
    assert v["native_name"] == "rfe"
    assert v["units"] == v["target_units"] == "mm"
    assert v["fill_value"] == -9999
    assert cfg["grid"]["hindcast_range"][0] == 1983


def test_tamsat_dekad_filenames_and_start_stamps():
    names = _names("obs/tamsat-dekad", [10])
    assert [n for n, _ in names] == [f"2026/10/rfe2026_10-dk{d}.v3.1.nc" for d in (1, 2, 3)]
    assert [t for _, t in names] == [pd.Timestamp(2026, 10, d) for d in (1, 11, 21)]


def test_tamsat_pentad_filenames_and_start_stamps():
    names = _names("obs/tamsat-pentad", [10])
    assert [n for n, _ in names] == [f"2026/10/rfe2026_10-pt{p}.v3.1.nc" for p in range(1, 7)]
    assert [t.day for _, t in names] == [1, 6, 11, 16, 21, 26]


def test_tamsat_anomaly_filenames():
    assert _names("obs/tamsat-dekad-anomaly", [11])[0][0] == "2026/11/rfe2026_11-dk1_anom.v3.1.nc"
    assert _names("obs/tamsat-pentad-anomaly", [11])[-1][0] == "2026/11/rfe2026_11-pt6_anom.v3.1.nc"
    assert catalog.get("obs/tamsat-dekad-anomaly")["source_url"].endswith("/dekadal-anomalies")
    assert catalog.get("obs/tamsat-pentad-anomaly")["source_url"].endswith("/pentadal-anomalies")


def _tamsat_file(path, start, end_offset, value):
    """A TAMSAT-shaped period file: one step at the period END (`days since
    <start>` = end_offset), `rfe` with _FillValue -9999, lat stored N->S."""
    lat = np.array([1.0, 0.0, -1.0])
    lon = np.array([36.0, 37.0])
    data = np.full((1, 3, 2), value, dtype="float32")
    data[0, 0, 0] = -9999.0
    ds = xr.Dataset({"rfe": (("time", "lat", "lon"), data, {"units": "mm"}),
                     "rfe_filled": (("time", "lat", "lon"), data, {"units": "mm"})},
                    coords={"time": ("time", np.array([end_offset], "int32"),
                                     {"units": f"days since {start} 0:0:0"}),
                            "lat": lat, "lon": lon})
    ds.to_netcdf(path, encoding={"rfe": {"_FillValue": -9999.0},
                                 "rfe_filled": {"_FillValue": -9999.0}})
    return path


def test_tamsat_dekad_fetch_is_stamped_at_dekad_start_with_fill_masked(tmp_path, monkeypatch):
    """The files say 2026-10-10/20/31; the product says 2026-10-01/11/21."""
    files = {f"dk{d}": _tamsat_file(tmp_path / f"dk{d}.nc", f"2026-10-{s:02d}", off, 10.0 * d)
             for d, s, off in ((1, 1, 9), (2, 11, 9), (3, 21, 10))}

    def fake(url, filename):
        key = url.rsplit("-", 1)[1].split(".")[0]          # ...rfe2026_10-dk2.v3.1.nc
        shutil.copyfile(files[key], filename)
        return filename, None

    monkeypatch.setattr("acmaddl.adapters.http.urllib.request.urlretrieve", fake)
    monkeypatch.setitem(catalog.get("obs/tamsat-dekad"), "request_interval", 0.0)
    ds = acmaddl.fetch("obs/tamsat-dekad", "precip", hindcast=(2026, 2026), months=[10],
                       cache=False, verbose=False, progress=False)
    p = ds["precip"]
    assert p.dims == ("time", "lat", "lon")
    assert list(p["time"].values) == [np.datetime64(f"2026-10-{d:02d}", "ns") for d in (1, 11, 21)]
    assert p.attrs["units"] == "mm"
    assert np.isnan(float(p.isel(time=0).sel(lat=1.0, lon=36.0)))     # -9999 -> NaN
    np.testing.assert_allclose([float(p.isel(time=i).sel(lat=0.0, lon=37.0)) for i in range(3)],
                               [10.0, 20.0, 30.0])
    assert bool((np.diff(p["lat"].values) > 0).all())


# ── CHIRPS v3 pentad GeoTIFFs ────────────────────────────────────────────────

@pytest.mark.parametrize("product", CHIRPS_PENTAD)
def test_chirps_pentad_pair_mirrors_the_dekad_pair(product):
    cfg = catalog.get(product)
    dekad = catalog.get(product.replace("pentad", "dekad"))
    assert cfg["format"] == dekad["format"] == "tif"
    assert cfg["request_interval"] == dekad["request_interval"] == 3.0
    assert cfg["source_url"] == dekad["source_url"].replace("/dekads/", "/pentads/")
    assert cfg["file_pattern"] == "chirps-v3.0.{year}.{month:02d}.{pentad}.tif"
    v = cfg["variables"]["precip"]
    assert v["units"] == v["target_units"] == "mm"
    assert v["fill_value"] == -9999
    assert cfg["notes"]


def test_chirps_pentad_filenames_and_start_stamps():
    names = _names("obs/chirps-v3-pentad-tif", [10])
    assert names[-1] == ("chirps-v3.0.2026.10.6.tif", pd.Timestamp(2026, 10, 26))
    assert names[0] == ("chirps-v3.0.2026.10.1.tif", pd.Timestamp(2026, 10, 1))


def test_chirps_pentad_prelim_is_a_rolling_feed():
    grid = catalog.get("obs/chirps-v3-pentad-prelim")["grid"]
    assert grid["forecast_range"] == [2024, None]
    assert "/prelim/pentads/" in catalog.get("obs/chirps-v3-pentad-prelim")["source_url"]


# ── NOAA CPC ARC2 / RFE2 daily ───────────────────────────────────────────────

@pytest.mark.parametrize("product,first_year,prefix", [
    ("obs/arc2-daily", 1983, "daily_clim.bin."),
    ("obs/rfe2-daily", 2001, "all_products.bin."),
])
def test_cpc_daily_entries_declare_the_africa_grid(product, first_year, prefix):
    cfg = catalog.get(product)
    assert cfg["source_url"].startswith("https://ftp.cpc.ncep.noaa.gov/fews/fewsdata/africa/")
    assert cfg["file_pattern"] == prefix + "{year}{month:02d}{day:02d}.gz"
    b = cfg["binary"]
    assert (b["nx"], b["ny"], b["n_fields"]) == (751, 801, 1)
    assert (b["x0"], b["dx"], b["y0"], b["dy"]) == (-20.0, 0.1, -40.0, 0.1)
    assert b["dtype"] == ">f4" and b["undef"] == -999.0
    assert cfg["max_workers"] == 2
    v = cfg["variables"]["precip"]
    assert v["field_index"] == 0
    assert v["units"] == v["target_units"] == "mm/day"
    assert cfg["grid"]["hindcast_range"][0] == first_year


# ── ERA5-Land daily statistics ───────────────────────────────────────────────

def test_era5_land_daily_entry_targets_the_daily_statistics_collection():
    cfg = catalog.get("obs/era5-land-daily")
    assert cfg["cds_dataset"] in DAILY_STATISTICS
    assert cfg["cds_request"] == {"daily_statistic": "daily_mean",
                                  "time_zone": "utc+00:00", "frequency": "1_hourly"}
    t = cfg["variables"]["temp"]
    assert (t["native_name"], t["units"], t["target_units"]) == ("2m_temperature", "K", "C")


class _FakeCDS:
    """Records each request and writes a small CDS-shaped NetCDF for it."""

    def __init__(self):
        self.requests = []

    def retrieve(self, dataset, request, target):
        self.requests.append((dataset, dict(request)))
        days = pd.to_datetime([f"{request['year']}-{request['month']}-{d}" for d in request["day"]])
        ds = xr.Dataset(
            {"t2m": (("valid_time", "latitude", "longitude"),
                     np.full((len(days), 2, 2), 300.0, "float32"), {"units": "K"})},
            coords={"valid_time": days.values, "latitude": [1.0, 0.0], "longitude": [36.0, 37.0],
                    "number": 0})
        ds.to_netcdf(target)


def test_daily_statistics_send_one_request_per_month_clipped_to_latency():
    client = _FakeCDS()
    cfg = dict(catalog.get("obs/era5-land-daily"), init_months=[9, 10, 11])
    ds = CDSAdapter()._fetch_daily_statistics(
        client, cfg, cfg["variables"]["temp"], cfg["cds_dataset"], (2025, 2025),
        [-1.0, 1.0, 36.0, 37.0], verbose=False, today=date(2025, 11, 4))
    # 2025-11-04 minus the 6-day latency -> newest day 2025-10-29; November has none.
    assert [(r["year"], r["month"], len(r["day"])) for _, r in client.requests] == [
        ("2025", "09", 30), ("2025", "10", 29)]
    dataset, req = client.requests[0]
    assert dataset == "derived-era5-land-daily-statistics"
    assert req["variable"] == ["2m_temperature"]
    assert req["day"][0] == "01" and req["day"][-1] == "30"
    assert req["daily_statistic"] == "daily_mean"
    assert req["time_zone"] == "utc+00:00" and req["frequency"] == "1_hourly"
    assert req["area"] == [1.0, 36.0, -1.0, 37.0]
    assert "data_format" not in req and "download_format" not in req
    assert ds.sizes["valid_time"] == 59


def test_fetch_routes_the_daily_statistics_collection_and_converts_to_celsius(monkeypatch):
    import cdsapi
    client = _FakeCDS()
    monkeypatch.setattr(cdsapi, "Client", lambda **kw: client)
    ds = acmaddl.fetch("obs/era5-land-daily", "temp", hindcast=(2020, 2020), months=[2],
                       region=[-1.0, 1.0, 36.0, 37.0], cache=False, verbose=False, progress=False)
    assert len(client.requests) == 1
    assert client.requests[0][1]["day"][-1] == "29"
    assert ds["temp"].dims == ("time", "lat", "lon")
    assert ds["temp"].attrs["units"] == "C"
    np.testing.assert_allclose(float(ds["temp"].mean()), 300.0 - 273.15, rtol=1e-6)
