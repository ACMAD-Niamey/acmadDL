"""ECCC MSC Datamart adapter (acmadDL #31, work item 2).

ECCC posts CanSIPS-IC4 on its Datamart on the last day of the month before the
start, eight days before the NMME delivery to IRI/CCSR. One GRIB2 per
variable x start x lead, all 40 members inside. These tests pin the file
naming, the hindcast/forecast routing with the 2021-01..2024-06 gap, the lead
averaging, the partial-fetch contract and the catalog route. No network: the
download and the GRIB decode are stubbed.
"""
import re
import urllib.error
import warnings

import numpy as np
import pytest
import xarray as xr

from acmaddl.adapters import eccc_datamart as mod
from acmaddl.adapters.eccc_datamart import ECCCDatamartAdapter, _file_url, _stream_for

_CFG = {
    "adapter": "eccc_datamart",
    "source_url": "https://dd.example/today/model_cansips/100km",
    "split_streams": True,
    "append_streams": True,
    "forecast_from": "2024-07",
    "variables": {"temp": {"native_name": "avg_2t", "path_name": "AirTemp_AGL-2m",
                           "units": "K", "target_units": "C"}},
    "grid": {"lat_res": 1.0, "lon_res": 1.0, "forecast_members": 40, "hindcast_members": 40,
             "hindcast_range": [1990, 2020], "forecast_range": [2024, None]},
    "_verbose": False,
    "_progress": False,
}

_NAME = re.compile(r"(?P<ym>\d{6})_MSC_CanSIPS(?:-Hindcast)?_.*_P(?P<lead>\d{2})M\.grib2$")


def _field(value, members=3):
    """A decoded Datamart field: (M, Y, X) on half-degree centres, 0..360 longitude."""
    y = np.array([-1.5, -0.5, 0.5, 1.5])
    x = np.array([0.5, 1.5, 358.5, 359.5])
    data = np.full((members, y.size, x.size), float(value), dtype="float32")
    return xr.DataArray(data, dims=("M", "Y", "X"),
                        coords={"M": np.arange(1, members + 1), "Y": y, "X": x})


def _stub(monkeypatch, missing=(), members_for=None):
    """Stub the download and the GRIB decode. Each decoded field is filled with
    its lead index, so the lead average is checkable; ``missing`` names
    substrings whose files answer 404; ``members_for(stream)`` varies M."""
    calls = []

    def fake_download(url, dest, *a, **k):
        calls.append(url)
        if any(m in url for m in missing):
            raise urllib.error.HTTPError(url, 404, "not found", {}, None)
        open(dest, "wb").close()
        return dest

    def fake_open(path, native):
        m = _NAME.search(path)
        members = 3 if members_for is None else members_for("Hindcast" in path)
        return _field(int(m.group("lead")), members)

    monkeypatch.setattr(mod, "_download", fake_download)
    monkeypatch.setattr(mod, "_open_grib", fake_open)
    return calls


# ---- naming and routing ----------------------------------------------------------

def test_file_names_match_the_datamart_layout():
    base = "https://dd.weather.gc.ca/today/model_cansips/100km"
    assert _file_url(base, "forecast", 2026, 12, "AirTemp_AGL-2m", 0) == (
        f"{base}/forecast/2026/12/202612_MSC_CanSIPS_AirTemp_AGL-2m_LatLon1.0_P00M.grib2")
    assert _file_url(base, "hindcast", 1990, 1, "PrecipRate_Sfc", 11) == (
        f"{base}/hindcast/1990/01/199001_MSC_CanSIPS-Hindcast_PrecipRate_Sfc_LatLon1.0_P11M.grib2")


def test_stream_routing_honours_the_gap_and_forecast_from():
    assert _stream_for(_CFG, 1990, 1) == "hindcast"
    assert _stream_for(_CFG, 2020, 12) == "hindcast"
    assert _stream_for(_CFG, 2021, 1) is None
    assert _stream_for(_CFG, 2023, 12) is None
    assert _stream_for(_CFG, 2024, 6) is None      # previous system, 20 members
    assert _stream_for(_CFG, 2024, 7) == "forecast"
    assert _stream_for(_CFG, 2026, 12) == "forecast"
    # without forecast_from the forecast_range governs by whole year
    cfg = dict(_CFG); cfg.pop("forecast_from")
    assert _stream_for(cfg, 2024, 1) == "forecast"
    assert _stream_for(cfg, 2022, 1) is None


# ---- fetch_data ----------------------------------------------------------------------

def test_target_leads_are_averaged_into_nmme_shaped_output(monkeypatch):
    calls = _stub(monkeypatch)
    cfg = dict(_CFG, init_months=[12], target_lead_months=[1, 2, 3])
    out = ECCCDatamartAdapter().fetch_data(cfg, "temp", date_range=(2026, 2026), region=None)
    assert [u.rsplit("_", 1)[1] for u in sorted(calls)] == ["P00M.grib2", "P01M.grib2", "P02M.grib2"]
    assert all("/forecast/2026/12/202612_MSC_CanSIPS_AirTemp_AGL-2m_" in u for u in calls)
    assert out["avg_2t"].dims == ("S", "M", "Y", "X")
    assert out["S"].values[0] == np.datetime64("2026-12-01")
    np.testing.assert_allclose(out["avg_2t"].values, 1.0)      # mean of leads 0, 1, 2
    np.testing.assert_allclose(out["X"].values, [-1.5, -0.5, 0.5, 1.5])   # wrapped, sorted


def test_without_a_target_all_twelve_leads_stay_on_L(monkeypatch):
    calls = _stub(monkeypatch)
    cfg = dict(_CFG, init_months=[1])
    out = ECCCDatamartAdapter().fetch_data(cfg, "temp", date_range=(1990, 1990), region=None)
    assert len(calls) == 12 and all("/hindcast/1990/01/" in u for u in calls)
    assert out["avg_2t"].dims == ("S", "M", "L", "Y", "X")
    np.testing.assert_array_equal(out["L"].values, np.arange(12))
    np.testing.assert_allclose(out["avg_2t"].isel(L=5).values, 5.0)


def test_region_crop_uses_the_wrapped_longitude(monkeypatch):
    _stub(monkeypatch)
    cfg = dict(_CFG, init_months=[12], target_lead_months=[1])
    out = ECCCDatamartAdapter().fetch_data(cfg, "temp", date_range=(2026, 2026),
                                           region=[-1, 1, -1, 1])
    np.testing.assert_allclose(out["Y"].values, [-0.5, 0.5])
    np.testing.assert_allclose(out["X"].values, [-0.5, 0.5])


def test_a_start_in_the_gap_raises_and_names_the_iri_route(monkeypatch):
    _stub(monkeypatch)
    cfg = dict(_CFG, init_months=[12], target_lead_months=[1])
    with pytest.raises(FileNotFoundError, match=r'2021-12.*source="iri"'):
        ECCCDatamartAdapter().fetch_data(cfg, "temp", date_range=(2019, 2026), region=None)


def test_allow_partial_skips_the_gap_and_stitches_both_trees(monkeypatch):
    calls = _stub(monkeypatch)
    cfg = dict(_CFG, init_months=[12], target_lead_months=[1], _allow_partial=True)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = ECCCDatamartAdapter().fetch_data(cfg, "temp", date_range=(2019, 2026), region=None)
    assert any("2021-12" in str(x.message) for x in w)
    years = out["S"].dt.year.values.tolist()
    assert years == [2019, 2020, 2024, 2025, 2026]
    assert any("/hindcast/2020/12/" in u for u in calls) and any("/forecast/2026/12/" in u for u in calls)
    assert "missing_starts" not in out.attrs      # a gap is not a failed download


def test_a_missing_file_drops_the_start_only_with_allow_partial(monkeypatch):
    _stub(monkeypatch, missing=("202512",))
    cfg = dict(_CFG, init_months=[12], target_lead_months=[1])
    with pytest.raises(FileNotFoundError, match="HTTP 404"):
        ECCCDatamartAdapter().fetch_data(cfg, "temp", date_range=(2024, 2026), region=None)
    cfg["_allow_partial"] = True
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        out = ECCCDatamartAdapter().fetch_data(cfg, "temp", date_range=(2024, 2026), region=None)
    assert out["S"].dt.year.values.tolist() == [2024, 2026]
    assert out.attrs["missing_starts"] == "2025-12"


def test_member_count_change_across_starts_is_an_error(monkeypatch):
    _stub(monkeypatch, members_for=lambda hindcast: 3 if hindcast else 2)
    cfg = dict(_CFG, init_months=[12], target_lead_months=[1], _allow_partial=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="member count"):
            ECCCDatamartAdapter().fetch_data(cfg, "temp", date_range=(2020, 2024), region=None)


def test_date_range_is_required():
    with pytest.raises(ValueError, match="init= or hindcast="):
        ECCCDatamartAdapter().fetch_data(dict(_CFG), "temp", date_range=None, region=None)


# ---- health and catalog ---------------------------------------------------------

def test_health_check_requires_path_name():
    ok = ECCCDatamartAdapter().health_check(_CFG)
    assert ok["healthy"] and ok["kind"] == "config"
    bad = dict(_CFG, variables={"temp": {"native_name": "avg_2t", "units": "K", "target_units": "C"}})
    res = ECCCDatamartAdapter().health_check(bad)
    assert not res["healthy"] and "path_name" in res["message"]


def test_catalog_declares_the_eccc_route_but_keeps_iri_default():
    from acmaddl import catalog
    assert catalog.sources("nmme/cansipsic4")["eccc"] == "eccc_datamart"
    assert catalog.default_source("nmme/cansipsic4") == "iri"
    cfg = catalog.get("nmme/cansipsic4", "eccc")
    assert cfg["adapter"] == "eccc_datamart" and cfg["forecast_from"] == "2024-07"
    assert cfg["grid"]["hindcast_range"] == [1990, 2020]
    assert cfg["variables"]["precip"]["path_name"] == "PrecipRate_Sfc"
    assert cfg["variables"]["precip"]["units"] == "kg m-2 s-1"
    assert cfg["source_url"].startswith("https://dd.weather.gc.ca/")
    for v in ("precip", "temp", "sst"):
        assert cfg["variables"][v]["target_units"] == catalog.get("nmme/cansipsic4")["variables"][v]["target_units"]


def test_fetch_source_eccc_keys_the_cache_by_route(monkeypatch):
    import sys
    import acmaddl
    import acmaddl.fetch as _  # noqa: F401
    fetchmod = sys.modules["acmaddl.fetch"]
    seen = []

    def fake_cached(product, variable, config, date_range, region, **kw):
        seen.append((product, config["adapter"], config.get("source_name")))
        return xr.Dataset({"temp": (("init_time", "member", "lat", "lon"), np.ones((1, 2, 2, 2)))},
                          coords={"init_time": [np.datetime64("2026-12-01")], "member": [1, 2],
                                  "lat": [0.5, 1.5], "lon": [40.5, 41.5]})

    monkeypatch.setattr(fetchmod, "_fetch_raw_cached", fake_cached)
    monkeypatch.setattr(fetchmod, "normalize", lambda ds, *a, **k: ds)
    acmaddl.fetch("nmme/cansipsic4", "temp", init="2026-12", target="DJF",
                  region=[0, 2, 40, 42], verbose=False, source="eccc")
    assert seen[-1] == ("nmme/cansipsic4@eccc", "eccc_datamart", "eccc")
