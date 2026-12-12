"""cpc_nmme: every season and IC month (acmadDL #31, work item 3).

CPC names its CPT files by the target's calendar months and years; these tests
pin that rule against names read off the FTP listing on 2026-12-12, and the
netCDF ensemble-mean reader against a synthetic file. No network.
"""
import numpy as np
import pytest
import xarray as xr

import acmaddl.cpc_nmme as m


def test_season_spec_reproduces_the_legacy_table():
    for target, (ic, lead) in m._SEASON.items():
        assert m.season_spec(target)[:2] == (ic, lead)


def test_season_spec_any_ic_month():
    assert m.season_spec("DJF", ic="Jul")[:2] == ("Jul", "12-2")
    assert m.season_spec("NDJ", ic=7)[:2] == ("Jul", "11-1")
    assert m.season_spec("JFM", ic="december")[:2] == ("Dec", "1-3")
    assert m.season_spec("JJAS", ic="May")[:2] == ("May", "6-9")
    assert m.season_spec("JFM")[:2] == ("Dec", "1-3")       # default: the month before


def test_season_spec_rejects_leads_cpc_does_not_serve():
    with pytest.raises(ValueError, match="one to six months"):
        m.season_spec("JFM", ic="Jan")          # lead 0
    with pytest.raises(ValueError, match="one to six months"):
        m.season_spec("ASO", ic="Jan")          # lead 7
    with pytest.raises(ValueError):
        m.season_spec("XYZ")


def test_file_years_follow_cpc_target_year_labels():
    # names seen on the FTP: Julic_8-10_1991-2020, Julic_11-1_1991-2021,
    # Julic_1-3_1992-2021, Decic_1-3_1992-2021, Decic_1-3_2027-2027, Julic_11-1_2026-2027
    assert m._file_years(7, 8, 10, 1991, 2020) == (1991, 2020)
    assert m._file_years(7, 11, 1, 1991, 2020) == (1991, 2021)
    assert m._file_years(7, 1, 3, 1991, 2020) == (1992, 2021)
    assert m._file_years(12, 1, 3, 1991, 2020) == (1992, 2021)
    assert m._file_years(12, 1, 3, 2026, 2026) == (2027, 2027)
    assert m._file_years(7, 11, 1, 2026, 2026) == (2026, 2027)


def test_cpt_urls():
    hc, fc, ic, lead = m._cpt_urls("cmc1", "sst", "NDJ", (1991, 2020), 2026, ic="Jul")
    assert hc.endswith("/seasonal_nmme_hindcast_in_cpt_format/cmc1_sst_hcst_Julic_11-1_1991-2021.txt")
    assert fc.endswith("/seasonal_nmme_forecast_in_cpt_format/cmc1_sst_fcst_Julic_11-1_2026-2027.txt")
    hc, fc, *_ = m._cpt_urls("ncar_cesm1", "temp", "JFM", (1991, 2020), 2026)
    assert hc.endswith("ncar_cesm1_tmp2m_hcst_Decic_1-3_1992-2021.txt")
    assert fc.endswith("ncar_cesm1_tmp2m_fcst_Decic_1-3_2027-2027.txt")
    # the legacy default call is unchanged
    hc, fc, *_ = m._cpt_urls("cfsv2", "sst", "ASO", (1991, 2020), 2026)
    assert hc.endswith("cfsv2_sst_hcst_Julic_8-10_1991-2020.txt")
    assert fc.endswith("cfsv2_sst_fcst_Julic_8-10_2026-2026.txt")
    with pytest.raises(ValueError, match="model"):
        m._cpt_urls("spear", "sst", "ASO", (1991, 2020), 2026)


def test_fetch_global_cache_key_is_unchanged_for_legacy_calls(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    da = xr.DataArray(np.zeros((1, 2, 2)), dims=("time", "lat", "lon"),
                      coords={"time": ["t0"], "lat": [-1.0, 1.0], "lon": [10.0, 11.0]})
    monkeypatch.setattr(m, "_download", lambda url: "unused")
    monkeypatch.setattr(m, "_parse_cpt", lambda text: da)
    m._fetch_global("cfsv2", "sst", "ASO", (1991, 1991), 2026)
    names = [p.name for p in (tmp_path / ".nuthatch" / "acmaddl" / "cpc_nmme").glob("*.pkl")]
    assert names == ["cfsv2_sst_Jul_8-10_1991-1991_2026.pkl"]


# ---- netCDF ensemble means -------------------------------------------------------

def _nc(start_year, ic_month=12, units="months since 1960-01-02 21:00:00"):
    """A CPC ENSMEAN file: fcst(target, lat, lon), target in months since 1960."""
    base = (start_year - 1960) * 12 + ic_month - 1
    target = np.arange(base, base + 12, dtype="float32")
    lat = np.array([90.0, 89.0, 88.0], dtype="float32")   # descending, as CPC writes it
    lon = np.array([0.0, 1.0, 359.0], dtype="float32")
    # value = target month number, so a season mean is checkable
    months = (target.astype("int64") % 12) + 1
    data = np.broadcast_to(months[:, None, None], (12, 3, 3)).astype("float32") + 273.15
    ds = xr.Dataset({"fcst": (("target", "lat", "lon"), data)},
                    coords={"target": target, "lat": lat, "lon": lon,
                            "initial_time": ("initial_time", np.array([base], dtype="float32"))})
    ds["target"].attrs["units"] = units
    ds["fcst"] = ds["fcst"].expand_dims(initial_time=1).transpose("target", "lat", "lon", "initial_time")
    return ds


def test_decode_target_months_handles_both_cpc_reference_times():
    assert m._decode_target_months("months since 1960-01-02 21:00:00", [803, 804, 805]).tolist() == [12, 1, 2]
    assert m._decode_target_months("months since 1960-01-01 00:00:00", [383.0]).tolist() == [12]


def test_nc_url_layout():
    assert m._nc_url("NCAR_CCSM4", "tmp2m", 12, 2026, 1991).endswith(
        "/netcdf/dec2026ic/NCAR_CCSM4/NCAR_CCSM4.tmp2m.199112.ENSMEAN.fcst.nc")


def test_cpc_nmme_ensmean_builds_the_season_pair(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    opened = []

    def fake_open(url):
        opened.append(url)
        year = int(url.rsplit(".", 4)[-4][:4])
        return _nc(year)

    monkeypatch.setattr(m, "_open_nc", fake_open)
    hc, fc = m.cpc_nmme_ensmean("ccsm4", "temp", [88, 90, -1, 1], init="2026-12",
                                target="DJF", hindcast=(1991, 1993))
    assert len(opened) == 4 and opened[0].endswith("NCAR_CCSM4.tmp2m.199112.ENSMEAN.fcst.nc")
    assert opened[-1].endswith("/dec2026ic/NCAR_CCSM4/NCAR_CCSM4.tmp2m.202612.ENSMEAN.fcst.nc")
    assert hc.dims == ("member", "year", "lat", "lon") and hc["year"].values.tolist() == [1991, 1992, 1993]
    assert fc["year"].values.tolist() == [2026]
    # DJF mean of the month numbers 12, 1, 2 is 5, converted K -> C
    np.testing.assert_allclose(hc.values, 5.0, atol=1e-4)
    assert hc.attrs["units"] == "C"
    assert hc["lat"].values.tolist() == [88.0, 89.0, 90.0]           # sorted ascending
    assert hc["lon"].values.tolist() == [-1.0, 0.0, 1.0]            # wrapped for a -180..180 box
    # second call is served from the pickle cache
    hc2, _ = m.cpc_nmme_ensmean("ccsm4", "temp", [88, 90, -1, 1], init="2026-12",
                                target="DJF", hindcast=(1991, 1993))
    assert len(opened) == 4
    np.testing.assert_allclose(hc2.values, hc.values)


def test_cpc_nmme_ensmean_rejects_unknown_variable():
    with pytest.raises(ValueError, match="variable"):
        m.cpc_nmme_ensmean("ccsm4", "wind", [0, 1, 0, 1], init="2026-12", target="DJF")
