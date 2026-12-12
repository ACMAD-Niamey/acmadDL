"""Per-product routes (`sources:` overlays) and the `source=` parameter.

An NMME product is served by two hosts, the IRI Data Library and Columbia's CCSR
mirror. The catalog entry's top-level keys describe one route (`source_name`),
`sources:` holds the others as overlays, and `default_source` names the route
`fetch(source="auto")` takes. These tests cover the resolver, the overlay
semantics, the integrity of every declared route, and the plumbing through
fetch()/assemble() (no network: the raw fetch is stubbed).
"""
import warnings

import numpy as np
import pytest
import xarray as xr

from acmaddl import catalog
from acmaddl.adapters import _ADAPTERS
from acmaddl.catalog import _catalog

MULTI = sorted(k for k, v in _catalog.items()
               if isinstance(v, dict) and "alias_of" not in v and v.get("sources"))


def test_the_nmme_set_declares_an_iri_route_with_iri_as_default():
    for p in ("nmme/ccsm4", "nmme/cesm1", "nmme/geoss2s", "nmme/spear", "nmme/cansipsic4"):
        routes = catalog.sources(p)
        assert routes["ccsr"] == "ccsr" and routes["iri"] == "opendap", p
        # CanSIPS-IC4 alone has a provider outlet (ECCC's Datamart, see #31)
        extra = {"eccc"} if p == "nmme/cansipsic4" else set()
        assert set(routes) == {"ccsr", "iri"} | extra, p
        assert catalog.default_source(p) == "iri", p
    assert catalog.sources("nmme/cfsv2") == {"iri": "opendap"}
    assert catalog.default_source("nmme/cfsv2") == "iri"


def test_auto_resolves_to_default_source_and_overlay_applies():
    cfg = catalog.get("nmme/ccsm4")                   # source="auto"
    assert cfg["source_name"] == "iri" and cfg["adapter"] == "opendap"
    assert cfg["source_url"].startswith("https://iridl.ldeo.columbia.edu/")
    assert "single_year_fetch" not in cfg             # `null` in the overlay removes the key
    assert cfg["variables"]["temp"]["native_name"] == "tref"
    assert cfg["sources"] == ["ccsr", "iri"] and cfg["default_source"] == "iri"
    own = catalog.get("nmme/ccsm4", "ccsr")
    assert own["source_name"] == "ccsr" and own["adapter"] == "ccsr"
    assert own["source_url"].startswith("https://forecast.ccsr.columbia.edu/")
    assert own["single_year_fetch"] is True
    assert own["variables"]["temp"]["native_name"] == "tas"
    assert catalog.get("nmme/ccsm4", None)["source_name"] == "iri"


def test_split_stream_overlays_stitch_only_equal_member_streams():
    # CanSIPS-IC4: HINDCAST and FORECAST both M=40, split mid-2024 -> the ranges
    # overlap at 2024 and the two streams are stitched (append_streams), as cfsv2.
    cfg = catalog.get("nmme/cansipsic4", "iri")
    assert cfg["split_streams"] and cfg["append_streams"] and "{stream}" in cfg["source_url"]
    hr, fr = cfg["grid"]["hindcast_range"], cfg["grid"]["forecast_range"]
    assert fr[0] == hr[1] == 2024
    # GEOSS2S (M 4/10) and SPEAR (M 15/30): streams differ in M, so they must never
    # be concatenated -> split, no append, disjoint ranges.
    for p in ("nmme/geoss2s", "nmme/spear"):
        cfg = catalog.get(p, "iri")
        assert cfg["split_streams"] and not cfg.get("append_streams"), p
        assert "{stream}" in cfg["source_url"], p
        hr, fr = cfg["grid"]["hindcast_range"], cfg["grid"]["forecast_range"]
        assert fr[0] == hr[1] + 1, (p, hr, fr)
        assert cfg["grid"]["forecast_members"] != cfg["grid"]["hindcast_members"], p
    for p in ("nmme/ccsm4", "nmme/cesm1"):
        cfg = catalog.get(p, "iri")
        assert not cfg.get("split_streams"), p    # one combined series on IRI


def test_unknown_or_unavailable_source_is_a_valueerror():
    with pytest.raises(ValueError, match="no source 'nomads'"):
        catalog.get("nmme/ccsm4", "nomads")
    with pytest.raises(ValueError, match="no source 'ccsr'"):
        catalog.get("nmme/cfsv2", "ccsr")         # single-route product
    with pytest.raises(ValueError):
        catalog.get("obs/chirps-v2-monthly", "iri")


def test_single_route_products_are_unchanged_by_source():
    cfg = catalog.get("obs/chirps-v2-monthly")
    assert cfg["source_name"] == cfg["adapter"]   # unnamed route defaults to the adapter name
    assert cfg["sources"] == [cfg["adapter"]]
    assert catalog.get("obs/chirps-v2-monthly", cfg["adapter"]) == cfg


def test_aliases_resolve_through_the_same_routes():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        assert catalog.get("nmme/ccsm4-iri")["source_name"] == "iri"
        assert catalog.get("nmme/spear-hindcast", "ccsr")["adapter"] == "ccsr"
    assert catalog.sources("nmme/ccsm4-iri") == catalog.sources("nmme/ccsm4")


@pytest.mark.parametrize("product", MULTI)
def test_every_declared_route_is_a_complete_config(product):
    """Each route resolves to a config its adapter can run: registered adapter,
    a source_url, the same canonical variables as the entry's own route, and a
    grid block with the coverage fields."""
    own = catalog.get(product, next(iter(catalog.sources(product))))
    for name in catalog.sources(product):
        cfg = catalog.get(product, name)
        assert cfg["adapter"] in _ADAPTERS, (product, name)
        assert cfg.get("source_url"), (product, name)
        assert set(cfg["variables"]) == set(own["variables"]), (product, name)
        for v, vc in cfg["variables"].items():
            assert vc.get("native_name") and vc.get("units") and vc.get("target_units"), (product, name, v)
            assert vc["target_units"] == own["variables"][v]["target_units"], (product, name, v)
        g = cfg.get("grid") or {}
        assert g.get("hindcast_range") and "forecast_range" in g, (product, name)
        if cfg["adapter"] == "opendap" and cfg.get("split_streams") and "{stream}" not in cfg["source_url"]:
            pytest.fail(f"{product}@{name}: split_streams without a {{stream}} placeholder")
    assert catalog.default_source(product) in catalog.sources(product)


# ---- fetch()/assemble() plumbing ------------------------------------------------

def _toy_forecast():
    return xr.Dataset({"precip": (("init_time", "member", "lat", "lon"),
                                  np.ones((1, 2, 3, 3)))},
                      coords={"init_time": [np.datetime64("2026-12-01")], "member": [0, 1],
                              "lat": [0.0, 1.0, 2.0], "lon": [40.0, 41.0, 42.0]})


def _patch(monkeypatch):
    import sys
    import acmaddl.fetch as _  # noqa: F401
    fetchmod = sys.modules["acmaddl.fetch"]
    seen = []

    def fake_cached(product, variable, config, date_range, region, **kw):
        seen.append((product, config["adapter"], config.get("source_name"), config["source_url"]))
        return _toy_forecast()

    monkeypatch.setattr(fetchmod, "_fetch_raw_cached", fake_cached)
    monkeypatch.setattr(fetchmod, "normalize", lambda ds, *a, **k: ds)
    return seen


def test_fetch_default_takes_iri_and_keys_the_cache_by_route(monkeypatch):
    import acmaddl
    seen = _patch(monkeypatch)
    acmaddl.fetch("nmme/ccsm4", "precip", init="2026-12", target="JFM",
                  region=[0, 2, 40, 42], verbose=False)
    product, adapter, route, url = seen[-1]
    assert (product, adapter, route) == ("nmme/ccsm4@iri", "opendap", "iri")
    assert "iridl.ldeo.columbia.edu" in url


def test_fetch_source_ccsr_keeps_the_bare_cache_key(monkeypatch):
    import acmaddl
    seen = _patch(monkeypatch)
    acmaddl.fetch("nmme/ccsm4", "precip", init="2026-12", target="JFM",
                  region=[0, 2, 40, 42], verbose=False, source="ccsr")
    product, adapter, route, url = seen[-1]
    assert (product, adapter, route) == ("nmme/ccsm4", "ccsr", "ccsr")
    assert "forecast.ccsr.columbia.edu" in url


def test_fetch_single_route_product_ignores_auto_and_rejects_wrong_name(monkeypatch):
    import acmaddl
    seen = _patch(monkeypatch)
    acmaddl.fetch("nmme/cfsv2", "precip", init="2026-12", target="JFM",
                  region=[0, 2, 40, 42], verbose=False)
    assert seen[-1][0] == "nmme/cfsv2"                 # its own (only) route: bare key
    with pytest.raises(ValueError, match="no source 'ccsr'"):
        acmaddl.fetch("nmme/cfsv2", "precip", init="2026-12", target="JFM",
                      region=[0, 2, 40, 42], verbose=False, source="ccsr")


def test_assemble_passes_source_to_every_fetch(monkeypatch):
    import sys
    import acmaddl.assemble as _  # noqa: F401
    asm = sys.modules["acmaddl.assemble"]
    calls = []

    def fake_fetch(product, variable, **kw):
        calls.append((product, kw.get("source")))
        return _toy_forecast()

    monkeypatch.setattr(asm, "fetch", fake_fetch)
    monkeypatch.setattr(asm, "_canonicalize", lambda da: da)
    roster = [("CCSM4", "nmme/ccsm4", (1991, 2020)), ("CESM1", "nmme/cesm1", (1991, 2020))]
    asm.assemble(roster, "precip", init="2026-12", target="JFM", region=[0, 2, 40, 42],
                 verbose=False, source="ccsr")
    assert calls and all(src == "ccsr" for _, src in calls)
    calls.clear()
    asm.assemble(roster, "precip", init="2026-12", target="JFM", region=[0, 2, 40, 42],
                 verbose=False)
    assert calls and all(src == "auto" for _, src in calls)


def test_health_reports_the_route(monkeypatch):
    from acmaddl import health
    st = health.check_product("nmme/ccsm4")
    assert st["source"] == "iri" and st["adapter"] == "opendap"
    st = health.check_product("nmme/ccsm4", source="ccsr")
    assert st["source"] == "ccsr" and st["adapter"] == "ccsr"


# ---- the delivered shape does not depend on the route ----------------------------

def test_normalize_drops_iri_level_axis_and_integer_members():
    """IRI serves `tref` with a length-one `Z` level and float member labels;
    CCSR has neither. normalize() delivers the same shape from both."""
    from acmaddl.normalize import normalize
    cfg = catalog.get("nmme/ccsm4", "iri")
    raw = xr.Dataset(
        {"tref": (("S", "L", "M", "Z", "Y", "X"), np.full((1, 1, 2, 1, 2, 2), 300.0))},
        coords={"S": [803.0], "L": [0.5], "M": [1.0, 2.0], "Z": [2.0],
                "Y": [0.0, 1.0], "X": [40.0, 41.0]})
    raw["S"].attrs["units"] = "months since 1960-01-01"
    out = normalize(raw, cfg, "temp")
    assert "Z" not in out.dims and "Z" not in out.coords
    assert out["member"].dtype.kind == "i" and list(out["member"].values) == [1, 2]
    assert out["temp"].attrs["units"] == "C"
    np.testing.assert_allclose(out["temp"].values, 300.0 - 273.15)
    # A member axis that is not integral is left alone.
    odd = raw.assign_coords(M=[1.0, 2.5])
    assert normalize(odd, cfg, "temp")["member"].dtype.kind == "f"
