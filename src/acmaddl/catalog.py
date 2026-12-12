import yaml
from datetime import date
from pathlib import Path

from .errors import VariableNotSupported

_CATALOG_PATH = Path(__file__).parent / "catalog.yaml"
with open(_CATALOG_PATH) as f:
    _catalog = yaml.safe_load(f)


def _enrich(entry: dict) -> dict:
    result = dict(entry)
    deprecated_after = result.get("deprecated_after")
    if deprecated_after:
        result["deprecated"] = date.fromisoformat(deprecated_after) <= date.today()
    else:
        result["deprecated"] = False
    return result


def list_products(include_deprecated: bool = True) -> list[str]:
    if include_deprecated:
        return list(_catalog.keys())
    return [k for k, v in _catalog.items()
            if "alias_of" not in v and not _enrich(v).get("deprecated", False)]


AUTO_SOURCE = "auto"


def sources(product_name: str) -> dict:
    """The routes a product can be fetched through: ``{source_name: adapter}``.

    The first key is the entry's own (top-level) route; the rest come from its
    ``sources:`` block. A product with a single route returns one key.
    """
    if product_name not in _catalog:
        raise KeyError(f"Product not found: {product_name}")
    entry = _catalog[product_name]
    if "alias_of" in entry:
        entry = _catalog[entry["alias_of"]]
    out = {entry.get("source_name", entry.get("adapter")): entry.get("adapter")}
    for name, overlay in (entry.get("sources") or {}).items():
        out[name] = (overlay or {}).get("adapter", entry.get("adapter"))
    return out


def default_source(product_name: str) -> str:
    """The route ``fetch(source="auto")`` takes: the catalog's ``default_source``
    (declared where one route publishes a cycle's data earlier than the others),
    else the entry's own route."""
    if product_name not in _catalog:
        raise KeyError(f"Product not found: {product_name}")
    entry = _catalog[product_name]
    if "alias_of" in entry:
        entry = _catalog[entry["alias_of"]]
    return entry.get("default_source") or entry.get("source_name", entry.get("adapter"))


def _resolve_source(product_name: str, entry: dict, source) -> dict:
    """Apply the named route to a catalog entry.

    An entry's top-level keys describe one route, named by ``source_name`` (default:
    its adapter name). ``sources:`` holds alternate routes as overlays on those keys:
    a key in the overlay replaces the top-level one, ``null`` removes it, and
    ``variables``/``grid`` are replaced whole. ``source="auto"`` (or None) takes
    ``default_source`` if declared, else the top-level route. The resolved config
    carries ``source_name`` (the route taken) and ``sources`` (every route name).
    """
    primary = entry.get("source_name", entry.get("adapter"))
    overlays = dict(entry.get("sources") or {})
    names = [primary] + [n for n in overlays if n != primary]
    if source is None or source == AUTO_SOURCE:
        source = entry.get("default_source") or primary
    if source not in names:
        raise ValueError(
            f"Product {product_name!r} has no source {source!r}; choose one of "
            f"{names} or {AUTO_SOURCE!r}."
        )
    resolved = {k: v for k, v in entry.items() if k not in ("sources", "default_source")}
    if source != primary:
        for k, v in (overlays[source] or {}).items():
            if v is None:
                resolved.pop(k, None)
            else:
                resolved[k] = v
    resolved["source_name"] = source
    resolved["sources"] = names
    resolved["default_source"] = entry.get("default_source") or primary
    return resolved


def info(product_name: str, source: str | None = AUTO_SOURCE) -> dict:
    """Resolved config for a product, through the route ``source`` names.

    ``source="auto"`` (the default) is the route ``fetch()`` takes by default:
    the entry's ``default_source``, else its own top-level route. Any name from
    ``sources(product_name)`` selects that route explicitly.
    """
    if product_name not in _catalog:
        raise KeyError(f"Product not found: {product_name}")
    entry = _catalog[product_name]
    # Deprecation alias: an old product id that resolves to its successor's
    # config (so existing callers keep working) with a deprecation warning.
    alias = entry.get("alias_of")
    if alias:
        if alias not in _catalog:
            raise KeyError(
                f"Product {product_name!r} aliases unknown product {alias!r}"
            )
        import warnings
        warnings.warn(
            f"Product {product_name!r} is deprecated; use {alias!r} instead.",
            DeprecationWarning, stacklevel=2,
        )
        resolved = _resolve_source(alias, _enrich(_catalog[alias]), source)
        resolved["deprecated"] = True
        resolved["aliased_from"] = product_name
        return resolved

    resolved = _resolve_source(product_name, _enrich(entry), source)
    # Date-based deprecation: a product whose `deprecated_after` has passed.
    # Warn on every resolution (info/get is on the fetch path, fetch.py), so
    # callers get a clear notice at the point of use, not just in health checks.
    if resolved.get("deprecated"):
        import warnings
        bits = []
        if resolved.get("deprecated_after"):
            bits.append(f"scheduled sunset {resolved['deprecated_after']}")
        if resolved.get("successor"):
            bits.append(f"use {resolved['successor']} instead")
        tail = f" ({'; '.join(bits)})" if bits else ""
        msg = f"Product {product_name!r} is deprecated{tail}."
        if resolved.get("deprecation_note"):
            msg += " " + resolved["deprecation_note"]
        warnings.warn(msg, DeprecationWarning, stacklevel=2)
    return resolved


get = info


def variables(product_name: str) -> list[str]:
    """The variable names a product declares, in catalog order."""
    return list(info(product_name).get("variables") or {})


def require_variable(product_name: str, variable: str, config: dict | None = None):
    """Raise :class:`VariableNotSupported` unless the product declares ``variable``.

    The catalog knows statically which variables a product carries, so a
    capability mismatch can be reported before any network I/O — and typed, so
    callers can tell it apart from a transient availability gap. Pass an
    already-resolved ``config`` to reuse it (and avoid re-emitting a
    deprecation warning for aliased products).
    """
    cfg = info(product_name) if config is None else config
    available = list(cfg.get("variables") or {})
    if variable not in available:
        raise VariableNotSupported(product_name, variable, available)
