"""Material database. Owner: Kaden.  Spec: spec/SPEC-materials.md"""
from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files

from fesolver.core.types import Material


@lru_cache(maxsize=1)
def _load() -> dict[str, Material]:
    raw = json.loads((files("fesolver.materials") / "data" / "materials.json").read_text("utf-8"))
    out: dict[str, Material] = {}
    for r in raw["materials"]:
        out[r["name"]] = Material(
            name=r["name"], youngs_modulus=r["E_GPa"] * 1e9, poissons_ratio=r["nu"],
            density=r["rho_kg_m3"],
            yield_strength=None if r.get("yield_MPa") is None else r["yield_MPa"] * 1e6,
            ultimate_strength=None if r.get("uts_MPa") is None else r["uts_MPa"] * 1e6,
            category=r.get("category", ""), source=r.get("source", ""))
    return out


def list_materials(category: str | None = None) -> list[str]:
    return sorted(n for n, m in _load().items() if category in (None, m.category))


def get_material(name: str) -> Material:
    try:
        return _load()[name]
    except KeyError:
        raise KeyError(f"Unknown material {name!r}. Available: {list_materials()}") from None
