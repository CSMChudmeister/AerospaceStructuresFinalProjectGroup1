"""The supports and loads the user has set up. Owner: Shanko.  Spec: spec/SPEC-gui.md (S4)

No Qt and no VTK here, so the rules are testable in CI. The window's Supports and Loads
panels add, edit and delete through a `StudySetup`, and `build_study` copies its lists into
the `Study`. Only input checks live here (non-empty selection, finite non-zero values, unique
names); turning conditions into DOFs and forces is the `conditions` module's job.
"""
from __future__ import annotations

import math
from typing import Literal

import numpy as np

from fesolver.core.types import FixedSupport, ForceLoad, GravityLoad, Load, PressureLoad

Condition = FixedSupport | ForceLoad | PressureLoad | GravityLoad
Kind = Literal["support", "load"]
_AXES = "XYZ"


def kind_of(cond: Condition) -> Kind:
    return "support" if isinstance(cond, FixedSupport) else "load"


def _finite(values) -> bool:
    return all(math.isfinite(float(v)) for v in np.ravel(values))


def validate(cond: Condition) -> None:
    """Raise ValueError (with a message for the user) if `cond` cannot be applied."""
    if not isinstance(cond, (FixedSupport, ForceLoad, PressureLoad, GravityLoad)):
        raise ValueError(f"Unknown condition type {type(cond).__name__}")
    if not cond.name.strip():
        raise ValueError("Give the condition a name.")
    if not isinstance(cond, GravityLoad):
        sel = cond.selection
        if len(sel.tri_ids) == 0 and len(sel.node_ids) == 0:
            raise ValueError("Select at least one face first (click it in the 3D view).")
    if isinstance(cond, FixedSupport):
        if not any(cond.fixed):
            raise ValueError("A support must fix at least one direction.")
        if not _finite(cond.values):
            raise ValueError("Prescribed displacements must be finite numbers.")
    elif isinstance(cond, ForceLoad):
        if not _finite(cond.force) or not any(float(f) != 0.0 for f in cond.force):
            raise ValueError("The force must be finite and not zero.")
    elif isinstance(cond, PressureLoad):
        if not math.isfinite(cond.pressure) or cond.pressure == 0.0:
            raise ValueError("The pressure must be finite and not zero.")
    elif not _finite(cond.acceleration) or not any(float(a) != 0.0 for a in cond.acceleration):
        raise ValueError("The gravity acceleration must be finite and not zero.")


class StudySetup:
    """Ordered supports and loads. `supports` / `loads` return copies: change them only through
    `add`, `replace`, `remove` and `clear`, which validate."""

    def __init__(self) -> None:
        self._supports: list[FixedSupport] = []
        self._loads: list[Load] = []

    @property
    def supports(self) -> list[FixedSupport]:
        return list(self._supports)

    @property
    def loads(self) -> list[Load]:
        return list(self._loads)

    def _list(self, kind: Kind) -> list:
        if kind == "support":
            return self._supports
        if kind == "load":
            return self._loads
        raise ValueError(f"kind must be 'support' or 'load', got {kind!r}")

    def _check(self, cond: Condition, skip: Condition | None = None) -> None:
        validate(cond)
        others = [c for c in (*self._supports, *self._loads) if c is not skip]
        if any(c.name == cond.name for c in others):
            raise ValueError(f"The name {cond.name!r} is already used; pick another name.")
        if isinstance(cond, GravityLoad) and any(isinstance(c, GravityLoad) for c in others):
            raise ValueError("Gravity is already applied; edit the existing gravity load.")

    def add(self, cond: Condition) -> None:
        self._check(cond)
        self._list(kind_of(cond)).append(cond)

    def replace(self, kind: Kind, index: int, cond: Condition) -> None:
        items = self._list(kind)
        old = items[index]
        if kind_of(cond) != kind:
            raise ValueError(f"Cannot put a {kind_of(cond)} in the {kind} list.")
        self._check(cond, skip=old)
        items[index] = cond

    def remove(self, kind: Kind, index: int) -> None:
        del self._list(kind)[index]

    def clear(self) -> None:
        self._supports.clear()
        self._loads.clear()

    def next_name(self, prefix: str) -> str:
        """`"<prefix> n"` with the smallest n >= 1 not already used."""
        used = {c.name for c in (*self._supports, *self._loads)}
        n = 1
        while f"{prefix} {n}" in used:
            n += 1
        return f"{prefix} {n}"


# ----------------------------------------------------------------------------- display text
def _vec(v) -> str:
    return "(" + ", ".join(f"{float(x):g}" for x in v) + ")"


def _where(sel) -> str:
    parts = []
    if len(sel.tri_ids):
        parts.append(f"{len(sel.tri_ids)} tris")
    if len(sel.node_ids):
        parts.append(f"{len(sel.node_ids)} nodes")
    return " (" + ", ".join(parts) + ")" if parts else ""


def describe(cond: Condition) -> str:
    """One line for the panel list, with units."""
    if isinstance(cond, FixedSupport):
        if any(v != 0.0 for v in cond.values):
            what = ", ".join(f"{_AXES[a]} = {cond.values[a]:g} m"
                             for a in range(3) if cond.fixed[a])
        elif all(cond.fixed):
            what = "fixed"
        else:
            what = "roller, " + ", ".join(_AXES[a] for a in range(3) if cond.fixed[a]) + " fixed"
        return f"{cond.name}: {what}{_where(cond.selection)}"
    if isinstance(cond, ForceLoad):
        mag = float(np.linalg.norm(cond.force))
        return f"{cond.name}: force {_vec(cond.force)} N, |F| = {mag:g} N{_where(cond.selection)}"
    if isinstance(cond, PressureLoad):
        return f"{cond.name}: pressure {cond.pressure:.4g} Pa{_where(cond.selection)}"
    return f"{cond.name}: gravity {_vec(cond.acceleration)} m/s^2"


def type_label(cond: Condition) -> str:
    """Load type as shown in the load dialog's type combo ("Support" for supports)."""
    return {ForceLoad: "Force", PressureLoad: "Pressure", GravityLoad: "Gravity"}.get(
        type(cond), "Support")
