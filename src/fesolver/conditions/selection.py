"""Face selection helpers (GUI picking calls these too). Owner: Brian.  Spec: spec/SPEC-conditions.md"""
from __future__ import annotations

from fesolver.core.types import FloatArray, IntArray, Mesh, Selection


def select_tris_on_plane(mesh: Mesh, point: FloatArray, normal: FloatArray, tol: float) -> Selection:
    """All surface tris whose three nodes lie within `tol` (m) of the plane."""
    raise NotImplementedError("owner: Brian")


def select_tris_in_box(mesh: Mesh, lo: FloatArray, hi: FloatArray) -> Selection:
    """Surface tris whose centroid is inside the axis-aligned box [lo, hi] (m)."""
    raise NotImplementedError("owner: Brian")


def select_tris_by_group(mesh: Mesh, group_ids: IntArray) -> Selection:
    """Surface tris belonging to the given `mesh.surface_groups` ids (CAD-like face picking)."""
    raise NotImplementedError("owner: Brian")
