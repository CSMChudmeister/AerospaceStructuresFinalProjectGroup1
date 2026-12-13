"""Face selection helpers (GUI picking calls these too). Owner: Brian.  Spec: spec/SPEC-conditions.md"""
from __future__ import annotations

import numpy as np

from fesolver.core.types import FloatArray, IntArray, Mesh, Selection


def select_tris_on_plane(mesh: Mesh, point: FloatArray, normal: FloatArray, tol: float) -> Selection:
    """All surface tris whose three nodes lie within `tol` (m) of the plane."""
    normal_length = np.linalg.norm(normal)

    if normal_length == 0:
        raise ValueError("Plane normal must be nonzero")

    unit_normal = normal / normal_length

    tri_nodes = mesh.nodes[mesh.surface_tris]

    distances = np.abs((tri_nodes - point) @ unit_normal)

    mask = np.all(distances <= tol, axis=1)

    return Selection(tri_ids=np.flatnonzero(mask))



def select_tris_in_box(mesh: Mesh, lo: FloatArray, hi: FloatArray) -> Selection:
    """Surface tris whose centroid is inside the axis-aligned box [lo, hi] (m)."""
    centroids = mesh.nodes[mesh.surface_tris].mean(axis=1)

    mask = np.all((centroids >= lo) & (centroids <= hi), axis=1)

    return Selection(tri_ids=np.flatnonzero(mask))


def select_tris_by_group(mesh: Mesh, group_ids: IntArray) -> Selection:
    """Surface tris belonging to the given `mesh.surface_groups` ids (CAD-like face picking)."""
    if mesh.surface_groups is None:
        return Selection()

    mask = np.isin(mesh.surface_groups, group_ids)

    return Selection(tri_ids=np.flatnonzero(mask))