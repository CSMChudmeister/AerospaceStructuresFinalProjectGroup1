"""Mesh import. Owner: Kaden.  Spec: spec/SPEC-mesh-io.md"""
from __future__ import annotations

from pathlib import Path

from fesolver.core.types import FloatArray, IntArray, Mesh


def load_mesh(path: str | Path, unit_scale: float = 1.0, segment_angle_deg: float = 30.0) -> Mesh:
    """Read a volume tet mesh (.msh/.vtk/.vtu/.inp/... via meshio) into a `Mesh`.

    `unit_scale` converts file units to metres (mm file -> 1e-3). Must fix tet orientation,
    drop non-tet cells with a clear error/warning, and populate `surface_groups`.
    """
    raise NotImplementedError("owner: Kaden")


def load_stl_surface(path: str | Path, unit_scale: float = 1.0) -> tuple[FloatArray, IntArray]:
    """Read the original STL for display/reference only -> (vertices (V,3) m, triangles (T,3))."""
    raise NotImplementedError("owner: Kaden")


def segment_surface(mesh_nodes: FloatArray, tris: IntArray, angle_deg: float = 30.0) -> IntArray:
    """Label surface triangles into CAD-like faces (flood fill across edges whose
    dihedral angle < angle_deg). Returns (K,) int group ids."""
    raise NotImplementedError("owner: Kaden")


def mesh_quality_report(mesh: Mesh) -> dict[str, float]:
    """n_nodes, n_elements, min/max volume, worst aspect ratio, n_inverted, n_orphan_nodes."""
    raise NotImplementedError("owner: Kaden")
