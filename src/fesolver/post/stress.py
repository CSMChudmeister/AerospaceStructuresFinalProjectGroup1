"""Strain/stress recovery. Owner: Brian.  Spec: spec/SPEC-post.md"""
from __future__ import annotations

from fesolver.core.types import Material, Mesh, Results, Solution


def compute_results(mesh: Mesh, material: Material, solution: Solution) -> Results:
    """eps_e = B_e u_e (constant per tet), sigma_e = D eps_e, von Mises per element, then
    volume-weighted average to nodes. If material.yield_strength is set, add a
    'Safety factor (yield)' entry to extra_nodal_scalars."""
    raise NotImplementedError("owner: Brian")
