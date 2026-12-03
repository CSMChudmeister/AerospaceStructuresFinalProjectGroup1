"""Linear static solve K u = f. Owner: Xander.  Spec: spec/SPEC-solver.md"""
from __future__ import annotations

from typing import Literal

from fesolver.core.types import BoundaryConditions, Material, Mesh, Solution


def solve_static(mesh: Mesh, material: Material, bcs: BoundaryConditions, *,
                 method: Literal["direct", "cg"] = "direct") -> Solution:
    """Assemble sparse K (vectorised tet4 stiffness, COO->CSR), apply Dirichlet DOFs,
    solve, and compute reactions R = K u - f at fixed DOFs.
    Must raise a clear error for a singular system (rigid-body modes / no supports)."""
    raise NotImplementedError("owner: Xander")
