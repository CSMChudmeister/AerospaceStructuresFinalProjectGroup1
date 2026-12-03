"""Resolve user supports/loads into DOF-level boundary conditions. Owner: Brian."""
from __future__ import annotations

from fesolver.core.types import BoundaryConditions, Study


def build_boundary_conditions(study: Study) -> BoundaryConditions:
    """Supports -> fixed_dofs/values. Loads -> consistent nodal force vector:
    ForceLoad spread by area, PressureLoad = p * area * inward normal / 3 per tri node,
    GravityLoad = rho * g * V_e / 4 per tet node. Overlapping supports: later wins, but warn."""
    raise NotImplementedError("owner: Brian")
