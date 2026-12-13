
"""Resolve user supports/loads into DOF-level boundary conditions. Owner: Brian."""
from __future__ import annotations

import warnings

import numpy as np

from fesolver.core.mesh_utils import tet_volumes, tri_areas_normals
from fesolver.core.types import (
    BoundaryConditions,
    ForceLoad,
    GravityLoad,
    PressureLoad,
    Study,
)


def build_boundary_conditions(study: Study) -> BoundaryConditions:
    """Supports -> fixed_dofs/values. Loads -> consistent nodal force vector:
    ForceLoad spread by area, PressureLoad = p * area * inward normal / 3 per tri node,
    GravityLoad = rho * g * V_e / 4 per tet node. Overlapping supports: later wins, but warn."""

    mesh = study.mesh
    fixed = {}
    force = np.zeros(3 * mesh.n_nodes)

    # Supports
    for support in study.supports:
        selection = support.selection

        tri_nodes = mesh.surface_tris[selection.tri_ids].ravel()
        node_ids = np.unique(np.concatenate((tri_nodes, selection.node_ids)))

        for node in node_ids:
            for axis in range(3):
                if support.fixed[axis]:
                    dof = 3 * node + axis
                    value = support.values[axis]

                    if dof in fixed and fixed[dof] != value:
                        warnings.warn(
                            f"Conflicting support values for DOF {dof}; later support wins.",
                            UserWarning,
                            stacklevel=2,
                        )

                    fixed[dof] = value

    # Loading
    nodal_force = force.reshape(-1, 3)

    for load in study.loads:

        # Force loading
        if isinstance(load, ForceLoad):
            selection = load.selection
            applied_force = np.asarray(load.force)

            # Surface force distributed by triangle area
            if selection.tri_ids.size:
                tris = mesh.surface_tris[np.unique(selection.tri_ids)]
                areas, _ = tri_areas_normals(mesh.nodes, tris)
                total_area = areas.sum()

                if total_area > 0:
                    for tri, area in zip(tris, areas, strict=True):
                        contribution = applied_force * area / (3 * total_area)

                        for node in tri:
                            nodal_force[node] += contribution

            # Force distributed evenly across selected nodes
            elif selection.node_ids.size:
                node_ids = np.unique(selection.node_ids)
                contribution = applied_force / len(node_ids)

                for node in node_ids:
                    nodal_force[node] += contribution

        # Pressure loading
        elif isinstance(load, PressureLoad):
            selection = load.selection

            if selection.tri_ids.size:
                tris = mesh.surface_tris[np.unique(selection.tri_ids)]
                areas, normals = tri_areas_normals(mesh.nodes, tris)

                for tri, area, normal in zip(tris, areas, normals, strict=True):
                    contribution = -load.pressure * area * normal / 3

                    for node in tri:
                        nodal_force[node] += contribution

        # Gravity loading
        elif isinstance(load, GravityLoad):
            density = study.material.density
            acceleration = np.asarray(load.acceleration)
            volumes = tet_volumes(mesh.nodes, mesh.elements)

            for element, volume in zip(mesh.elements, volumes, strict=True):
                contribution = density * volume * acceleration / 4

                for node in element:
                    nodal_force[node] += contribution

    fixed_dofs = np.array(sorted(fixed), dtype=np.int64)
    fixed_values = np.array([fixed[dof] for dof in fixed_dofs], dtype=np.float64)

    return BoundaryConditions(fixed_dofs, fixed_values, force)
