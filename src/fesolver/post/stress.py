
"""Strain/stress recovery. Owner: Brian.  Spec: spec/SPEC-post.md"""
from __future__ import annotations

import numpy as np

from fesolver.core.mesh_utils import tet_volumes
from fesolver.core.types import Material, Mesh, Results, Solution


def von_mises(stress):
    """Calculate von Mises stress from Voigt stress components."""

    sx, sy, sz, txy, tyz, tzx = np.moveaxis(stress, -1, 0)

    return np.sqrt(
        0.5 * ((sx - sy)**2 + (sy - sz)**2 + (sz - sx)**2)
        + 3 * (txy**2 + tyz**2 + tzx**2)
    )


def principal_stresses(stress):
    """Calculate principal stresses in descending order."""

    sx, sy, sz, txy, tyz, tzx = np.moveaxis(stress, -1, 0)

    tensor = np.zeros(stress.shape[:-1] + (3, 3))

    tensor[..., 0, 0] = sx
    tensor[..., 1, 1] = sy
    tensor[..., 2, 2] = sz

    tensor[..., 0, 1] = txy
    tensor[..., 1, 0] = txy

    tensor[..., 1, 2] = tyz
    tensor[..., 2, 1] = tyz

    tensor[..., 2, 0] = tzx
    tensor[..., 0, 2] = tzx

    return np.linalg.eigvalsh(tensor)[..., ::-1]


def strain_displacement_matrix(nodes):
    """Calculate the B matrix for a linear tetrahedral element."""

    matrix = np.column_stack((np.ones(4), nodes))
    coefficients = np.linalg.inv(matrix)
    gradients = coefficients[1:, :].T

    B = np.zeros((6, 12))

    for i, (dx, dy, dz) in enumerate(gradients):
        j = 3 * i

        B[0, j] = dx
        B[1, j + 1] = dy
        B[2, j + 2] = dz

        B[3, j] = dy
        B[3, j + 1] = dx

        B[4, j + 1] = dz
        B[4, j + 2] = dy

        B[5, j] = dz
        B[5, j + 2] = dx

    return B


def compute_results(mesh: Mesh, material: Material, solution: Solution) -> Results:
    """eps_e = B_e u_e (constant per tet), sigma_e = D eps_e, von Mises per element, then
    volume-weighted average to nodes. If material.yield_strength is set, add a
    'Safety factor (yield)' entry to extra_nodal_scalars."""

    strain_elem = np.zeros((mesh.n_elements, 6))
    stress_elem = np.zeros((mesh.n_elements, 6))

    D = material.D

    # Element strain and stress
    for i, element in enumerate(mesh.elements):
        nodes = mesh.nodes[element]
        B = strain_displacement_matrix(nodes)

        u_e = solution.displacement[element].ravel()

        strain_elem[i] = B @ u_e
        stress_elem[i] = D @ strain_elem[i]

    # Element von Mises stress
    von_mises_elem = von_mises(stress_elem)

    # Volume-weighted nodal averaging
    volumes = tet_volumes(mesh.nodes, mesh.elements)

    strain_nodal = np.zeros((mesh.n_nodes, 6))
    stress_nodal = np.zeros((mesh.n_nodes, 6))
    nodal_volumes = np.zeros(mesh.n_nodes)

    for i, element in enumerate(mesh.elements):
        volume = volumes[i]

        for node in element:
            strain_nodal[node] += strain_elem[i] * volume
            stress_nodal[node] += stress_elem[i] * volume
            nodal_volumes[node] += volume

    valid = nodal_volumes > 0

    strain_nodal[valid] /= nodal_volumes[valid, None]
    stress_nodal[valid] /= nodal_volumes[valid, None]

    # Nodal von Mises stress
    von_mises_nodal = von_mises(stress_nodal)

    # Principal stresses
    principal_nodal = principal_stresses(stress_nodal)

    extra_nodal_scalars = {
        "Maximum principal stress [Pa]": principal_nodal[:, 0],
        "Middle principal stress [Pa]": principal_nodal[:, 1],
        "Minimum principal stress [Pa]": principal_nodal[:, 2],
    }

    # Yield safety factor
    if material.yield_strength is not None:
        safety_factor = np.full(mesh.n_nodes, 15.0)

        np.divide(
            material.yield_strength,
            von_mises_nodal,
            out=safety_factor,
            where=von_mises_nodal > 0,
        )

        safety_factor = np.minimum(safety_factor, 15.0)

        extra_nodal_scalars["Safety factor (yield)"] = safety_factor

    return Results(
        displacement=solution.displacement,
        reactions=solution.reactions,
        strain_elem=strain_elem,
        stress_elem=stress_elem,
        stress_nodal=stress_nodal,
        strain_nodal=strain_nodal,
        von_mises_nodal=von_mises_nodal,
        von_mises_elem=von_mises_elem,
        extra_nodal_scalars=extra_nodal_scalars,
    )
