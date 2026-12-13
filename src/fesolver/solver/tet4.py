"""Vectorized linear 4-node tetrahedron (tet4) kinematics and element stiffness.

Conventions follow `fesolver.core.types`:
  * SI units: coordinates in m, volumes in m^3, B in m^-1, Ke in N/m.
  * 0-based interleaved DOFs per element: [u0x, u0y, u0z, ..., u3x, u3y, u3z].
  * Engineering Voigt strain order: [xx, yy, zz, xy, yz, zx].
"""
from __future__ import annotations

import numpy as np

from fesolver.core.types import FloatArray, IntArray, Material

_MIN_REL_SIX_VOLUME = 1e-12


def tet4_volumes_and_B(nodes: FloatArray, elements: IntArray) -> tuple[FloatArray, FloatArray]:
    """Compute signed positive volumes and strain-displacement B matrices for tet4 elements.

    Args:
        nodes: Nodal coordinates of shape (N, 3) in metres.
        elements: Element node connectivity of shape (M, 4), 0-based right-handed order.

    Returns:
        volumes: Element volumes of shape (M,) in m^3.
        B: Strain-displacement matrices of shape (M, 6, 12) in m^-1 for Voigt
            engineering strains [xx, yy, zz, xy, yz, zx].

    Raises:
        ValueError: If array shapes, dtypes, indices, or finiteness are invalid,
            or any element has non-positive or scale-degenerate volume.
    """
    nodes_arr = np.asarray(nodes)
    elements_arr = np.asarray(elements)
    if nodes_arr.ndim != 2 or nodes_arr.shape[1] != 3:
        raise ValueError(f"nodes must have shape (N, 3), got {nodes_arr.shape}")
    if not (
        np.issubdtype(nodes_arr.dtype, np.number)
        and not np.issubdtype(nodes_arr.dtype, np.complexfloating)
    ):
        raise ValueError(f"nodes must have a real numeric dtype, got {nodes_arr.dtype}")
    nodes_f = np.asarray(nodes_arr, dtype=np.float64)
    if not np.all(np.isfinite(nodes_f)):
        raise ValueError("nodes must contain only finite real coordinates.")

    if elements_arr.ndim != 2 or elements_arr.shape[1] != 4:
        raise ValueError(f"elements must have shape (M, 4), got {elements_arr.shape}")
    if not np.issubdtype(elements_arr.dtype, np.integer):
        raise ValueError(f"elements must have an integer dtype, got {elements_arr.dtype}")

    m = len(elements_arr)
    if m == 0:
        return np.empty(0, dtype=np.float64), np.empty((0, 6, 12), dtype=np.float64)
    if elements_arr.min() < 0 or elements_arr.max() >= len(nodes_f):
        raise ValueError("elements reference node indices out of range")
    elements_i = np.asarray(elements_arr, dtype=np.int64)

    p = nodes_f[elements_i]  # (M, 4, 3)
    a = p[:, 1] - p[:, 0]
    b = p[:, 2] - p[:, 0]
    c = p[:, 3] - p[:, 0]

    bc = np.cross(b, c)
    ca = np.cross(c, a)
    ab = np.cross(a, b)

    six_v = np.einsum("ij,ij->i", a, bc)
    volumes = six_v / 6.0
    if not (np.all(np.isfinite(volumes)) and np.all(volumes > 0.0)):
        raise ValueError("All tet4 elements must have positive finite volume (got <= 0 or non-finite).")

    h = np.maximum.reduce(
        [np.max(np.abs(a), axis=1), np.max(np.abs(b), axis=1), np.max(np.abs(c), axis=1)]
    )
    rel_six_v = ((six_v / h) / h) / h
    if not np.all(rel_six_v > _MIN_REL_SIX_VOLUME):
        raise ValueError(
            "Degenerate or nearly coplanar tet4 element detected (volume too small relative to edge length)."
        )

    six_v_col = six_v[:, None]
    g1 = bc / six_v_col
    g2 = ca / six_v_col
    g3 = ab / six_v_col
    g0 = -(g1 + g2 + g3)
    grads = np.stack((g0, g1, g2, g3), axis=1)  # (M, 4, 3)
    if not np.all(np.isfinite(grads)):
        raise ValueError("Non-finite shape-function gradients in tet4 elements.")

    bx, by, bz = grads[:, :, 0], grads[:, :, 1], grads[:, :, 2]
    B = np.zeros((m, 6, 12), dtype=np.float64)
    B[:, 0, 0::3] = bx  # eps_xx = du_x / dx
    B[:, 1, 1::3] = by  # eps_yy = du_y / dy
    B[:, 2, 2::3] = bz  # eps_zz = du_z / dz
    B[:, 3, 0::3] = by  # gamma_xy = du_x / dy + du_y / dx
    B[:, 3, 1::3] = bx
    B[:, 4, 1::3] = bz  # gamma_yz = du_y / dz + du_z / dy
    B[:, 4, 2::3] = by
    B[:, 5, 0::3] = bz  # gamma_zx = du_z / dx + du_x / dz
    B[:, 5, 2::3] = bx

    return volumes, B


def tet4_stiffness(nodes: FloatArray, elements: IntArray, material: Material) -> FloatArray:
    """Compute vectorized, explicitly symmetrized tet4 element stiffness matrices Ke = V * B^T D B.

    Args:
        nodes: Nodal coordinates of shape (N, 3) in metres.
        elements: Element node connectivity of shape (M, 4), 0-based right-handed order.
        material: Isotropic linear-elastic material providing finite 6x6 `D` in Pa.

    Returns:
        Ke: Symmetric element stiffness matrices of shape (M, 12, 12) in N/m.

    Raises:
        ValueError: If `material.D`, `nodes`, or `elements` are invalid, or `Ke` is non-finite.
    """
    D = np.asarray(material.D, dtype=np.float64)
    if D.shape != (6, 6) or not np.all(np.isfinite(D)):
        raise ValueError("material.D must be a finite (6, 6) matrix.")

    volumes, B = tet4_volumes_and_B(nodes, elements)
    if len(volumes) == 0:
        return np.empty((0, 12, 12), dtype=np.float64)

    DB = np.einsum("ij,ejl->eil", D, B)
    Ke = np.einsum("e,eik,eil->ekl", volumes, B, DB)
    Ke = 0.5 * (Ke + Ke.swapaxes(1, 2))
    if not np.all(np.isfinite(Ke)):
        raise ValueError("Non-finite element stiffness matrix encountered.")
    return Ke
