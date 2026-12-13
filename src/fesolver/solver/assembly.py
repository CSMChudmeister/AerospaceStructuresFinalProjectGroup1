"""Vectorized global stiffness matrix assembly (COO -> CSR).

Conventions follow `fesolver.core.types`:
  * SI units: stiffness entries in N/m.
  * 0-based interleaved DOFs: node n, axis a (0=x, 1=y, 2=z) -> 3*n + a.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from fesolver.core.types import Material, Mesh
from fesolver.solver.tet4 import tet4_stiffness


def assemble_stiffness(mesh: Mesh, material: Material) -> sp.csr_matrix:
    """Assemble global sparse stiffness matrix K (N/m) in CSR format via COO.

    Args:
        mesh: Volume tet4 mesh with nodes of shape (N, 3) in metres and
            elements of shape (M, 4) in 0-based right-handed order.
        material: Isotropic linear-elastic material providing finite 6x6 `D` in Pa.

    Returns:
        K: Symmetric sparse CSR matrix of shape (3*N, 3*N) and dtype float64.

    Raises:
        ValueError: If `mesh.element_type` is not `"tet4"`, or if `mesh`/`material`
            fail element stiffness validation.
    """
    if mesh.element_type != "tet4":
        raise ValueError(f"Unsupported element_type {mesh.element_type!r}; expected 'tet4'.")

    Ke = tet4_stiffness(mesh.nodes, mesh.elements, material)
    n_dofs = 3 * len(mesh.nodes)
    m = len(Ke)
    if m == 0:
        return sp.csr_matrix((n_dofs, n_dofs), dtype=np.float64)

    idx_dtype = np.int32 if n_dofs <= np.iinfo(np.int32).max else np.int64
    elements = np.asarray(mesh.elements, dtype=idx_dtype)
    el_dofs = (3 * elements[:, :, None] + np.arange(3, dtype=idx_dtype)).reshape(m, 12)
    rows = np.broadcast_to(el_dofs[:, :, None], (m, 12, 12)).ravel()
    cols = np.broadcast_to(el_dofs[:, None, :], (m, 12, 12)).ravel()
    data = Ke.ravel()

    K = sp.coo_matrix((data, (rows, cols)), shape=(n_dofs, n_dofs), dtype=np.float64).tocsr()
    # Explicit symmetrization eliminates ~1e-16 summation-order asymmetry from COO->CSR.
    # Halve before adding to avoid 2x overflow on large finite entries.
    K = 0.5 * K + 0.5 * K.T
    if not np.all(np.isfinite(K.data)):
        raise ValueError("Non-finite entry encountered in assembled global stiffness matrix.")
    return K
