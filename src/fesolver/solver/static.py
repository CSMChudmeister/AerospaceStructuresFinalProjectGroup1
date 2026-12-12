"""Linear static solve K u = f. Owner: Xander.  Spec: spec/SPEC-solver.md"""
from __future__ import annotations

from typing import Literal

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fesolver.core.types import (
    BoundaryConditions,
    FloatArray,
    IntArray,
    Material,
    Mesh,
    Solution,
)
from fesolver.solver.assembly import assemble_stiffness


def _validate_real_1d(
    arr_like: object, name: str, expected_len: int | None = None
) -> FloatArray:
    """Validate that an input is a finite 1D real numeric array and return float64."""
    arr = np.asarray(arr_like)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if not (
        np.issubdtype(arr.dtype, np.number)
        and not np.issubdtype(arr.dtype, np.complexfloating)
    ):
        raise ValueError(f"{name} must have a real numeric dtype, got {arr.dtype}")
    if expected_len is not None and len(arr) != expected_len:
        raise ValueError(f"{name} must have length {expected_len}, got {len(arr)}")
    out = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite real values.")
    return out


def _validate_bcs(
    bcs: BoundaryConditions, n_dofs: int
) -> tuple[IntArray, FloatArray, FloatArray, np.ndarray]:
    """Validate BoundaryConditions shapes, dtypes, bounds, finiteness, and uniqueness."""
    fixed_raw = np.asarray(bcs.fixed_dofs)
    if fixed_raw.ndim != 1:
        raise ValueError(f"bcs.fixed_dofs must be 1D, got shape {fixed_raw.shape}")
    if not np.issubdtype(fixed_raw.dtype, np.integer):
        raise ValueError(f"bcs.fixed_dofs must have an integer dtype, got {fixed_raw.dtype}")
    if fixed_raw.size and (fixed_raw.min() < 0 or fixed_raw.max() >= n_dofs):
        raise ValueError(
            f"bcs.fixed_dofs indices must be in [0, {n_dofs}), "
            f"got [{fixed_raw.min()}, {fixed_raw.max()}]."
        )
    fixed_dofs = np.asarray(fixed_raw, dtype=np.int64)

    is_fixed = np.zeros(n_dofs, dtype=bool)
    is_fixed[fixed_dofs] = True
    if np.count_nonzero(is_fixed) != len(fixed_dofs):
        raise ValueError("bcs.fixed_dofs must contain unique DOF indices.")

    fixed_values = _validate_real_1d(
        bcs.fixed_values, "bcs.fixed_values", expected_len=len(fixed_dofs)
    )
    force = _validate_real_1d(bcs.force, "bcs.force", expected_len=n_dofs)
    return fixed_dofs, fixed_values, force, is_fixed


def _partition_dirichlet(
    K: sp.csr_matrix, bcs: BoundaryConditions
) -> tuple[sp.csr_matrix, FloatArray, IntArray, FloatArray]:
    """Partition K u = f into free (f) and prescribed (p) DOFs: K_ff u_f = f_f - K_fp u_p.

    Returns:
        K_ff: Symmetric CSR stiffness submatrix of shape (n_free, n_free) in N/m.
        rhs: Reduced RHS vector f_f - K_fp u_p of shape (n_free,) in N.
        free_dofs: Sorted 0-based free DOF indices of shape (n_free,).
        u_full: Global displacement vector of shape (n_dofs,) in m with prescribed
            DOFs populated and free DOFs initialized to zero.
    """
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError(f"K must be a square 2D sparse matrix, got shape {K.shape}")
    if not sp.issparse(K) or K.format not in ("csr", "csc"):
        K = sp.csr_matrix(K)

    n_dofs = K.shape[0]
    fixed_dofs, fixed_values, force, is_fixed = _validate_bcs(bcs, n_dofs)

    u_full = np.zeros(n_dofs, dtype=np.float64)
    u_full[fixed_dofs] = fixed_values
    free_dofs = np.flatnonzero(~is_fixed).astype(np.int64, copy=False)

    if len(free_dofs) == 0:
        empty_k = sp.csr_matrix((0, 0), dtype=np.float64)
        return empty_k, np.empty(0, dtype=np.float64), free_dofs, u_full

    if len(fixed_dofs) == 0:
        return K.tocsr(), force.copy(), free_dofs, u_full

    K_f = K[free_dofs, :]
    K_ff = K_f[:, free_dofs].tocsr()
    rhs = force[free_dofs]
    if np.any(fixed_values):
        rhs = rhs - (K_f[:, fixed_dofs] @ fixed_values)
        if not np.all(np.isfinite(rhs)):
            raise ValueError("Non-finite entry encountered in reduced RHS vector.")
    return K_ff, rhs, free_dofs, u_full


def solve_static(mesh: Mesh, material: Material, bcs: BoundaryConditions, *,
                 method: Literal["direct", "cg"] = "direct") -> Solution:
    """Assemble sparse K (vectorised tet4 stiffness, COO->CSR), eliminate Dirichlet DOFs,
    and solve the reduced linear system.

    Args:
        mesh: Volume tet4 mesh with nodes of shape (N, 3) in metres.
        material: Linear-elastic material in SI units.
        bcs: DOF-level fixed_dofs (F,), fixed_values (F,) in m, and force (3N,) in N.
        method: Linear solver ("direct" via SuperLU spsolve; "cg" reserved for task X5).

    Returns:
        Solution with displacement of shape (N, 3) in m and reactions placeholder of shape (N, 3) in N.
    """
    if method == "cg":
        raise NotImplementedError("CG solver (method='cg') is not implemented yet (task X5).")
    if method != "direct":
        raise ValueError(f"Unknown solver method {method!r}; expected 'direct' or 'cg'.")

    K = assemble_stiffness(mesh, material)
    K_ff, rhs, free_dofs, u_full = _partition_dirichlet(K, bcs)

    if len(free_dofs) > 0:
        u_free = np.asarray(
            spla.spsolve(K_ff, rhs, use_umfpack=False), dtype=np.float64
        ).reshape(-1)
        if not np.all(np.isfinite(u_free)):
            raise ValueError("Linear solve produced non-finite displacements.")
        u_full[free_dofs] = u_free

    n_nodes = mesh.n_nodes
    return Solution(
        displacement=u_full.reshape(n_nodes, 3),
        reactions=np.zeros((n_nodes, 3), dtype=np.float64),
    )
