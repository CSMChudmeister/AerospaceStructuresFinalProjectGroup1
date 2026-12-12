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

# Thresholds for detecting singular systems (rigid-body modes) via Jacobi-equilibrated
# SuperLU factorization + inverse-iteration nullspace verification.
_SINGULAR_PIVOT_RTOL = 1e-10
_SINGULAR_NULL_RESIDUAL_RTOL = 1e-12
# Cancellation tolerance relative to sum(|K| @ |u|) for rigid-body-like prescribed shifts.
_EQUIL_KU_RTOL = 1e-11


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


def _has_near_null_mode(K_eq: sp.csc_matrix, lu: spla.SuperLU) -> bool:
    """Detect whether equilibrated K_eq has a rigid-body null vector via 2-step inverse iteration."""
    rng = np.random.default_rng(0)
    v = rng.standard_normal(K_eq.shape[0])
    for _ in range(2):
        v = np.asarray(lu.solve(v), dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(v)):
            return True
        norm_v = float(np.linalg.norm(v))
        if norm_v == 0.0:
            return True
        v = v / norm_v
    residual_norm = float(np.linalg.norm(K_eq @ v))
    return not np.isfinite(residual_norm) or residual_norm <= _SINGULAR_NULL_RESIDUAL_RTOL


def _solve_direct(K_ff: sp.csr_matrix, rhs: FloatArray) -> FloatArray:
    """Factorize and solve K_ff u_f = rhs with Jacobi-equilibrated SuperLU, rejecting singular systems."""
    if K_ff.shape[0] == 0:
        return np.empty(0, dtype=np.float64)

    diag = np.asarray(K_ff.diagonal(), dtype=np.float64)
    if not np.all(np.isfinite(diag)) or np.any(diag <= 0.0):
        raise ValueError(
            "Stiffness matrix is singular: unconstrained or zero-stiffness free DOF "
            "detected (missing or insufficient supports allowing rigid-body motion)."
        )

    inv_sqrt = 1.0 / np.sqrt(diag)
    if not np.all(np.isfinite(inv_sqrt)):
        raise ValueError("Stiffness diagonal scaling overflowed to non-finite values.")
    D = sp.diags(inv_sqrt)
    K_eq = (D @ K_ff @ D).tocsc()

    try:
        lu = spla.splu(K_eq)
    except RuntimeError as exc:
        if "singular" in str(exc).lower():
            raise ValueError(
                "Stiffness matrix is singular (missing or insufficient supports allowing "
                "rigid-body motion)."
            ) from exc
        raise

    u_diag = np.abs(lu.U.diagonal())
    max_pivot = float(np.max(u_diag))
    min_pivot = float(np.min(u_diag))
    if not np.isfinite(max_pivot) or not np.isfinite(min_pivot):
        raise ValueError("SuperLU factorization produced non-finite diagonal pivots.")
    if max_pivot == 0.0 or (
        min_pivot <= _SINGULAR_PIVOT_RTOL * max_pivot and _has_near_null_mode(K_eq, lu)
    ):
        raise ValueError(
            "Stiffness matrix is singular or nearly singular: missing or insufficient "
            "supports allow rigid-body motion."
        )

    y = np.asarray(lu.solve(inv_sqrt * rhs), dtype=np.float64).reshape(-1)
    u_free = inv_sqrt * y
    if not np.all(np.isfinite(u_free)):
        raise ValueError(
            "Linear solve produced non-finite displacements (overflow from extreme "
            "loads/stiffness or singular system)."
        )
    return u_free


def _verify_global_equilibrium(
    nodes: FloatArray,
    reactions: FloatArray,
    force: FloatArray,
    *,
    ku_abs_sum: float = 0.0,
    rtol: float = 1e-6,
) -> None:
    """Verify global force and moment equilibrium: sum(R + f) == 0 and sum(r x (R + f)) == 0."""
    if len(nodes) == 0:
        return
    if not np.isfinite(ku_abs_sum):
        raise ValueError("Global equilibrium scale calculation produced non-finite values.")

    nodes_f64 = np.asarray(nodes, dtype=np.float64)
    residual = reactions + force
    if not np.all(np.isfinite(residual)):
        raise ValueError("Global equilibrium residual produced non-finite values.")

    force_scale = float(np.sum(np.abs(reactions)) + np.sum(np.abs(force)))
    if not np.isfinite(force_scale):
        raise ValueError("Global equilibrium force scale overflowed to non-finite values.")

    force_tol = rtol * force_scale + _EQUIL_KU_RTOL * ku_abs_sum
    if not np.isfinite(force_tol):
        raise ValueError("Global equilibrium force tolerance overflowed to non-finite values.")
    if force_tol == 0.0:
        return

    net_force = np.sum(residual, axis=0)
    net_force_norm = float(np.linalg.norm(net_force))
    if not np.isfinite(net_force_norm) or net_force_norm > force_tol:
        raise ValueError(
            "Global force equilibrium check failed after solve "
            f"(||sum(R + f)||={net_force_norm:.3e}, tol={force_tol:.3e})."
        )

    lever = nodes_f64 - np.mean(nodes_f64, axis=0, keepdims=True)
    max_lever = float(np.max(np.linalg.norm(lever, axis=1)))
    moment_tol = max_lever * force_tol
    if not np.isfinite(max_lever) or not np.isfinite(moment_tol):
        raise ValueError("Global equilibrium moment tolerance overflowed to non-finite values.")
    if moment_tol > 0.0:
        net_moment = np.sum(np.cross(lever, residual), axis=0)
        net_moment_norm = float(np.linalg.norm(net_moment))
        if not np.isfinite(net_moment_norm) or net_moment_norm > moment_tol:
            raise ValueError(
                "Global moment equilibrium check failed after solve "
                f"(||sum(r x (R + f))||={net_moment_norm:.3e}, tol={moment_tol:.3e})."
            )


def solve_static(mesh: Mesh, material: Material, bcs: BoundaryConditions, *,
                 method: Literal["direct", "cg"] = "direct") -> Solution:
    """Assemble sparse K (vectorised tet4 stiffness, COO->CSR), eliminate Dirichlet DOFs,
    solve the reduced linear system, and compute nodal reaction forces.

    Args:
        mesh: Volume tet4 mesh with nodes of shape (N, 3) in metres.
        material: Linear-elastic material in SI units.
        bcs: DOF-level fixed_dofs (F,), fixed_values (F,) in m, and force (3N,) in N.
        method: Linear solver ("direct" via SuperLU splu; "cg" reserved for task X5).

    Returns:
        Solution with displacement of shape (N, 3) in m and reactions of shape (N, 3) in N
        (strictly zero at all free DOFs).

    Raises:
        ValueError: If inputs are invalid, if the system is singular due to missing or
            insufficient supports allowing rigid-body motion, or if global equilibrium fails.
        NotImplementedError: If `method='cg'` (task X5).
    """
    if method == "cg":
        raise NotImplementedError("CG solver (method='cg') is not implemented yet (task X5).")
    if method != "direct":
        raise ValueError(f"Unknown solver method {method!r}; expected 'direct' or 'cg'.")

    K = assemble_stiffness(mesh, material)
    K_ff, rhs, free_dofs, u_full = _partition_dirichlet(K, bcs)

    n_dofs = K.shape[0]
    n_fixed = n_dofs - len(free_dofs)
    force = np.asarray(bcs.force, dtype=np.float64)

    if len(free_dofs) > 0:
        if mesh.n_elements == 0:
            raise ValueError(
                "Stiffness matrix is singular: mesh has no elements and unconstrained "
                "free DOFs allow rigid-body motion."
            )
        if n_fixed < 6:
            raise ValueError(
                f"Stiffness matrix is singular due to missing or insufficient supports: "
                f"{n_fixed} fixed DOF(s) cannot restrain all 6 rigid-body motion modes in 3D."
            )
        u_full[free_dofs] = _solve_direct(K_ff, rhs)

    n_nodes = mesh.n_nodes
    ku = K @ u_full
    if not np.all(np.isfinite(ku)):
        raise ValueError("Stiffness-displacement product produced non-finite values.")

    K_abs = sp.csr_matrix((np.abs(K.data), K.indices, K.indptr), shape=K.shape)
    ku_abs_vec = K_abs @ np.abs(u_full)
    ku_abs_sum = float(np.sum(ku_abs_vec))
    if not np.all(np.isfinite(ku_abs_vec)) or not np.isfinite(ku_abs_sum):
        raise ValueError("Stiffness-displacement magnitude bound overflowed to non-finite values.")

    r_full = ku - force
    if not np.all(np.isfinite(r_full)):
        raise ValueError("Reaction force calculation produced non-finite values.")

    if len(free_dofs) > 0:
        free_res_norm = float(np.linalg.norm(r_full[free_dofs]))
        free_scale = float(
            np.linalg.norm(ku_abs_vec[free_dofs]) + np.linalg.norm(force[free_dofs])
        )
        if not np.isfinite(free_res_norm) or not np.isfinite(free_scale):
            raise ValueError("Free-DOF equilibrium residual overflowed to non-finite values.")
        if free_scale > 0.0 and free_res_norm > 1e-6 * free_scale:
            raise ValueError(
                "Linear solve failed free-DOF equilibrium check "
                f"(||K_ff u_f - rhs||={free_res_norm:.3e}, scale={free_scale:.3e})."
            )

    r_full[free_dofs] = 0.0

    displacement = u_full.reshape(n_nodes, 3)
    reactions = r_full.reshape(n_nodes, 3)
    _verify_global_equilibrium(
        mesh.nodes, reactions, force.reshape(n_nodes, 3), ku_abs_sum=ku_abs_sum
    )

    return Solution(
        displacement=displacement,
        reactions=reactions,
    )
