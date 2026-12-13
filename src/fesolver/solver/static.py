"""Linear static solve K u = f. Owner: Xander.  Spec: spec/SPEC-solver.md"""
from __future__ import annotations

from collections.abc import Callable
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
# CG defaults and validation thresholds.
_DEFAULT_CG_RTOL = 1e-10
_CG_MAX_RTOL = 1e-6
_CG_MIN_DEFAULT_MAXITER = 1000
_CG_MAX_DEFAULT_MAXITER = 50_000
_CG_RBM_SV_RTOL = 1e-10
_CG_RESIDUAL_CHECK_FACTOR = 10.0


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


def _validate_cg_options(rtol: float, maxiter: int | None) -> tuple[float, int | None]:
    """Validate optional CG solver parameters against equilibrium tolerances."""
    if (
        isinstance(rtol, bool)
        or not isinstance(rtol, (int, float, np.integer, np.floating))
        or not np.isfinite(rtol)
        or rtol <= 0.0
        or rtol > _CG_MAX_RTOL
    ):
        raise ValueError(
            f"rtol must be a finite float in (0, {_CG_MAX_RTOL:.0e}] to satisfy "
            f"equilibrium tolerances, got {rtol!r}."
        )
    if maxiter is not None:
        if (
            isinstance(maxiter, bool)
            or not isinstance(maxiter, (int, np.integer))
            or int(maxiter) <= 0
        ):
            raise ValueError(f"maxiter must be a positive integer or None, got {maxiter!r}.")
        maxiter = int(maxiter)
    return float(rtol), maxiter


def _rbm_rank_is_full(nodes: FloatArray, fixed_dofs_local: IntArray) -> bool:
    """Return True if the 6 rigid-body modes have full rank on the given local fixed DOFs."""
    if len(fixed_dofs_local) < 6:
        return False
    fixed_nodes_local = np.unique(fixed_dofs_local // 3)
    if len(fixed_nodes_local) < 2:
        return False

    fixed_pts = np.asarray(nodes[fixed_nodes_local], dtype=np.float64)
    rel = fixed_pts - np.mean(fixed_pts, axis=0, keepdims=True)
    char_len = float(np.max(np.linalg.norm(rel, axis=1)))
    if not np.isfinite(char_len) or char_len <= 0.0:
        return False
    r = rel / char_len

    # Map global-within-subset node indices to compact index in fixed_nodes_local.
    compact_node = np.searchsorted(fixed_nodes_local, fixed_dofs_local // 3)
    axes = fixed_dofs_local % 3
    modes = np.zeros((len(fixed_nodes_local), 3, 6), dtype=np.float64)
    modes[:, 0, 0] = 1.0
    modes[:, 1, 1] = 1.0
    modes[:, 2, 2] = 1.0
    modes[:, 1, 3] = -r[:, 2]
    modes[:, 2, 3] = r[:, 1]
    modes[:, 0, 4] = r[:, 2]
    modes[:, 2, 4] = -r[:, 0]
    modes[:, 0, 5] = -r[:, 1]
    modes[:, 1, 5] = r[:, 0]

    r_fixed = modes[compact_node, axes, :]
    sv = np.linalg.svd(r_fixed, compute_uv=False)
    return bool(sv[0] > 0.0 and sv[-1] > _CG_RBM_SV_RTOL * sv[0])


def _check_pinched_face_components(
    mesh: Mesh, elems: IntArray, is_fixed: np.ndarray, n_nodal_elem_comps: int
) -> None:
    """Detect edge-hinge or vertex-ball-joint mechanisms when face connectivity splits a nodal component."""
    m = len(elems)
    faces = np.vstack(
        [elems[:, [0, 1, 2]], elems[:, [0, 1, 3]], elems[:, [0, 2, 3]], elems[:, [1, 2, 3]]]
    )
    faces.sort(axis=1)
    elem_ids = np.tile(np.arange(m, dtype=np.int64), 4)
    order = np.lexsort((faces[:, 2], faces[:, 1], faces[:, 0]))
    sf = faces[order]
    se = elem_ids[order]
    same = np.all(sf[1:] == sf[:-1], axis=1)
    e1 = se[:-1][same]
    e2 = se[1:][same]
    face_adj = sp.coo_matrix((np.ones(len(e1), dtype=np.int8), (e1, e2)), shape=(m, m))
    n_face_comps, fc_labels = sp.csgraph.connected_components(face_adj, directed=False)
    if n_face_comps <= n_nodal_elem_comps:
        return

    # At least one nodal component is pinched at a vertex or edge; verify each face-component
    # has >= 6 independent constraints from its own fixed DOFs plus nodes shared with other parts.
    fc_order = np.argsort(fc_labels, kind="mergesort")
    sorted_fc = fc_labels[fc_order]
    splits = np.flatnonzero(np.diff(sorted_fc)) + 1
    fc_groups = np.split(fc_order, splits)

    # Count how many distinct face-components touch each node.
    node_fc_count = np.zeros(mesh.n_nodes, dtype=np.int64)
    for fc_elems in fc_groups:
        fc_nodes = np.unique(elems[fc_elems].ravel())
        node_fc_count[fc_nodes] += 1
    shared_node_mask = node_fc_count > 1

    is_fixed_nodes = is_fixed.reshape(mesh.n_nodes, 3)
    for fc_elems in fc_groups:
        fc_nodes = np.unique(elems[fc_elems].ravel())
        fc_dofs_free = ~is_fixed_nodes[fc_nodes]
        if not np.any(fc_dofs_free):
            continue
        # Treat nodes shared with other face-components as constraining all 3 translations locally.
        constrained_mask = is_fixed_nodes[fc_nodes] | shared_node_mask[fc_nodes, None]
        local_fixed_dofs = np.flatnonzero(constrained_mask.ravel()).astype(np.int64, copy=False)
        if not _rbm_rank_is_full(mesh.nodes[fc_nodes], local_fixed_dofs):
            raise ValueError(
                "Stiffness matrix is singular or under-constrained: mesh contains a "
                "vertex-pinched or edge-hinge mechanism lacking 6 independent supports."
            )


def _check_rigid_body_constraints(
    mesh: Mesh, is_fixed: np.ndarray, free_dofs: IntArray
) -> None:
    """Reject under-constrained meshes by checking rank of rigid-body modes on fixed DOFs per component."""
    if len(free_dofs) == 0:
        return
    n_nodes = mesh.n_nodes
    elems = np.asarray(mesh.elements, dtype=np.int64)
    if len(elems) == 0:
        raise ValueError(
            "Stiffness matrix is singular: mesh has no elements and unconstrained "
            "free DOFs allow rigid-body motion."
        )

    # Build undirected nodal connectivity from each tet's 3 edges from vertex 0.
    src = np.repeat(elems[:, 0], 3)
    dst = elems[:, 1:4].ravel()
    adj = sp.coo_matrix(
        (np.ones(len(src), dtype=np.int8), (src, dst)),
        shape=(n_nodes, n_nodes),
    )
    _, labels = sp.csgraph.connected_components(adj, directed=False)

    # Group nodes by component in O(N log N) instead of scanning labels per component.
    node_order = np.argsort(labels, kind="mergesort")
    sorted_labels = labels[node_order]
    splits = np.flatnonzero(np.diff(sorted_labels)) + 1
    comp_groups = np.split(node_order, splits)
    comp_ids_sorted = sorted_labels[np.concatenate(([0], splits))]

    free_comp_ids = set(np.unique(labels[free_dofs // 3]).tolist())
    is_fixed_nodes = is_fixed.reshape(n_nodes, 3)

    for comp_id, comp_nodes in zip(comp_ids_sorted.tolist(), comp_groups, strict=True):
        if comp_id not in free_comp_ids:
            continue
        local_fixed_dofs = np.flatnonzero(is_fixed_nodes[comp_nodes].ravel()).astype(
            np.int64, copy=False
        )
        if not _rbm_rank_is_full(mesh.nodes[comp_nodes], local_fixed_dofs):
            raise ValueError(
                "Stiffness matrix is singular or under-constrained: supports leave an "
                "unconstrained rigid-body motion mode."
            )

    n_nodal_elem_comps = int(len(np.unique(labels[elems.ravel()])))
    _check_pinched_face_components(mesh, elems, is_fixed, n_nodal_elem_comps)


def _solve_cg(
    K_ff: sp.csr_matrix,
    rhs: FloatArray,
    *,
    rtol: float = _DEFAULT_CG_RTOL,
    maxiter: int | None = None,
    callback: Callable[[FloatArray], None] | None = None,
) -> FloatArray:
    """Solve K_ff u_f = rhs with scalar-normalized Jacobi-preconditioned Conjugate Gradient."""
    if K_ff.shape[0] == 0:
        return np.empty(0, dtype=np.float64)

    diag = np.asarray(K_ff.diagonal(), dtype=np.float64)
    if not np.all(np.isfinite(diag)) or np.any(diag <= 0.0):
        raise ValueError(
            "Stiffness matrix is singular: unconstrained or zero-stiffness free DOF "
            "detected (missing or insufficient supports allowing rigid-body motion)."
        )

    rhs_norm = float(np.linalg.norm(rhs))
    if not np.isfinite(rhs_norm):
        raise ValueError("RHS norm overflowed to non-finite values.")
    if rhs_norm == 0.0:
        return np.zeros(K_ff.shape[0], dtype=np.float64)

    k_scale = float(np.max(diag))
    if not np.isfinite(k_scale) or k_scale <= 0.0:
        raise ValueError("Stiffness diagonal scale is non-finite or non-positive.")
    scaled_diag = diag / k_scale
    if np.any(scaled_diag <= 0.0):
        raise ValueError(
            "Stiffness matrix is singular or severely scaled: diagonal entry underflowed."
        )
    inv_diag = 1.0 / scaled_diag
    if not np.all(np.isfinite(inv_diag)):
        raise ValueError("Jacobi preconditioner scaling overflowed to non-finite values.")

    K_scaled = sp.csr_matrix((K_ff.data / k_scale, K_ff.indices, K_ff.indptr), shape=K_ff.shape)
    b_unit = rhs / rhs_norm
    preconditioner = sp.diags(inv_diag, format="csr")

    effective_maxiter = (
        min(_CG_MAX_DEFAULT_MAXITER, max(_CG_MIN_DEFAULT_MAXITER, 2 * K_ff.shape[0]))
        if maxiter is None
        else maxiter
    )
    y, info = spla.cg(
        K_scaled,
        b_unit,
        rtol=rtol,
        atol=0.0,
        maxiter=effective_maxiter,
        M=preconditioner,
        callback=callback,
    )
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if info != 0:
        raise ValueError(
            f"Conjugate Gradient solver failed to converge within {effective_maxiter} "
            f"iterations (info={info}, rtol={rtol:.3e})."
        )

    u_free = (rhs_norm / k_scale) * y
    if not np.all(np.isfinite(u_free)):
        raise ValueError("Conjugate Gradient solver produced non-finite displacements.")

    res_norm = float(np.linalg.norm(K_ff @ u_free - rhs))
    if not np.isfinite(res_norm) or res_norm > max(_CG_RESIDUAL_CHECK_FACTOR * rtol, 1e-6) * rhs_norm:
        raise ValueError(
            "Conjugate Gradient solver failed residual verification "
            f"(||K_ff u_f - rhs||={res_norm:.3e}, ||rhs||={rhs_norm:.3e}); "
            "system may be singular or ill-conditioned."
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


def solve_static(
    mesh: Mesh,
    material: Material,
    bcs: BoundaryConditions,
    *,
    method: Literal["direct", "cg"] = "direct",
    rtol: float = _DEFAULT_CG_RTOL,
    maxiter: int | None = None,
) -> Solution:
    """Assemble sparse K (vectorised tet4 stiffness, COO->CSR), eliminate Dirichlet DOFs,
    solve the reduced linear system, and compute nodal reaction forces.

    Args:
        mesh: Volume tet4 mesh with nodes of shape (N, 3) in metres.
        material: Linear-elastic material in SI units.
        bcs: DOF-level fixed_dofs (F,), fixed_values (F,) in m, and force (3N,) in N.
        method: Linear solver ("direct" via Jacobi-equilibrated SuperLU splu, or
            "cg" via symmetric Jacobi-preconditioned Conjugate Gradient).
        rtol: Relative residual tolerance for `method="cg"` (default 1e-10).
        maxiter: Optional maximum iterations for `method="cg"`.

    Returns:
        Solution with displacement of shape (N, 3) in m and reactions of shape (N, 3) in N
        (strictly zero at all free DOFs).

    Raises:
        ValueError: If inputs are invalid, if the system is singular due to missing or
            insufficient supports allowing rigid-body motion, if CG fails to converge,
            or if global equilibrium fails.
    """
    if method not in ("direct", "cg"):
        raise ValueError(f"Unknown solver method {method!r}; expected 'direct' or 'cg'.")
    if method == "cg":
        cg_rtol, cg_maxiter = _validate_cg_options(rtol, maxiter)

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
        if method == "direct":
            u_full[free_dofs] = _solve_direct(K_ff, rhs)
        else:
            is_fixed = np.ones(n_dofs, dtype=bool)
            is_fixed[free_dofs] = False
            _check_rigid_body_constraints(mesh, is_fixed, free_dofs)
            u_full[free_dofs] = _solve_cg(
                K_ff, rhs, rtol=cg_rtol, maxiter=cg_maxiter
            )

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
