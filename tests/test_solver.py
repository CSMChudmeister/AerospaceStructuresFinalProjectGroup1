"""Unit tests for the solver module (X1: tet4, X2: assembly, X3: Dirichlet + direct solve, X4: reactions + singularity, X5: CG + preconditioner)."""
import dataclasses

import numpy as np
import pytest
import scipy.sparse as sp

from fesolver.core.mesh_utils import tet_volumes, tri_areas_normals
from fesolver.core.types import BoundaryConditions, Material, Mesh, Solution, dofs_of
from fesolver.solver.assembly import assemble_stiffness
from fesolver.solver.static import solve_static
from fesolver.solver.tet4 import tet4_stiffness, tet4_volumes_and_B
from fesolver.testing import make_box_mesh


def _unit_tet() -> tuple[np.ndarray, np.ndarray]:
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    elements = np.array([[0, 1, 2, 3]], dtype=np.int64)
    return nodes, elements


def _steel() -> Material:
    return Material(name="Steel", youngs_modulus=200e9, poissons_ratio=0.3, density=7850.0)


def test_unit_tet_hand_calc_volume_B_and_Ke():
    nodes, elements = _unit_tet()
    mat = _steel()

    volumes, B = tet4_volumes_and_B(nodes, elements)
    Ke = tet4_stiffness(nodes, elements, mat)

    # 1. Volume = 1/6 m^3
    assert volumes.shape == (1,)
    assert volumes[0] == pytest.approx(1.0 / 6.0, rel=1e-12)

    # 2. Analytical B matrix (Voigt [xx, yy, zz, xy, yz, zx], interleaved DOFs)
    expected_B = np.array(
        [
            [-1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            [-1, -1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0],
            [0, -1, -1, 0, 0, 0, 0, 0, 1, 0, 1, 0],
            [-1, 0, -1, 0, 0, 1, 0, 0, 0, 1, 0, 0],
        ],
        dtype=np.float64,
    )
    assert B.shape == (1, 6, 12)
    np.testing.assert_allclose(B[0], expected_B, atol=1e-14)

    # 3. Analytical Ke = V * B^T D B expressed directly in Lame parameters (lam, mu)
    e, nu = mat.youngs_modulus, mat.poissons_ratio
    lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = e / (2.0 * (1.0 + nu))

    k00 = np.array(
        [
            [lam + 4 * mu, lam + mu, lam + mu],
            [lam + mu, lam + 4 * mu, lam + mu],
            [lam + mu, lam + mu, lam + 4 * mu],
        ]
    )
    k11 = np.diag([lam + 2 * mu, mu, mu])
    k22 = np.diag([mu, lam + 2 * mu, mu])
    k33 = np.diag([mu, mu, lam + 2 * mu])
    k01 = np.array([[-(lam + 2 * mu), -mu, -mu], [-lam, -mu, 0.0], [-lam, 0.0, -mu]])
    k02 = np.array([[-mu, -lam, 0.0], [-mu, -(lam + 2 * mu), -mu], [0.0, -lam, -mu]])
    k03 = np.array([[-mu, 0.0, -lam], [0.0, -mu, -lam], [-mu, -mu, -(lam + 2 * mu)]])
    k12 = np.array([[0.0, lam, 0.0], [mu, 0.0, 0.0], [0.0, 0.0, 0.0]])
    k13 = np.array([[0.0, 0.0, lam], [0.0, 0.0, 0.0], [mu, 0.0, 0.0]])
    k23 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, lam], [0.0, mu, 0.0]])

    expected_Ke = (1.0 / 6.0) * np.block(
        [
            [k00, k01, k02, k03],
            [k01.T, k11, k12, k13],
            [k02.T, k12.T, k22, k23],
            [k03.T, k13.T, k23.T, k33],
        ]
    )
    assert Ke.shape == (1, 12, 12)
    np.testing.assert_allclose(Ke[0], expected_Ke, rtol=1e-12, atol=1e-6)


def test_stiffness_is_symmetric():
    mat = _steel()
    mesh = make_box_mesh(nx=2, ny=2, nz=2, lx=0.4, ly=0.2, lz=0.1)
    # Translate away from origin to ensure translation invariance
    nodes = mesh.nodes + np.array([1.5, -2.0, 3.25])
    Ke = tet4_stiffness(nodes, mesh.elements, mat)

    assert Ke.shape == (mesh.n_elements, 12, 12)
    np.testing.assert_array_equal(Ke, Ke.swapaxes(1, 2))


def test_stiffness_has_six_zero_and_six_positive_eigenvalues():
    mat = _steel()
    nodes, elements = _unit_tet()
    Ke = tet4_stiffness(nodes, elements, mat)

    evals = np.linalg.eigvalsh(Ke[0])
    scale = evals[-1]
    assert scale > 0.0
    # 6 rigid-body modes -> 0 eigenvalues
    np.testing.assert_allclose(evals[:6], 0.0, atol=1e-12 * scale)
    # 6 deformational modes -> strictly positive eigenvalues
    assert np.all(evals[6:] > 1e-3 * scale)


def test_rigid_body_modes_produce_zero_strain_and_zero_nodal_forces():
    mat = _steel()
    mesh = make_box_mesh(nx=1, ny=1, nz=1, lx=0.5, ly=0.3, lz=0.2)
    nodes = mesh.nodes + np.array([0.7, -1.1, 2.3])
    _, B = tet4_volumes_and_B(nodes, mesh.elements)
    Ke = tet4_stiffness(nodes, mesh.elements, mat)

    el_coords = nodes[mesh.elements]  # (M, 4, 3)
    # 3 translations + 3 infinitesimal rotations u = omega x r
    modes = []
    for axis in range(3):
        t = np.zeros((mesh.n_elements, 4, 3))
        t[:, :, axis] = 1.0
        modes.append(t.reshape(-1, 12))

        omega = np.zeros(3)
        omega[axis] = 1.0
        rot = np.cross(omega, el_coords)
        modes.append(rot.reshape(-1, 12))

    for u_rbm in modes:
        eps = np.einsum("eik,ek->ei", B, u_rbm)
        f_int = np.einsum("eij,ej->ei", Ke, u_rbm)
        np.testing.assert_allclose(eps, 0.0, atol=1e-13)
        np.testing.assert_allclose(f_int, 0.0, atol=1e-12 * np.max(np.abs(Ke)))


def test_B_recovers_exact_constant_engineering_strains():
    # Verify Voigt order [xx, yy, zz, xy, yz, zx] on an arbitrary skewed tet
    nodes = np.array(
        [
            [0.1, 0.2, -0.3],
            [1.4, 0.3, 0.1],
            [0.2, 1.1, 0.4],
            [0.5, 0.6, 1.7],
        ],
        dtype=np.float64,
    )
    elements = np.array([[0, 1, 2, 3]], dtype=np.int64)
    _, B = tet4_volumes_and_B(nodes, elements)

    # Linear displacement field u(x) = G @ x -> grad(u) = G
    grad_u = np.array(
        [
            [0.01, 0.02, -0.03],
            [0.04, -0.05, 0.06],
            [-0.07, 0.08, 0.09],
        ]
    )
    u_nodes = (nodes @ grad_u.T).reshape(12)
    eps = B[0] @ u_nodes

    expected_eps = np.array(
        [
            grad_u[0, 0],                   # xx
            grad_u[1, 1],                   # yy
            grad_u[2, 2],                   # zz
            grad_u[0, 1] + grad_u[1, 0],    # gamma_xy
            grad_u[1, 2] + grad_u[2, 1],    # gamma_yz
            grad_u[2, 0] + grad_u[0, 2],    # gamma_zx
        ]
    )
    np.testing.assert_allclose(eps, expected_eps, atol=1e-14)


def test_vectorized_multi_element_matches_core_volumes_and_single_element():
    mat = _steel()
    mesh = make_box_mesh(nx=2, ny=2, nz=1, lx=1.0, ly=0.5, lz=0.25)
    volumes, B = tet4_volumes_and_B(mesh.nodes, mesh.elements)
    Ke = tet4_stiffness(mesh.nodes, mesh.elements, mat)

    np.testing.assert_allclose(volumes, tet_volumes(mesh.nodes, mesh.elements), rtol=1e-14)
    for idx in range(mesh.n_elements):
        v_one, b_one = tet4_volumes_and_B(mesh.nodes, mesh.elements[idx : idx + 1])
        ke_one = tet4_stiffness(mesh.nodes, mesh.elements[idx : idx + 1], mat)
        np.testing.assert_allclose(volumes[idx], v_one[0], rtol=1e-14)
        np.testing.assert_allclose(B[idx], b_one[0], rtol=1e-14)
        np.testing.assert_allclose(Ke[idx], ke_one[0], rtol=1e-14)


def test_non_positive_volume_raises_value_error():
    mat = _steel()
    nodes, elements = _unit_tet()
    inverted = elements[:, [0, 2, 1, 3]]
    with pytest.raises(ValueError, match="positive"):
        tet4_volumes_and_B(nodes, inverted)
    with pytest.raises(ValueError, match="positive"):
        tet4_stiffness(nodes, inverted, mat)

    # Degenerate coplanar tet (volume == 0)
    coplanar_nodes = nodes.copy()
    coplanar_nodes[3] = [0.25, 0.25, 0.0]
    mesh = Mesh(coplanar_nodes, elements, np.zeros((0, 3), dtype=np.int64))
    with pytest.raises(ValueError, match="positive"):
        tet4_volumes_and_B(mesh.nodes, mesh.elements)
    with pytest.raises(ValueError, match="positive"):
        tet4_stiffness(mesh.nodes, mesh.elements, mat)


def test_rotated_translated_coplanar_tet_raises_value_error():
    p0 = np.array([1.0, 0.0, 0.0])
    p1 = np.array([0.0, 1.0, 0.0])
    p2 = np.array([0.0, 0.0, 1.0])
    p3 = 0.2 * p0 + 0.3 * p1 + 0.5 * p2
    nodes = np.vstack([p0, p1, p2, p3]) + np.array([1.3, 2.7, -4.1])
    elements = np.array([[0, 1, 2, 3]], dtype=np.int64)
    with pytest.raises(ValueError):
        tet4_volumes_and_B(nodes, elements)


def test_millimeter_scale_tet_is_accepted():
    mat = _steel()
    nodes, elements = _unit_tet()
    mm_nodes = nodes * 1e-3
    volumes, B = tet4_volumes_and_B(mm_nodes, elements)
    Ke = tet4_stiffness(mm_nodes, elements, mat)

    assert volumes[0] == pytest.approx((1e-3) ** 3 / 6.0, rel=1e-12)
    assert np.all(np.isfinite(B))
    assert np.all(np.isfinite(Ke))
    np.testing.assert_array_equal(Ke, Ke.swapaxes(1, 2))


def test_empty_elements_returns_empty_arrays_and_still_validates():
    mat = _steel()
    nodes, _ = _unit_tet()
    empty_elems = np.empty((0, 4), dtype=np.int64)

    volumes, B = tet4_volumes_and_B(nodes, empty_elems)
    Ke = tet4_stiffness(nodes, empty_elems, mat)
    assert volumes.shape == (0,)
    assert B.shape == (0, 6, 12)
    assert Ke.shape == (0, 12, 12)

    bad_nodes = nodes.copy()
    bad_nodes[0, 0] = np.nan
    with pytest.raises(ValueError):
        tet4_volumes_and_B(bad_nodes, empty_elems)

    bad_mat = Material(name="Bad", youngs_modulus=float("nan"), poissons_ratio=0.3, density=1000.0)
    with pytest.raises(ValueError):
        tet4_stiffness(nodes, empty_elems, bad_mat)


def test_invalid_shapes_dtypes_and_indices_raise_value_error():
    mat = _steel()
    nodes, elements = _unit_tet()

    # Bad shapes
    with pytest.raises(ValueError):
        tet4_volumes_and_B(np.zeros((4, 2)), elements)
    with pytest.raises(ValueError):
        tet4_volumes_and_B(nodes, np.zeros((1, 3), dtype=np.int64))

    # Non-integer element indices
    with pytest.raises(ValueError):
        tet4_volumes_and_B(nodes, np.array([[0.0, 1.0, 2.0, 3.0]]))
    with pytest.raises(ValueError):
        tet4_volumes_and_B(nodes, np.array([[False, True, True, True]]))

    # Non-real node coordinates
    with pytest.raises(ValueError):
        tet4_volumes_and_B(nodes + 0j, elements)
    with pytest.raises(ValueError):
        tet4_volumes_and_B(nodes.astype(bool), elements)

    # Out-of-range and negative element indices
    with pytest.raises(ValueError):
        tet4_volumes_and_B(nodes, np.array([[0, 1, 2, 4]], dtype=np.int64))
    with pytest.raises(ValueError):
        tet4_volumes_and_B(nodes, np.array([[-1, 1, 2, 3]], dtype=np.int64))
    with pytest.raises(ValueError):
        tet4_stiffness(nodes, np.array([[0, 1, 2, 9]], dtype=np.int64), mat)


def test_nan_and_inf_inputs_raise_value_error():
    nodes, elements = _unit_tet()

    for bad_val in (np.nan, np.inf, -np.inf):
        bad_nodes = nodes.copy()
        bad_nodes[2, 1] = bad_val
        with pytest.raises(ValueError):
            tet4_volumes_and_B(bad_nodes, elements)

    for bad_E in (np.nan, np.inf):
        bad_mat = Material(name="Bad", youngs_modulus=bad_E, poissons_ratio=0.3, density=1000.0)
        with pytest.raises(ValueError):
            tet4_stiffness(nodes, elements, bad_mat)


def test_tiny_subnormal_volume_uses_direct_division_without_nan():
    mat = _steel()
    nodes, elements = _unit_tet()
    tiny_nodes = nodes * 1e-103  # 6*V = 1e-309 -> 1/6V overflows, direct division stays finite
    volumes, B = tet4_volumes_and_B(tiny_nodes, elements)
    Ke = tet4_stiffness(tiny_nodes, elements, mat)

    assert volumes[0] > 0.0
    assert np.all(np.isfinite(B))
    assert np.all(np.isfinite(Ke))


def test_nearly_coplanar_sliver_raises_scale_relative_error():
    nodes, elements = _unit_tet()
    sliver_nodes = nodes.copy()
    sliver_nodes[3, 2] = 1e-15  # positive volume 1/6 * 1e-15, but aspect ratio 1e15:1
    with pytest.raises(ValueError, match="degenerate|coplanar|volume"):
        tet4_volumes_and_B(sliver_nodes, elements)


# ----------------------------------------------------------------------------- X2: COO -> CSR assembly
def _two_element_mesh() -> Mesh:
    # Two right-handed tets sharing face (1, 2, 3), with non-sorted node ordering in element 1
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    elements = np.array([[0, 1, 2, 3], [4, 1, 3, 2]], dtype=np.int64)
    return Mesh.from_tets(nodes, elements)


def test_assemble_stiffness_matches_dense_two_element_mesh():
    mat = _steel()
    mesh = _two_element_mesh()

    K = assemble_stiffness(mesh, mat)

    assert isinstance(K, sp.csr_matrix)
    assert K.shape == (3 * mesh.n_nodes, 3 * mesh.n_nodes)
    assert K.dtype == np.float64
    assert K.has_canonical_format
    assert K.has_sorted_indices

    Ke = tet4_stiffness(mesh.nodes, mesh.elements, mat)
    K_dense = np.zeros((3 * mesh.n_nodes, 3 * mesh.n_nodes), dtype=np.float64)
    for elem_idx, elem in enumerate(mesh.elements):
        dofs = dofs_of(elem)
        K_dense[np.ix_(dofs, dofs)] += Ke[elem_idx]

    np.testing.assert_allclose(K.toarray(), K_dense, rtol=1e-14, atol=1e-13 * np.max(np.abs(K_dense)))


def test_assemble_stiffness_is_exact_symmetric():
    mat = _steel()
    mesh = make_box_mesh(nx=2, ny=2, nz=2, lx=0.4, ly=0.2, lz=0.1)
    shifted = dataclasses.replace(mesh, nodes=mesh.nodes + np.array([1.5, -2.0, 3.25]))

    K = assemble_stiffness(shifted, mat)

    assert isinstance(K, sp.csr_matrix)
    assert (K - K.T).nnz == 0
    K_arr = K.toarray()
    np.testing.assert_array_equal(K_arr, K_arr.T)


def test_assemble_stiffness_has_six_zero_eigenvalues_before_bcs():
    mat = _steel()
    for mesh in (
        _two_element_mesh(),
        make_box_mesh(nx=1, ny=1, nz=1, lx=0.5, ly=0.3, lz=0.2),
    ):
        shifted = dataclasses.replace(mesh, nodes=mesh.nodes + np.array([0.7, -1.1, 2.3]))
        K = assemble_stiffness(shifted, mat)

        evals = np.linalg.eigvalsh(K.toarray())
        scale = evals[-1]
        assert scale > 0.0
        np.testing.assert_allclose(evals[:6], 0.0, atol=1e-12 * scale)
        assert np.all(evals[6:] > 1e-6 * scale)

        # Verify all 6 global rigid-body modes satisfy K @ u_rbm == 0
        n_nodes = shifted.n_nodes
        for axis in range(3):
            u_trans = np.zeros((n_nodes, 3), dtype=np.float64)
            u_trans[:, axis] = 1.0
            np.testing.assert_allclose(K @ u_trans.ravel(), 0.0, atol=1e-12 * scale)

            omega = np.zeros(3, dtype=np.float64)
            omega[axis] = 1.0
            u_rot = np.cross(omega, shifted.nodes)
            np.testing.assert_allclose(K @ u_rot.ravel(), 0.0, atol=1e-12 * scale)


def test_assemble_stiffness_handles_empty_mesh_and_orphan_nodes():
    mat = _steel()

    # Empty elements with existing nodes (M == 0, N == 4)
    nodes, _ = _unit_tet()
    empty_elems_mesh = Mesh(
        nodes=nodes,
        elements=np.empty((0, 4), dtype=np.int64),
        surface_tris=np.empty((0, 3), dtype=np.int64),
    )
    K_empty_elems = assemble_stiffness(empty_elems_mesh, mat)
    assert isinstance(K_empty_elems, sp.csr_matrix)
    assert K_empty_elems.shape == (12, 12)
    assert K_empty_elems.dtype == np.float64
    assert K_empty_elems.nnz == 0

    # Completely empty mesh (M == 0, N == 0)
    zero_mesh = Mesh(
        nodes=np.empty((0, 3), dtype=np.float64),
        elements=np.empty((0, 4), dtype=np.int64),
        surface_tris=np.empty((0, 3), dtype=np.int64),
    )
    K_zero = assemble_stiffness(zero_mesh, mat)
    assert isinstance(K_zero, sp.csr_matrix)
    assert K_zero.shape == (0, 0)
    assert K_zero.dtype == np.float64
    assert K_zero.nnz == 0

    # Orphan node (N == 5, M == 1)
    orphan_nodes = np.vstack([nodes, [5.0, 5.0, 5.0]])
    orphan_mesh = Mesh.from_tets(orphan_nodes, np.array([[0, 1, 2, 3]], dtype=np.int64))
    K_orphan = assemble_stiffness(orphan_mesh, mat)
    assert K_orphan.shape == (15, 15)
    assert np.all(K_orphan[12:, :].toarray() == 0.0)
    assert np.all(K_orphan[:, 12:].toarray() == 0.0)


def test_assemble_stiffness_validates_element_type_and_inputs():
    mat = _steel()
    nodes, elements = _unit_tet()
    mesh = Mesh.from_tets(nodes, elements)

    bad_type_mesh = dataclasses.replace(mesh, element_type="tet10")
    with pytest.raises(ValueError, match="tet4"):
        assemble_stiffness(bad_type_mesh, mat)

    bad_nodes = nodes.copy()
    bad_nodes[0, 0] = np.nan
    empty_bad_mesh = Mesh(
        nodes=bad_nodes,
        elements=np.empty((0, 4), dtype=np.int64),
        surface_tris=np.empty((0, 3), dtype=np.int64),
    )
    with pytest.raises(ValueError):
        assemble_stiffness(empty_bad_mesh, mat)


def test_assemble_stiffness_accepts_int32_connectivity():
    mat = _steel()
    mesh = _two_element_mesh()
    mesh_i32 = dataclasses.replace(mesh, elements=mesh.elements.astype(np.int32))
    np.testing.assert_array_equal(
        assemble_stiffness(mesh_i32, mat).toarray(),
        assemble_stiffness(mesh, mat).toarray(),
    )


# ----------------------------------------------------------------------------- X3: Dirichlet + direct solve
def _consistent_face_traction_force(
    mesh: Mesh, tri_mask: np.ndarray, traction: np.ndarray
) -> np.ndarray:
    """Distribute constant surface traction (3,) evenly to each triangle's 3 vertices."""
    selected_tris = mesh.surface_tris[tri_mask]
    areas, _ = tri_areas_normals(mesh.nodes, selected_tris)
    tri_forces = areas[:, None] * traction[None, :] / 3.0  # (T_sel, 3)
    f = np.zeros((mesh.n_nodes, 3), dtype=np.float64)
    for local_v in range(3):
        np.add.at(f, selected_tris[:, local_v], tri_forces)
    return f.ravel()


def test_patch_test_3d_linear_displacement_field():
    mat = _steel()
    lx, ly, lz = 1.2, 0.8, 0.6
    mesh = make_box_mesh(nx=3, ny=3, nz=3, lx=lx, ly=ly, lz=lz)

    # Identify boundary vs strictly interior nodes
    boundary_nodes = np.unique(mesh.surface_tris.ravel())
    is_boundary = np.zeros(mesh.n_nodes, dtype=bool)
    is_boundary[boundary_nodes] = True
    interior_nodes = np.flatnonzero(~is_boundary)
    assert len(interior_nodes) == 8  # (3-1)^3 interior nodes

    # General 3D affine displacement field u(x) = u0 + G @ x
    u0 = np.array([2.0e-3, -1.0e-3, 3.0e-3], dtype=np.float64)
    grad_u = np.array(
        [
            [1.0e-3, 2.0e-3, -1.0e-3],
            [-1.5e-3, 0.5e-3, 2.5e-3],
            [2.0e-3, -2.0e-3, -0.8e-3],
        ],
        dtype=np.float64,
    )
    u_exact = u0[None, :] + mesh.nodes @ grad_u.T  # (N, 3)

    fixed_dofs = dofs_of(boundary_nodes)
    fixed_values = u_exact[boundary_nodes].ravel()
    force = np.zeros(3 * mesh.n_nodes, dtype=np.float64)
    bcs = BoundaryConditions(fixed_dofs=fixed_dofs, fixed_values=fixed_values, force=force)

    sol = solve_static(mesh, mat, bcs)

    assert isinstance(sol, Solution)
    assert sol.displacement.shape == (mesh.n_nodes, 3)
    assert sol.displacement.dtype == np.float64
    assert sol.reactions.shape == (mesh.n_nodes, 3)

    np.testing.assert_allclose(sol.displacement[boundary_nodes], u_exact[boundary_nodes], atol=1e-15)
    np.testing.assert_allclose(sol.displacement[interior_nodes], u_exact[interior_nodes], atol=1e-8)
    np.testing.assert_allclose(sol.displacement, u_exact, atol=1e-12)


def test_uniaxial_tension_matches_analytical_displacement_with_poisson_effect():
    mat = _steel()
    lx, ly, lz = 1.0, 0.2, 0.1
    mesh = make_box_mesh(nx=4, ny=2, nz=2, lx=lx, ly=ly, lz=lz)

    # Minimal statically-determinate roller supports on x=0 allowing free Poisson contraction
    x0_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0))
    origin_node = int(
        np.flatnonzero(np.all(np.isclose(mesh.nodes, [0.0, 0.0, 0.0]), axis=1))[0]
    )
    y_edge_node = int(
        np.flatnonzero(np.all(np.isclose(mesh.nodes, [0.0, ly, 0.0]), axis=1))[0]
    )
    fixed_dofs = np.unique(
        np.concatenate(
            [
                3 * x0_nodes + 0,
                np.array([3 * origin_node + 1, 3 * origin_node + 2, 3 * y_edge_node + 2]),
            ]
        )
    )
    fixed_values = np.zeros(len(fixed_dofs), dtype=np.float64)

    sigma_0 = 100.0e6  # 100 MPa uniform axial traction on x = lx
    tri_centers = mesh.nodes[mesh.surface_tris].mean(axis=1)
    x_max_tris = np.isclose(tri_centers[:, 0], lx)
    force = _consistent_face_traction_force(mesh, x_max_tris, np.array([sigma_0, 0.0, 0.0]))

    bcs = BoundaryConditions(fixed_dofs=fixed_dofs, fixed_values=fixed_values, force=force)
    sol = solve_static(mesh, mat, bcs)

    eps_xx = sigma_0 / mat.youngs_modulus
    eps_lat = -mat.poissons_ratio * eps_xx
    expected_u = np.column_stack(
        [
            eps_xx * mesh.nodes[:, 0],
            eps_lat * mesh.nodes[:, 1],
            eps_lat * mesh.nodes[:, 2],
        ]
    )
    np.testing.assert_allclose(sol.displacement, expected_u, rtol=1e-10, atol=1e-14)


def test_pure_shear_matches_analytical_displacement():
    mat = _steel()
    lx, ly, lz = 0.6, 0.4, 0.2
    mesh = make_box_mesh(nx=3, ny=2, nz=2, lx=lx, ly=ly, lz=lz)

    # Minimal 6-DOF support compatible with u_x = gamma_0 * y, u_y = 0, u_z = 0
    n_000 = int(np.flatnonzero(np.all(np.isclose(mesh.nodes, [0.0, 0.0, 0.0]), axis=1))[0])
    n_x00 = int(np.flatnonzero(np.all(np.isclose(mesh.nodes, [lx, 0.0, 0.0]), axis=1))[0])
    n_00z = int(np.flatnonzero(np.all(np.isclose(mesh.nodes, [0.0, 0.0, lz]), axis=1))[0])
    fixed_dofs = np.array(
        [
            3 * n_000 + 0,
            3 * n_000 + 1,
            3 * n_000 + 2,
            3 * n_x00 + 1,
            3 * n_x00 + 2,
            3 * n_00z + 1,
        ],
        dtype=np.int64,
    )
    fixed_values = np.zeros(len(fixed_dofs), dtype=np.float64)

    gamma_0 = 1.0e-3
    shear_modulus = mat.youngs_modulus / (2.0 * (1.0 + mat.poissons_ratio))
    tau_0 = shear_modulus * gamma_0

    tri_centers = mesh.nodes[mesh.surface_tris].mean(axis=1)
    force = (
        _consistent_face_traction_force(
            mesh, np.isclose(tri_centers[:, 0], 0.0), np.array([0.0, -tau_0, 0.0])
        )
        + _consistent_face_traction_force(
            mesh, np.isclose(tri_centers[:, 0], lx), np.array([0.0, tau_0, 0.0])
        )
        + _consistent_face_traction_force(
            mesh, np.isclose(tri_centers[:, 1], 0.0), np.array([-tau_0, 0.0, 0.0])
        )
        + _consistent_face_traction_force(
            mesh, np.isclose(tri_centers[:, 1], ly), np.array([tau_0, 0.0, 0.0])
        )
    )

    bcs = BoundaryConditions(fixed_dofs=fixed_dofs, fixed_values=fixed_values, force=force)
    sol = solve_static(mesh, mat, bcs)

    expected_u = np.column_stack(
        [
            gamma_0 * mesh.nodes[:, 1],
            np.zeros(mesh.n_nodes, dtype=np.float64),
            np.zeros(mesh.n_nodes, dtype=np.float64),
        ]
    )
    np.testing.assert_allclose(sol.displacement, expected_u, rtol=1e-10, atol=1e-14)


def test_nonzero_prescribed_displacement_with_force_satisfies_partitioned_equilibrium():
    mat = _steel()
    mesh = make_box_mesh(nx=2, ny=1, nz=1, lx=0.5, ly=0.25, lz=0.25)
    n_dofs = 3 * mesh.n_nodes

    x0_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0))
    xmax_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.5))

    # Fix x=0 to zero and x=0.5 x-DOFs to non-zero prescribed elongation, plus apply transverse force
    fixed_dofs = np.concatenate([dofs_of(x0_nodes), 3 * xmax_nodes + 0])
    fixed_values = np.concatenate(
        [np.zeros(3 * len(x0_nodes), dtype=np.float64), np.full(len(xmax_nodes), 2.5e-4)]
    )
    force = np.zeros(n_dofs, dtype=np.float64)
    force[3 * xmax_nodes + 2] = -500.0

    bcs = BoundaryConditions(fixed_dofs=fixed_dofs, fixed_values=fixed_values, force=force)
    sol = solve_static(mesh, mat, bcs)

    u_flat = sol.displacement.ravel()
    np.testing.assert_allclose(u_flat[fixed_dofs], fixed_values, atol=1e-15)

    is_fixed = np.zeros(n_dofs, dtype=bool)
    is_fixed[fixed_dofs] = True
    free_dofs = np.flatnonzero(~is_fixed)

    K = assemble_stiffness(mesh, mat)
    residual_free = (K @ u_flat)[free_dofs] - force[free_dofs]
    np.testing.assert_allclose(residual_free, 0.0, atol=1e-8)


def test_all_dofs_fixed_edge_case():
    mat = _steel()
    mesh = make_box_mesh(nx=1, ny=1, nz=1, lx=0.2, ly=0.2, lz=0.2)
    n_dofs = 3 * mesh.n_nodes

    fixed_dofs = np.arange(n_dofs, dtype=np.int64)
    rng = np.random.default_rng(42)
    fixed_values = rng.uniform(-1e-3, 1e-3, size=n_dofs)
    force = rng.uniform(-100.0, 100.0, size=n_dofs)

    bcs = BoundaryConditions(fixed_dofs=fixed_dofs, fixed_values=fixed_values, force=force)
    sol = solve_static(mesh, mat, bcs)

    assert sol.displacement.shape == (mesh.n_nodes, 3)
    assert sol.reactions.shape == (mesh.n_nodes, 3)
    np.testing.assert_array_equal(sol.displacement, fixed_values.reshape(mesh.n_nodes, 3))


def test_empty_mesh_all_dofs_fixed_edge_case():
    mat = _steel()
    empty_mesh = Mesh(
        nodes=np.empty((0, 3), dtype=np.float64),
        elements=np.empty((0, 4), dtype=np.int64),
        surface_tris=np.empty((0, 3), dtype=np.int64),
    )
    bcs = BoundaryConditions(
        fixed_dofs=np.empty(0, dtype=np.int64),
        fixed_values=np.empty(0, dtype=np.float64),
        force=np.empty(0, dtype=np.float64),
    )
    sol = solve_static(empty_mesh, mat, bcs)
    assert sol.displacement.shape == (0, 3)
    assert sol.reactions.shape == (0, 3)


def test_partitioned_K_ff_remains_exact_symmetric():
    from fesolver.solver.static import _partition_dirichlet

    mat = _steel()
    mesh = make_box_mesh(nx=2, ny=2, nz=2, lx=0.5, ly=0.4, lz=0.3)
    K = assemble_stiffness(mesh, mat)
    x0_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0))
    fixed_dofs = dofs_of(x0_nodes)
    bcs = BoundaryConditions(
        fixed_dofs=fixed_dofs,
        fixed_values=np.full(len(fixed_dofs), 1e-4, dtype=np.float64),
        force=np.zeros(3 * mesh.n_nodes, dtype=np.float64),
    )

    K_ff, rhs, free_dofs, u_full = _partition_dirichlet(K, bcs)
    assert isinstance(K_ff, sp.csr_matrix)
    assert K_ff.shape == (len(free_dofs), len(free_dofs))
    assert (K_ff - K_ff.T).nnz == 0
    assert rhs.shape == (len(free_dofs),)
    assert u_full.shape == (3 * mesh.n_nodes,)


def test_solve_static_validates_bcs_and_method():
    mat = _steel()
    mesh = make_box_mesh(nx=1, ny=1, nz=1, lx=0.2, ly=0.2, lz=0.2)
    n_dofs = 3 * mesh.n_nodes
    valid_fixed = np.array([0, 1, 2], dtype=np.int64)
    valid_vals = np.zeros(3, dtype=np.float64)
    valid_force = np.zeros(n_dofs, dtype=np.float64)

    with pytest.raises(ValueError, match="rtol"):
        solve_static(
            mesh,
            mat,
            BoundaryConditions(valid_fixed, valid_vals, valid_force),
            method="cg",
            rtol=0.0,
        )
    with pytest.raises(ValueError, match="rtol"):
        solve_static(
            mesh,
            mat,
            BoundaryConditions(valid_fixed, valid_vals, valid_force),
            method="cg",
            rtol=float("nan"),
        )
    with pytest.raises(ValueError, match="rtol"):
        solve_static(
            mesh,
            mat,
            BoundaryConditions(valid_fixed, valid_vals, valid_force),
            method="cg",
            rtol=1e-4,
        )
    with pytest.raises(ValueError, match="maxiter"):
        solve_static(
            mesh,
            mat,
            BoundaryConditions(valid_fixed, valid_vals, valid_force),
            method="cg",
            maxiter=0,
        )
    with pytest.raises(ValueError, match="rtol"):
        solve_static(
            mesh,
            mat,
            BoundaryConditions(valid_fixed, valid_vals, valid_force),
            method="cg",
            rtol=1e-4,
        )
    with pytest.raises(ValueError, match="maxiter"):
        solve_static(
            mesh,
            mat,
            BoundaryConditions(valid_fixed, valid_vals, valid_force),
            method="cg",
            maxiter=True,  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="method"):
        solve_static(
            mesh,
            mat,
            BoundaryConditions(valid_fixed, valid_vals, valid_force),
            method="gmres",  # type: ignore[arg-type]
        )

    # method="direct" ignores unused CG options
    all_fixed = np.arange(n_dofs, dtype=np.int64)
    sol_direct_unused_cg = solve_static(
        mesh,
        mat,
        BoundaryConditions(all_fixed, np.zeros(n_dofs), np.zeros(n_dofs)),
        method="direct",
        rtol=0.0,
        maxiter=0,
    )
    assert sol_direct_unused_cg.displacement.shape == (mesh.n_nodes, 3)

    # Duplicate fixed DOFs
    with pytest.raises(ValueError, match="unique"):
        solve_static(
            mesh,
            mat,
            BoundaryConditions(np.array([0, 0, 1], dtype=np.int64), valid_vals, valid_force),
        )

    # Out-of-range fixed DOFs
    with pytest.raises(ValueError):
        solve_static(
            mesh,
            mat,
            BoundaryConditions(np.array([0, 1, n_dofs], dtype=np.int64), valid_vals, valid_force),
        )
    with pytest.raises(ValueError):
        solve_static(
            mesh,
            mat,
            BoundaryConditions(np.array([-1, 0, 1], dtype=np.int64), valid_vals, valid_force),
        )

    # Mismatched lengths
    with pytest.raises(ValueError):
        solve_static(
            mesh,
            mat,
            BoundaryConditions(valid_fixed, np.zeros(2, dtype=np.float64), valid_force),
        )
    with pytest.raises(ValueError):
        solve_static(
            mesh,
            mat,
            BoundaryConditions(valid_fixed, valid_vals, np.zeros(n_dofs - 1, dtype=np.float64)),
        )

    # Non-finite values
    bad_vals = valid_vals.copy()
    bad_vals[0] = np.nan
    with pytest.raises(ValueError):
        solve_static(mesh, mat, BoundaryConditions(valid_fixed, bad_vals, valid_force))

    bad_force = valid_force.copy()
    bad_force[0] = np.inf
    with pytest.raises(ValueError):
        solve_static(mesh, mat, BoundaryConditions(valid_fixed, valid_vals, bad_force))

    # Non-integer / bool fixed_dofs
    with pytest.raises(ValueError):
        solve_static(
            mesh,
            mat,
            BoundaryConditions(np.array([0.0, 1.0, 2.0]), valid_vals, valid_force),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        solve_static(
            mesh,
            mat,
            BoundaryConditions(np.array([True, False, True]), valid_vals, valid_force),  # type: ignore[arg-type]
        )

    # Large uint64 DOF index should report actual value rather than wrapping to negative
    with pytest.raises(ValueError, match=str(2**63)):
        solve_static(
            mesh,
            mat,
            BoundaryConditions(
                np.array([2**63], dtype=np.uint64),
                np.array([0.0], dtype=np.float64),
                valid_force,
            ),
        )

    # Huge finite prescribed displacement overflowing K_fp @ u_p should raise ValueError
    with pytest.raises(ValueError, match="Non-finite"):
        solve_static(
            mesh,
            mat,
            BoundaryConditions(valid_fixed, np.array([1e300, 0.0, 0.0]), valid_force),
        )


def test_partition_dirichlet_no_fixed_dofs_and_unsorted_dofs():
    from fesolver.solver.static import _partition_dirichlet

    mat = _steel()
    mesh = make_box_mesh(nx=1, ny=1, nz=1, lx=0.2, ly=0.2, lz=0.2)
    K = assemble_stiffness(mesh, mat)
    n_dofs = 3 * mesh.n_nodes
    force = np.arange(n_dofs, dtype=np.float64)

    # No fixed DOFs: K_ff equals K without dropping any DOFs
    K_ff_none, rhs_none, free_none, u_none = _partition_dirichlet(
        K,
        BoundaryConditions(
            np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), force
        ),
    )
    assert isinstance(K_ff_none, sp.csr_matrix)
    assert (K_ff_none - K).nnz == 0
    np.testing.assert_array_equal(free_none, np.arange(n_dofs))
    np.testing.assert_array_equal(rhs_none, force)
    np.testing.assert_array_equal(u_none, 0.0)

    # Unsorted fixed_dofs produce identical solution to sorted fixed_dofs
    x0_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0))
    sorted_dofs = dofs_of(x0_nodes)
    sorted_vals = np.linspace(1e-4, 3e-4, len(sorted_dofs))
    perm = np.arange(len(sorted_dofs))[::-1]
    sol_sorted = solve_static(mesh, mat, BoundaryConditions(sorted_dofs, sorted_vals, force))
    sol_unsorted = solve_static(
        mesh, mat, BoundaryConditions(sorted_dofs[perm], sorted_vals[perm], force)
    )
    np.testing.assert_allclose(sol_unsorted.displacement, sol_sorted.displacement, atol=1e-15)

    # Non-square K raises ValueError in _partition_dirichlet
    with pytest.raises(ValueError, match="square"):
        _partition_dirichlet(
            sp.csr_matrix((3, 4)),
            BoundaryConditions(np.empty(0, dtype=np.int64), np.empty(0), np.zeros(3)),
        )


# ----------------------------------------------------------------------------- X5: CG + preconditioner
def test_cg_matches_direct_on_3d_patch_test():
    mat = _steel()
    lx, ly, lz = 1.2, 0.8, 0.6
    mesh = make_box_mesh(nx=3, ny=3, nz=3, lx=lx, ly=ly, lz=lz)

    boundary_nodes = np.unique(mesh.surface_tris.ravel())
    u0 = np.array([2.0e-3, -1.0e-3, 3.0e-3], dtype=np.float64)
    grad_u = np.array(
        [
            [1.0e-3, 2.0e-3, -1.0e-3],
            [-1.5e-3, 0.5e-3, 2.5e-3],
            [2.0e-3, -2.0e-3, -0.8e-3],
        ],
        dtype=np.float64,
    )
    u_exact = u0[None, :] + mesh.nodes @ grad_u.T

    bcs = BoundaryConditions(
        fixed_dofs=dofs_of(boundary_nodes),
        fixed_values=u_exact[boundary_nodes].ravel(),
        force=np.zeros(3 * mesh.n_nodes, dtype=np.float64),
    )

    sol_direct = solve_static(mesh, mat, bcs, method="direct")
    sol_cg = solve_static(mesh, mat, bcs, method="cg")

    np.testing.assert_allclose(sol_cg.displacement, u_exact, atol=1e-8)
    np.testing.assert_allclose(sol_cg.displacement, sol_direct.displacement, rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(sol_cg.reactions, sol_direct.reactions, rtol=1e-6, atol=1e-5)


def test_cg_matches_direct_on_tension_and_cantilever_bending():
    mat = _steel()
    lx, ly, lz = 1.0, 0.2, 0.1
    mesh = make_box_mesh(nx=6, ny=2, nz=2, lx=lx, ly=ly, lz=lz)
    n_dofs = 3 * mesh.n_nodes

    # 1. Uniaxial tension with minimal 6-DOF statically determinate supports
    x0_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0))
    origin_node = int(
        np.flatnonzero(np.all(np.isclose(mesh.nodes, [0.0, 0.0, 0.0]), axis=1))[0]
    )
    y_edge_node = int(
        np.flatnonzero(np.all(np.isclose(mesh.nodes, [0.0, ly, 0.0]), axis=1))[0]
    )
    fixed_tension = np.unique(
        np.concatenate(
            [
                3 * x0_nodes + 0,
                np.array([3 * origin_node + 1, 3 * origin_node + 2, 3 * y_edge_node + 2]),
            ]
        )
    )
    tri_centers = mesh.nodes[mesh.surface_tris].mean(axis=1)
    x_max_tris = np.isclose(tri_centers[:, 0], lx)
    force_tension = _consistent_face_traction_force(
        mesh, x_max_tris, np.array([100.0e6, 0.0, 0.0])
    )
    bcs_tension = BoundaryConditions(
        fixed_dofs=fixed_tension,
        fixed_values=np.zeros(len(fixed_tension), dtype=np.float64),
        force=force_tension,
    )

    sol_t_dir = solve_static(mesh, mat, bcs_tension, method="direct")
    sol_t_cg = solve_static(mesh, mat, bcs_tension, method="cg")
    np.testing.assert_allclose(sol_t_cg.displacement, sol_t_dir.displacement, rtol=1e-7, atol=1e-12)
    np.testing.assert_allclose(sol_t_cg.reactions, sol_t_dir.reactions, rtol=1e-6, atol=1e-5)

    # 2. Cantilever bending with clamped x=0 face and tip transverse + lateral load
    fixed_bend = dofs_of(x0_nodes)
    xmax_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], lx))
    force_bend = np.zeros(n_dofs, dtype=np.float64)
    force_bend[3 * xmax_nodes + 2] = -250.0
    force_bend[3 * xmax_nodes + 1] = 100.0
    bcs_bend = BoundaryConditions(
        fixed_dofs=fixed_bend,
        fixed_values=np.zeros(len(fixed_bend), dtype=np.float64),
        force=force_bend,
    )

    sol_b_dir = solve_static(mesh, mat, bcs_bend, method="direct")
    sol_b_cg = solve_static(mesh, mat, bcs_bend, method="cg")

    is_fixed_bend = np.zeros(n_dofs, dtype=bool)
    is_fixed_bend[fixed_bend] = True
    free_bend = np.flatnonzero(~is_fixed_bend)
    assert np.all(sol_b_cg.reactions.ravel()[free_bend] == 0.0)
    np.testing.assert_allclose(sol_b_cg.displacement, sol_b_dir.displacement, rtol=1e-7, atol=1e-12)
    np.testing.assert_allclose(sol_b_cg.reactions, sol_b_dir.reactions, rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(
        sol_b_cg.reactions.sum(axis=0),
        -force_bend.reshape(mesh.n_nodes, 3).sum(axis=0),
        atol=1e-6,
    )


def test_cg_matches_direct_with_nonzero_prescribed_bcs_and_edge_cases():
    mat = _steel()
    mesh = make_box_mesh(nx=3, ny=2, nz=2, lx=0.6, ly=0.3, lz=0.2)
    n_dofs = 3 * mesh.n_nodes

    x0_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0))
    xmax_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.6))
    fixed_dofs = np.concatenate([dofs_of(x0_nodes), 3 * xmax_nodes + 0])
    fixed_values = np.concatenate(
        [np.zeros(3 * len(x0_nodes), dtype=np.float64), np.full(len(xmax_nodes), 2.5e-4)]
    )
    force = np.zeros(n_dofs, dtype=np.float64)
    force[3 * xmax_nodes + 2] = -500.0
    bcs = BoundaryConditions(fixed_dofs=fixed_dofs, fixed_values=fixed_values, force=force)

    sol_dir = solve_static(mesh, mat, bcs, method="direct")
    sol_cg = solve_static(mesh, mat, bcs, method="cg")

    np.testing.assert_allclose(sol_cg.displacement.ravel()[fixed_dofs], fixed_values, atol=1e-15)
    np.testing.assert_allclose(sol_cg.displacement, sol_dir.displacement, rtol=1e-7, atol=1e-12)
    np.testing.assert_allclose(sol_cg.reactions, sol_dir.reactions, rtol=1e-6, atol=1e-5)

    # All DOFs fixed edge case should work cleanly under method="cg"
    all_fixed_bcs = BoundaryConditions(
        fixed_dofs=np.arange(n_dofs, dtype=np.int64),
        fixed_values=np.linspace(-1e-4, 1e-4, n_dofs),
        force=np.zeros(n_dofs, dtype=np.float64),
    )
    sol_all_dir = solve_static(mesh, mat, all_fixed_bcs, method="direct")
    sol_all_cg = solve_static(mesh, mat, all_fixed_bcs, method="cg")
    np.testing.assert_array_equal(sol_all_cg.displacement, sol_all_dir.displacement)
    np.testing.assert_allclose(sol_all_cg.reactions, sol_all_dir.reactions, rtol=1e-12, atol=1e-9)

    # Pure rigid translation prescribed on x=0 + near-incompressible material
    shift = np.tile(np.array([1.0, -0.5, 0.25]), len(x0_nodes))
    bcs_shift = BoundaryConditions(
        fixed_dofs=dofs_of(x0_nodes),
        fixed_values=shift,
        force=np.zeros(n_dofs, dtype=np.float64),
    )
    sol_shift_cg = solve_static(mesh, mat, bcs_shift, method="cg")
    expected_u = np.tile(np.array([1.0, -0.5, 0.25]), (mesh.n_nodes, 1))
    np.testing.assert_allclose(sol_shift_cg.displacement, expected_u, atol=1e-8)

    rubber = Material(
        name="NearIncompressible", youngs_modulus=1e6, poissons_ratio=0.499999, density=1000.0
    )
    force_rubber = np.zeros(n_dofs, dtype=np.float64)
    force_rubber[3 * xmax_nodes + 0] = 10.0
    bcs_rubber = BoundaryConditions(
        fixed_dofs=dofs_of(x0_nodes),
        fixed_values=np.zeros(3 * len(x0_nodes), dtype=np.float64),
        force=force_rubber,
    )
    sol_rubber_dir = solve_static(mesh, rubber, bcs_rubber, method="direct")
    sol_rubber_cg = solve_static(mesh, rubber, bcs_rubber, method="cg")
    np.testing.assert_allclose(
        sol_rubber_cg.displacement, sol_rubber_dir.displacement, rtol=1e-6, atol=1e-10
    )


def test_cg_raises_value_error_on_singular_meshes_and_nonconvergence():
    mat = _steel()
    mesh = make_box_mesh(nx=2, ny=2, nz=2, lx=0.5, ly=0.3, lz=0.2)
    n_dofs = 3 * mesh.n_nodes

    # 1. Completely unconstrained mesh (zero and non-zero load)
    for force in (np.zeros(n_dofs), np.ones(n_dofs) * 100.0):
        bcs_unconstrained = BoundaryConditions(
            fixed_dofs=np.empty(0, dtype=np.int64),
            fixed_values=np.empty(0, dtype=np.float64),
            force=force,
        )
        with pytest.raises(ValueError, match="(?i)singular|support|rigid-body"):
            solve_static(mesh, mat, bcs_unconstrained, method="cg")

    # 2. Fewer than 6 fixed DOFs
    bcs_one_node = BoundaryConditions(
        fixed_dofs=dofs_of(np.array([0])),
        fixed_values=np.zeros(3, dtype=np.float64),
        force=np.zeros(n_dofs, dtype=np.float64),
    )
    with pytest.raises(ValueError, match="(?i)singular|support|rigid-body"):
        solve_static(mesh, mat, bcs_one_node, method="cg")

    # 3. 6+ fixed DOFs leaving a rigid-body mode (collinear nodes, zero and non-zero load)
    edge_nodes = np.flatnonzero(
        np.isclose(mesh.nodes[:, 1], 0.0) & np.isclose(mesh.nodes[:, 2], 0.0)
    )
    collinear_dofs = dofs_of(edge_nodes)
    top_node = int(np.flatnonzero(np.all(np.isclose(mesh.nodes, [0.5, 0.3, 0.2]), axis=1))[0])
    torque_force = np.zeros(n_dofs, dtype=np.float64)
    torque_force[3 * top_node + 2] = 100.0
    for force in (np.zeros(n_dofs), torque_force):
        bcs_collinear = BoundaryConditions(
            fixed_dofs=collinear_dofs,
            fixed_values=np.zeros(len(collinear_dofs), dtype=np.float64),
            force=force,
        )
        with pytest.raises(ValueError, match="(?i)singular|support|rigid-body"):
            solve_static(mesh, mat, bcs_collinear, method="cg")

    # 4. Only x/y fixed on x=0 face -> rigid translation in z
    x0_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0))
    xy_only_dofs = np.sort(np.concatenate([3 * x0_nodes + 0, 3 * x0_nodes + 1]))
    with pytest.raises(ValueError, match="(?i)singular|support|rigid-body"):
        solve_static(
            mesh,
            mat,
            BoundaryConditions(xy_only_dofs, np.zeros(len(xy_only_dofs)), np.zeros(n_dofs)),
            method="cg",
        )

    # 5. Disconnected component with unconstrained second box
    box_a = make_box_mesh(nx=1, ny=1, nz=1, lx=0.2, ly=0.2, lz=0.2)
    box_b = make_box_mesh(nx=1, ny=1, nz=1, lx=0.2, ly=0.2, lz=0.2)
    disc_mesh = Mesh.from_tets(
        np.vstack([box_a.nodes, box_b.nodes + np.array([1.0, 0.0, 0.0])]),
        np.vstack([box_a.elements, box_b.elements + box_a.n_nodes]),
    )
    with pytest.raises(ValueError, match="(?i)singular|support|rigid-body"):
        solve_static(
            disc_mesh,
            mat,
            BoundaryConditions(
                dofs_of(np.arange(box_a.n_nodes)),
                np.zeros(3 * box_a.n_nodes),
                np.zeros(3 * disc_mesh.n_nodes),
            ),
            method="cg",
        )

    # 6. Hinge-connected tets sharing only one edge (zero load AND non-zero load)
    hinge_nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [-1.0, 0.5, 0.5],
        ],
        dtype=np.float64,
    )
    hinge_elems = np.array([[0, 1, 2, 3], [4, 5, 2, 3]], dtype=np.int64)
    hinge_mesh = Mesh.from_tets(hinge_nodes, hinge_elems)
    hinge_force = np.zeros(3 * hinge_mesh.n_nodes, dtype=np.float64)
    hinge_force[3 * 4 + 1] = 100.0
    for f_hinge in (np.zeros(3 * hinge_mesh.n_nodes, dtype=np.float64), hinge_force):
        with pytest.raises(ValueError, match="(?i)converge|singular|residual|equilibrium|hinge|mechanism"):
            solve_static(
                hinge_mesh,
                mat,
                BoundaryConditions(
                    dofs_of(np.array([0, 1, 2, 3])),
                    np.zeros(12, dtype=np.float64),
                    f_hinge,
                ),
                method="cg",
            )

    # 7. Vertex-pinched ball-joint tets (sharing 1 vertex) with zero load raises ValueError
    ball_nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    ball_elems = np.array([[0, 1, 2, 3], [0, 4, 5, 6]], dtype=np.int64)
    ball_mesh = Mesh.from_tets(ball_nodes, ball_elems)
    with pytest.raises(ValueError, match="(?i)singular|mechanism|pinched|support"):
        solve_static(
            ball_mesh,
            mat,
            BoundaryConditions(
                dofs_of(np.array([0, 1, 2, 3])),
                np.zeros(12, dtype=np.float64),
                np.zeros(3 * ball_mesh.n_nodes, dtype=np.float64),
            ),
            method="cg",
        )

    # Valid vertex-pinched mesh where both parts are properly supported solves cleanly
    ball_force = np.zeros(3 * ball_mesh.n_nodes, dtype=np.float64)
    ball_force[3 * 4 + 1] = 25.0
    ball_bcs_valid = BoundaryConditions(
        fixed_dofs=dofs_of(np.array([1, 2, 3, 5, 6])),
        fixed_values=np.zeros(15, dtype=np.float64),
        force=ball_force,
    )
    sol_ball_dir = solve_static(ball_mesh, mat, ball_bcs_valid, method="direct")
    sol_ball_cg = solve_static(ball_mesh, mat, ball_bcs_valid, method="cg")
    np.testing.assert_allclose(sol_ball_cg.displacement, sol_ball_dir.displacement, rtol=1e-8)

    # 8. Extreme stiffness/force scaling solves cleanly with scalar-normalized CG
    stiff_mat = Material(name="Extreme", youngs_modulus=1e20, poissons_ratio=0.3, density=1000.0)
    xmax_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.5))
    tiny_load = np.zeros(n_dofs, dtype=np.float64)
    tiny_load[3 * xmax_nodes + 2] = -1e-12
    bcs_scaled = BoundaryConditions(
        fixed_dofs=dofs_of(x0_nodes),
        fixed_values=np.zeros(3 * len(x0_nodes), dtype=np.float64),
        force=tiny_load,
    )
    sol_scaled_dir = solve_static(mesh, stiff_mat, bcs_scaled, method="direct")
    sol_scaled_cg = solve_static(mesh, stiff_mat, bcs_scaled, method="cg")
    np.testing.assert_allclose(sol_scaled_cg.displacement, sol_scaled_dir.displacement, rtol=1e-7)

    # 9. Non-convergence when maxiter is too small raises ValueError
    load = np.zeros(n_dofs, dtype=np.float64)
    load[3 * xmax_nodes + 2] = -100.0
    bcs_valid = BoundaryConditions(
        fixed_dofs=dofs_of(x0_nodes),
        fixed_values=np.zeros(3 * len(x0_nodes), dtype=np.float64),
        force=load,
    )
    with pytest.raises(ValueError, match="(?i)converge"):
        solve_static(mesh, mat, bcs_valid, method="cg", maxiter=1)


# ----------------------------------------------------------------------------- X4: Reactions + equilibrium + singularity
def test_reactions_global_force_and_moment_equilibrium_and_zero_at_free_dofs():
    mat = _steel()
    lx, ly, lz = 1.0, 0.4, 0.2
    mesh = make_box_mesh(nx=3, ny=2, nz=2, lx=lx, ly=ly, lz=lz)
    n_dofs = 3 * mesh.n_nodes

    # Fix x=0 face completely, plus apply asymmetric nodal forces (including a load on a fixed DOF)
    x0_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0))
    fixed_dofs = dofs_of(x0_nodes)
    fixed_values = np.zeros(len(fixed_dofs), dtype=np.float64)

    is_fixed = np.zeros(n_dofs, dtype=bool)
    is_fixed[fixed_dofs] = True
    free_dofs = np.flatnonzero(~is_fixed)

    rng = np.random.default_rng(123)
    force = np.zeros(n_dofs, dtype=np.float64)
    xmax_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], lx))
    force[3 * xmax_nodes + 0] = rng.uniform(500.0, 1500.0, size=len(xmax_nodes))
    force[3 * xmax_nodes + 1] = rng.uniform(-400.0, 400.0, size=len(xmax_nodes))
    force[3 * xmax_nodes + 2] = rng.uniform(-800.0, -200.0, size=len(xmax_nodes))
    # Also apply a direct force on one fixed node to confirm R = K @ u - f accounts for it
    force[3 * x0_nodes[0] + 0] = 250.0

    bcs = BoundaryConditions(fixed_dofs=fixed_dofs, fixed_values=fixed_values, force=force)
    sol = solve_static(mesh, mat, bcs)

    assert sol.reactions.shape == (mesh.n_nodes, 3)
    assert sol.reactions.dtype == np.float64
    assert np.all(sol.reactions.ravel()[free_dofs] == 0.0)

    force_3d = force.reshape(mesh.n_nodes, 3)
    total_reaction = sol.reactions.sum(axis=0)
    total_applied = force_3d.sum(axis=0)
    np.testing.assert_allclose(total_reaction, -total_applied, rtol=1e-10, atol=1e-6)

    # Moment equilibrium about an arbitrary reference point: sum(r x R) = -sum(r x f)
    ref_point = np.array([0.3, -0.5, 0.7])
    lever = mesh.nodes - ref_point[None, :]
    reaction_moment = np.cross(lever, sol.reactions).sum(axis=0)
    applied_moment = np.cross(lever, force_3d).sum(axis=0)
    np.testing.assert_allclose(reaction_moment, -applied_moment, rtol=1e-10, atol=1e-6)


def test_reactions_uniaxial_tension_hand_calc():
    mat = _steel()
    lx, ly, lz = 1.0, 0.2, 0.1
    mesh = make_box_mesh(nx=4, ny=2, nz=2, lx=lx, ly=ly, lz=lz)

    # Statically determinate roller supports on x=0 allowing free Poisson contraction
    x0_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0))
    origin_node = int(
        np.flatnonzero(np.all(np.isclose(mesh.nodes, [0.0, 0.0, 0.0]), axis=1))[0]
    )
    y_edge_node = int(
        np.flatnonzero(np.all(np.isclose(mesh.nodes, [0.0, ly, 0.0]), axis=1))[0]
    )
    fixed_dofs = np.unique(
        np.concatenate(
            [
                3 * x0_nodes + 0,
                np.array([3 * origin_node + 1, 3 * origin_node + 2, 3 * y_edge_node + 2]),
            ]
        )
    )
    fixed_values = np.zeros(len(fixed_dofs), dtype=np.float64)

    sigma_0 = 100.0e6  # 100 MPa
    total_axial_force = sigma_0 * ly * lz  # 2.0e6 N
    tri_centers = mesh.nodes[mesh.surface_tris].mean(axis=1)
    x_max_tris = np.isclose(tri_centers[:, 0], lx)
    force = _consistent_face_traction_force(mesh, x_max_tris, np.array([sigma_0, 0.0, 0.0]))

    bcs = BoundaryConditions(fixed_dofs=fixed_dofs, fixed_values=fixed_values, force=force)
    sol = solve_static(mesh, mat, bcs)

    is_fixed = np.zeros(3 * mesh.n_nodes, dtype=bool)
    is_fixed[fixed_dofs] = True
    free_dofs = np.flatnonzero(~is_fixed)
    assert np.all(sol.reactions.ravel()[free_dofs] == 0.0)

    # Hand calc: total reaction on x=0 face is -sigma_0 * A = -2.0e6 N in x, 0 in y and z
    np.testing.assert_allclose(
        sol.reactions[x0_nodes, 0].sum(), -total_axial_force, rtol=1e-10, atol=1e-6
    )
    np.testing.assert_allclose(sol.reactions.sum(axis=0), [-total_axial_force, 0.0, 0.0], atol=1e-6)


def test_reactions_with_nonzero_prescribed_displacement_match_K_u_minus_f():
    mat = _steel()
    mesh = make_box_mesh(nx=2, ny=1, nz=1, lx=0.5, ly=0.25, lz=0.25)
    n_dofs = 3 * mesh.n_nodes

    x0_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0))
    xmax_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.5))
    fixed_dofs = np.concatenate([dofs_of(x0_nodes), 3 * xmax_nodes + 0])
    fixed_values = np.concatenate(
        [np.zeros(3 * len(x0_nodes), dtype=np.float64), np.full(len(xmax_nodes), 2.5e-4)]
    )
    force = np.zeros(n_dofs, dtype=np.float64)
    force[3 * xmax_nodes + 2] = -500.0

    bcs = BoundaryConditions(fixed_dofs=fixed_dofs, fixed_values=fixed_values, force=force)
    sol = solve_static(mesh, mat, bcs)

    is_fixed = np.zeros(n_dofs, dtype=bool)
    is_fixed[fixed_dofs] = True
    free_dofs = np.flatnonzero(~is_fixed)
    assert np.all(sol.reactions.ravel()[free_dofs] == 0.0)

    # Exact hand calc for uniform axial stretch delta_x = 2.5e-4 on constrained bar?
    # Note: x=0 has transverse fixed DOFs so Poisson contraction is restrained near x=0;
    # still R = K @ u - f and global equilibrium hold identically.
    K = assemble_stiffness(mesh, mat)
    expected_r = (K @ sol.displacement.ravel() - force).copy()
    expected_r[free_dofs] = 0.0
    np.testing.assert_allclose(sol.reactions.ravel(), expected_r, atol=1e-9)
    np.testing.assert_allclose(
        sol.reactions.sum(axis=0), -force.reshape(mesh.n_nodes, 3).sum(axis=0), atol=1e-6
    )


def test_reactions_when_all_dofs_fixed():
    mat = _steel()
    mesh = make_box_mesh(nx=1, ny=1, nz=1, lx=0.2, ly=0.2, lz=0.2)
    n_dofs = 3 * mesh.n_nodes
    fixed_dofs = np.arange(n_dofs, dtype=np.int64)
    rng = np.random.default_rng(7)
    fixed_values = rng.uniform(-1e-4, 1e-4, size=n_dofs)
    force = rng.uniform(-50.0, 50.0, size=n_dofs)

    bcs = BoundaryConditions(fixed_dofs=fixed_dofs, fixed_values=fixed_values, force=force)
    sol = solve_static(mesh, mat, bcs)

    K = assemble_stiffness(mesh, mat)
    expected_r = (K @ fixed_values - force).reshape(mesh.n_nodes, 3)
    np.testing.assert_allclose(sol.reactions, expected_r, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(
        sol.reactions.sum(axis=0), -force.reshape(mesh.n_nodes, 3).sum(axis=0), atol=1e-6
    )


def test_singular_unconstrained_mesh_raises_value_error():
    mat = _steel()
    mesh = make_box_mesh(nx=2, ny=2, nz=2, lx=0.5, ly=0.3, lz=0.2)
    n_dofs = 3 * mesh.n_nodes

    for force in (np.zeros(n_dofs), np.ones(n_dofs) * 100.0):
        bcs = BoundaryConditions(
            fixed_dofs=np.empty(0, dtype=np.int64),
            fixed_values=np.empty(0, dtype=np.float64),
            force=force,
        )
        with pytest.raises(ValueError, match="(?i)singular|support|rigid-body"):
            solve_static(mesh, mat, bcs)


def test_singular_underconstrained_fewer_than_six_dofs_raises_value_error():
    mat = _steel()
    mesh = make_box_mesh(nx=2, ny=2, nz=2, lx=0.5, ly=0.3, lz=0.2)
    n_dofs = 3 * mesh.n_nodes

    # Case 1: Only 1 node fixed (3 DOFs -> 3 rotational rigid-body modes remain)
    bcs_one_node = BoundaryConditions(
        fixed_dofs=dofs_of(np.array([0])),
        fixed_values=np.zeros(3, dtype=np.float64),
        force=np.zeros(n_dofs, dtype=np.float64),
    )
    with pytest.raises(ValueError, match="(?i)singular|support|rigid-body"):
        solve_static(mesh, mat, bcs_one_node)

    # Case 2: 5 fixed DOFs on non-collinear nodes (still < 6 rigid-body modes in 3D)
    n_x00 = int(np.flatnonzero(np.all(np.isclose(mesh.nodes, [0.5, 0.0, 0.0]), axis=1))[0])
    five_dofs = np.array([0, 1, 2, 3 * n_x00 + 1, 3 * n_x00 + 2], dtype=np.int64)
    bcs_five_dofs = BoundaryConditions(
        fixed_dofs=five_dofs,
        fixed_values=np.zeros(5, dtype=np.float64),
        force=np.zeros(n_dofs, dtype=np.float64),
    )
    with pytest.raises(ValueError, match="(?i)singular|support|rigid-body"):
        solve_static(mesh, mat, bcs_five_dofs)


def test_singular_six_plus_fixed_dofs_with_rigid_body_mode_raises_value_error():
    mat = _steel()
    mesh = make_box_mesh(nx=2, ny=2, nz=2, lx=0.5, ly=0.3, lz=0.2)
    n_dofs = 3 * mesh.n_nodes

    # Case 1: 9 fixed DOFs (3 collinear nodes along y=0, z=0) -> rotation about x-axis is free
    edge_nodes = np.flatnonzero(
        np.isclose(mesh.nodes[:, 1], 0.0) & np.isclose(mesh.nodes[:, 2], 0.0)
    )
    assert len(edge_nodes) == 3
    collinear_dofs = dofs_of(edge_nodes)
    assert len(collinear_dofs) >= 6

    # Test with both zero load and a non-zero torque-like load exciting the free rotation
    torque_force = np.zeros(n_dofs, dtype=np.float64)
    top_node = int(np.flatnonzero(np.all(np.isclose(mesh.nodes, [0.5, 0.3, 0.2]), axis=1))[0])
    torque_force[3 * top_node + 2] = 100.0
    for force in (np.zeros(n_dofs), torque_force):
        bcs_collinear = BoundaryConditions(
            fixed_dofs=collinear_dofs,
            fixed_values=np.zeros(len(collinear_dofs), dtype=np.float64),
            force=force,
        )
        with pytest.raises(ValueError, match="(?i)singular|support|rigid-body"):
            solve_static(mesh, mat, bcs_collinear)

    # Case 2: 18 fixed DOFs on x=0 face (only x and y fixed, z free) -> rigid translation in z
    x0_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0))
    xy_only_dofs = np.sort(np.concatenate([3 * x0_nodes + 0, 3 * x0_nodes + 1]))
    assert len(xy_only_dofs) >= 6
    z_force = np.zeros(n_dofs, dtype=np.float64)
    z_force[3 * top_node + 2] = -100.0
    for force in (np.zeros(n_dofs), z_force):
        bcs_xy_only = BoundaryConditions(
            fixed_dofs=xy_only_dofs,
            fixed_values=np.zeros(len(xy_only_dofs), dtype=np.float64),
            force=force,
        )
        with pytest.raises(ValueError, match="(?i)singular|support|rigid-body"):
            solve_static(mesh, mat, bcs_xy_only)


def test_singular_orphan_node_and_disconnected_component_raise_value_error():
    mat = _steel()
    # Orphan node with free DOFs
    nodes, elements = _unit_tet()
    orphan_nodes = np.vstack([nodes, [2.0, 2.0, 2.0]])
    orphan_mesh = Mesh.from_tets(orphan_nodes, elements)
    bcs_orphan = BoundaryConditions(
        fixed_dofs=dofs_of(np.array([0, 1, 2, 3])),
        fixed_values=np.zeros(12, dtype=np.float64),
        force=np.zeros(3 * orphan_mesh.n_nodes, dtype=np.float64),
    )
    with pytest.raises(ValueError, match="(?i)singular|support|rigid-body"):
        solve_static(orphan_mesh, mat, bcs_orphan)

    # Two disconnected boxes where only the first box is constrained
    box_a = make_box_mesh(nx=1, ny=1, nz=1, lx=0.2, ly=0.2, lz=0.2)
    box_b = make_box_mesh(nx=1, ny=1, nz=1, lx=0.2, ly=0.2, lz=0.2)
    combined_nodes = np.vstack([box_a.nodes, box_b.nodes + np.array([1.0, 0.0, 0.0])])
    combined_elems = np.vstack([box_a.elements, box_b.elements + box_a.n_nodes])
    disc_mesh = Mesh.from_tets(combined_nodes, combined_elems)
    bcs_disc = BoundaryConditions(
        fixed_dofs=dofs_of(np.arange(box_a.n_nodes)),
        fixed_values=np.zeros(3 * box_a.n_nodes, dtype=np.float64),
        force=np.zeros(3 * disc_mesh.n_nodes, dtype=np.float64),
    )
    with pytest.raises(ValueError, match="(?i)singular|support|rigid-body"):
        solve_static(disc_mesh, mat, bcs_disc)

    # Empty elements with free DOFs
    empty_elems_mesh = Mesh(
        nodes=nodes,
        elements=np.empty((0, 4), dtype=np.int64),
        surface_tris=np.empty((0, 3), dtype=np.int64),
    )
    with pytest.raises(ValueError, match="(?i)singular|rigid-body"):
        solve_static(
            empty_elems_mesh,
            mat,
            BoundaryConditions(dofs_of(np.array([0, 1])), np.zeros(6), np.zeros(12)),
        )


def test_prescribed_rigid_translation_and_near_incompressible_material_solve_cleanly():
    # 1. Pure rigid-body translation prescribed on clamped face -> R = K @ u is ~0 noise, must not fail
    steel = _steel()
    mesh = make_box_mesh(nx=2, ny=2, nz=2, lx=0.5, ly=0.3, lz=0.2)
    x0_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0))
    fixed_dofs = dofs_of(x0_nodes)
    shift = np.tile(np.array([1.0, -0.5, 0.25]), len(x0_nodes))
    bcs_shift = BoundaryConditions(
        fixed_dofs=fixed_dofs,
        fixed_values=shift,
        force=np.zeros(3 * mesh.n_nodes, dtype=np.float64),
    )
    sol_shift = solve_static(mesh, steel, bcs_shift)
    expected_u = np.tile(np.array([1.0, -0.5, 0.25]), (mesh.n_nodes, 1))
    np.testing.assert_allclose(sol_shift.displacement, expected_u, atol=1e-12)
    np.testing.assert_allclose(sol_shift.reactions, 0.0, atol=1e-3)

    # 2. Near-incompressible valid material (nu=0.499999) with full x=0 clamp must not false-trigger singular
    rubber = Material(name="NearIncompressible", youngs_modulus=1e6, poissons_ratio=0.499999, density=1000.0)
    force = np.zeros(3 * mesh.n_nodes, dtype=np.float64)
    xmax_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.5))
    force[3 * xmax_nodes + 0] = 10.0
    bcs_rubber = BoundaryConditions(
        fixed_dofs=fixed_dofs,
        fixed_values=np.zeros(len(fixed_dofs), dtype=np.float64),
        force=force,
    )
    sol_rubber = solve_static(mesh, rubber, bcs_rubber)
    np.testing.assert_allclose(
        sol_rubber.reactions.sum(axis=0), [-10.0 * len(xmax_nodes), 0.0, 0.0], atol=1e-6
    )


# ----------------------------------------------------------------------------- X6: Cantilever convergence study
def test_analytical_cantilever_deflection_hand_calc():
    from fesolver.solver.convergence import CantileverSpec, analytical_cantilever_deflection

    # 1. Square cross section: 2.0 x 0.1 x 0.1 m
    spec = CantileverSpec(
        lx=2.0,
        ly=0.1,
        lz=0.1,
        tip_load=1000.0,
        youngs_modulus=200e9,
        poissons_ratio=0.3,
        density=7850.0,
        shear_correction=5.0 / 6.0,
    )
    delta_eb, delta_timo = analytical_cantilever_deflection(spec)

    # Hand calc: I = 0.1^4 / 12 = 1e-4 / 12; P*L^3 / (3*E*I) = 1.6e-3 m
    # G = 200e9 / 2.6; shear = 1000*2 / ((5/6)*G*0.01) = 3.12e-6 m
    assert delta_eb == pytest.approx(1.6e-3, rel=1e-12)
    assert delta_timo == pytest.approx(1.60312e-3, rel=1e-12)
    assert delta_timo > delta_eb

    # 2. Non-square rectangular cross section (ly != lz) guards against swapping width/height in I
    rect_spec = CantileverSpec(
        lx=1.2,
        ly=0.06,
        lz=0.12,
        tip_load=1500.0,
        youngs_modulus=200e9,
        poissons_ratio=0.3,
    )
    rect_eb, rect_timo = analytical_cantilever_deflection(rect_spec)
    expected_i = 0.06 * (0.12**3) / 12.0  # 8.64e-6 m^4 (swapping ly/lz gives 2.16e-6)
    expected_eb = 1500.0 * (1.2**3) / (3.0 * 200e9 * expected_i)
    expected_g = 200e9 / (2.0 * 1.3)
    expected_timo = expected_eb + 1500.0 * 1.2 / ((5.0 / 6.0) * expected_g * (0.06 * 0.12))
    assert rect_eb == pytest.approx(expected_eb, rel=1e-12)
    assert rect_timo == pytest.approx(expected_timo, rel=1e-12)


def test_consistent_tip_traction_force_area_weighted_and_validated():
    from fesolver.solver.convergence import consistent_tip_traction_force

    lx, ly, lz = 1.0, 0.2, 0.1
    mesh = make_box_mesh(nx=6, ny=2, nz=2, lx=lx, ly=ly, lz=lz)
    tip_load = 1000.0
    force = consistent_tip_traction_force(mesh, lx=lx, tip_load=tip_load)

    assert force.shape == (3 * mesh.n_nodes,)
    force_3d = force.reshape(mesh.n_nodes, 3)
    np.testing.assert_allclose(force_3d.sum(axis=0), [0.0, 0.0, -tip_load], rtol=1e-12, atol=1e-10)
    non_tip = ~np.isclose(mesh.nodes[:, 0], lx)
    np.testing.assert_array_equal(force_3d[non_tip], 0.0)

    # Consistent traction on a 2x2 quad grid gives unequal corner vs center nodal loads:
    # center node has 4x the tributary area of a 1-triangle corner node (and 2x of a 2-tri corner)
    center_id = int(
        np.flatnonzero(np.all(np.isclose(mesh.nodes, [lx, ly / 2, lz / 2]), axis=1))[0]
    )
    corner_ids = [
        int(np.flatnonzero(np.all(np.isclose(mesh.nodes, [lx, y, z]), axis=1))[0])
        for y in (0.0, ly)
        for z in (0.0, lz)
    ]
    center_fz = abs(force_3d[center_id, 2])
    assert center_fz == pytest.approx(tip_load / 4.0, rel=1e-12)
    assert np.all(np.abs(force_3d[corner_ids, 2]) < center_fz)

    # Calling with x=0.0 selects no +X face (outward normal is -X)
    with pytest.raises(ValueError):
        consistent_tip_traction_force(mesh, lx=0.0, tip_load=tip_load)


def test_cantilever_mesh_refinement_converges_monotonically_to_beam_theory():
    from fesolver.solver.convergence import (
        CantileverSpec,
        format_markdown_table,
        run_cantilever_case,
        run_convergence_study,
    )

    spec = CantileverSpec(
        lx=1.0,
        ly=0.08,
        lz=0.12,
        tip_load=1000.0,
        youngs_modulus=200e9,
        poissons_ratio=0.3,
    )
    # Fast coarse-to-medium progression refining both length and cross-section (dx ~ dy ~ dz)
    rows = run_convergence_study(
        spec, refinements=[(10, 1, 1), (20, 2, 2), (40, 4, 4), (60, 6, 6)]
    )
    assert len(rows) == 4

    for r in rows:
        assert r.n_elements > 0
        assert r.n_nodes > 0
        assert 0 < r.n_free_dofs < r.n_dofs == 3 * r.n_nodes
        assert r.solve_s >= 0.0
        # Linear tet4 under-predicts deflection (overly stiff / shear locking on coarse meshes)
        assert 0.0 < r.tip_deflection_m < r.eb_deflection_m < r.timoshenko_deflection_m
        assert r.error_vs_eb_pct < 0.0
        assert r.error_vs_timoshenko_pct < 0.0

    # Element count, DOF count, and tip deflection increase monotonically; errors decrease
    for prev, curr in zip(rows[:-1], rows[1:], strict=True):
        assert prev.n_elements < curr.n_elements
        assert prev.n_dofs < curr.n_dofs
        assert prev.tip_deflection_m < curr.tip_deflection_m
        assert abs(prev.error_vs_eb_pct) > abs(curr.error_vs_eb_pct)
        assert abs(prev.error_vs_timoshenko_pct) > abs(curr.error_vs_timoshenko_pct)

    # Coarse mesh exhibits severe tet4 shear locking; 60x6x6 clears most locking (~10-12% error)
    assert abs(rows[0].error_vs_eb_pct) > 50.0
    assert abs(rows[-1].error_vs_eb_pct) < 12.0
    assert abs(rows[-1].error_vs_timoshenko_pct) < 12.0

    # CG option matches direct solver on coarse cantilever
    row_cg = run_cantilever_case(spec, 20, 2, 2, method="cg")
    assert row_cg.tip_deflection_m == pytest.approx(rows[1].tip_deflection_m, rel=1e-7)

    # Markdown formatter produces expected header and one row per mesh
    table = format_markdown_table(rows)
    assert "| Mesh (`nx x ny x nz`) |" in table
    assert "`60x6x6`" in table

    # Micro-scale beam (lx=1e-6 m) does not collapse x=0 and x=lx node planes
    micro_spec = CantileverSpec(lx=1e-6, ly=1e-7, lz=1e-7, tip_load=1e-9)
    micro_row = run_cantilever_case(micro_spec, 10, 1, 1)
    assert micro_row.tip_deflection_m > 0.0
    assert micro_row.n_free_dofs == 120


def test_convergence_validation_rejects_invalid_inputs():
    from fesolver.solver.convergence import (
        CantileverSpec,
        analytical_cantilever_deflection,
        consistent_tip_traction_force,
        run_cantilever_case,
        run_convergence_study,
    )

    with pytest.raises(ValueError):
        CantileverSpec(lx=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CantileverSpec(poissons_ratio=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CantileverSpec(tip_load=float("nan"))
    with pytest.raises(ValueError):
        analytical_cantilever_deflection(CantileverSpec(lz=1e-120))

    mesh = make_box_mesh(nx=2, ny=1, nz=1, lx=1.0, ly=0.1, lz=0.1)
    with pytest.raises(ValueError):
        consistent_tip_traction_force(mesh, lx=True, tip_load=100.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        consistent_tip_traction_force(mesh, lx=1.0, tip_load=1e308)

    spec = CantileverSpec()
    with pytest.raises(ValueError):
        run_cantilever_case(spec, True, 1, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        run_cantilever_case(spec, 1.5, 1, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        run_convergence_study(spec, refinements=[])
    with pytest.raises(ValueError):
        run_convergence_study(spec, refinements=[(10, 1)])  # type: ignore[list-item]






