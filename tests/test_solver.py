"""Unit tests for the solver module (X1: tet4 element kinematics/stiffness, X2: COO->CSR assembly)."""
import dataclasses

import numpy as np
import pytest
import scipy.sparse as sp

from fesolver.core.mesh_utils import tet_volumes
from fesolver.core.types import Material, Mesh, dofs_of
from fesolver.solver.assembly import assemble_stiffness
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


