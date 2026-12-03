"""Contract tests: guard the shared conventions. Must stay green on every PR."""
import numpy as np
import pytest

from fesolver.core.mesh_utils import tet_volumes, tri_areas_normals
from fesolver.core.types import Material, Mesh, constitutive_matrix, dofs_of
from fesolver.testing import make_box_mesh, make_fake_results


def test_box_mesh_volume_and_orientation():
    m = make_box_mesh(3, 2, 2, 3.0, 2.0, 2.0)
    v = tet_volumes(m.nodes, m.elements)
    assert (v > 0).all()
    assert v.sum() == pytest.approx(12.0)


def test_box_mesh_surface_is_closed_and_outward():
    nx, ny, nz = 3, 2, 2
    m = make_box_mesh(nx, ny, nz, 3.0, 2.0, 2.0)
    assert len(m.surface_tris) == 4 * (nx * ny + ny * nz + nx * nz)
    area, normals = tri_areas_normals(m.nodes, m.surface_tris)
    assert area.sum() == pytest.approx(2 * (6 + 6 + 4))
    centroid = m.nodes[m.surface_tris].mean(axis=1) - m.nodes.mean(axis=0)
    assert (np.einsum("ij,ij->i", normals, centroid) > 0).all()  # normals point away from centre


def test_mesh_rejects_bad_shapes():
    with pytest.raises(ValueError):
        Mesh(np.zeros((4, 2)), np.zeros((1, 4), dtype=int), np.zeros((0, 3), dtype=int))
    with pytest.raises(ValueError):
        Mesh.from_tets(np.zeros((4, 3)), np.array([[0, 1, 2, 9]]))


def test_dof_numbering():
    assert dofs_of(np.array([0, 2])).tolist() == [0, 1, 2, 6, 7, 8]


def test_constitutive_matrix_matches_lame():
    e, nu = 200e9, 0.3
    d = constitutive_matrix(e, nu)
    lam, mu = e * nu / ((1 + nu) * (1 - 2 * nu)), e / (2 * (1 + nu))
    assert d[0, 0] == pytest.approx(lam + 2 * mu)
    assert d[0, 1] == pytest.approx(lam)
    assert d[3, 3] == pytest.approx(mu)       # engineering shear strain convention
    assert np.allclose(d, d.T)


def test_material_validation():
    with pytest.raises(ValueError):
        Material("bad", 1e9, 0.6, 1000)


def test_fake_results_feed_scalar_fields():
    m = make_box_mesh()
    fields = make_fake_results(m).scalar_fields()
    assert all(v.shape == (m.n_nodes,) for v in fields.values())
