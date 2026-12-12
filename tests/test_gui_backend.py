"""Tests for the GUI's backend interface (S2). No Qt needed, so these run in CI."""
from pathlib import Path

import meshio
import numpy as np
import pytest

from fesolver.core.types import Material, Mesh, Results, Study
from fesolver.gui.backend import UNIT_SCALES, MockBackend, RealBackend
from fesolver.testing import make_box_mesh

BRACKET = Path(__file__).resolve().parents[1] / "examples" / "data" / "bracket.msh"


def test_unit_scales_convert_to_metres():
    assert UNIT_SCALES["m"] == 1.0
    assert UNIT_SCALES["mm"] == pytest.approx(1e-3, rel=1e-15)
    assert UNIT_SCALES["in"] == pytest.approx(0.0254, rel=1e-15)   # exact by definition
    assert list(UNIT_SCALES)[0] == "mm"                           # Gmsh/CAD default first


# ----------------------------------------------------------------------------- mock backend
def test_mock_backend_mesh_is_scaled_box():
    b = MockBackend()
    m1 = b.load_mesh("ignored.msh", 1.0)
    m2 = b.load_mesh("ignored.msh", 1e-3)
    assert isinstance(m1, Mesh) and m1.surface_groups is not None
    np.testing.assert_allclose(m2.nodes, 1e-3 * m1.nodes, rtol=1e-15)


def test_mock_backend_materials_and_run():
    b = MockBackend()
    names = b.list_materials()
    assert names and all(isinstance(b.get_material(n), Material) for n in names)
    mesh = b.load_mesh("x", 1.0)
    res = b.run_study(Study(mesh, b.get_material(names[0])))
    assert isinstance(res, Results)
    assert res.displacement.shape == (mesh.n_nodes, 3)


# ----------------------------------------------------------------------------- real backend
def test_real_backend_materials_come_from_library():
    from fesolver.materials import list_materials

    b = RealBackend()
    assert b.list_materials() == list_materials()
    assert b.get_material(b.list_materials()[0]).youngs_modulus > 0


def test_real_backend_loads_mesh_with_unit_scale(tmp_path):
    box = make_box_mesh()
    path = tmp_path / "box.vtu"
    meshio.write(path, meshio.Mesh(box.nodes * 1000.0, [("tetra", box.elements)]))  # file in mm
    mesh = RealBackend().load_mesh(path, UNIT_SCALES["mm"])
    assert mesh.n_elements == box.n_elements
    np.testing.assert_allclose(np.ptp(mesh.nodes, axis=0), np.ptp(box.nodes, axis=0), rtol=1e-12)


@pytest.mark.skipif(not BRACKET.exists(), reason="sample mesh missing")
def test_real_backend_loads_sample_bracket():
    mesh = RealBackend().load_mesh(BRACKET, UNIT_SCALES["mm"])
    # bracket.msh is 200 x 100 x 20 mm
    np.testing.assert_allclose(np.ptp(mesh.nodes, axis=0), [0.2, 0.1, 0.02], rtol=1e-9)
    assert mesh.surface_groups is not None
