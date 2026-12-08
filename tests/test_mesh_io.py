from pathlib import Path

import meshio
import numpy as np
import pytest

from fesolver.core.mesh_utils import tet_volumes
from fesolver.mesh_io import load_mesh
from fesolver.mesh_io.loader import segment_surface
from fesolver.testing import make_box_mesh

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"
needs_data = pytest.mark.skipif(not (DATA / "bar.msh").exists(), reason="sample meshes missing")


@needs_data
def test_bar_loads_in_metres():
    m = load_mesh(DATA / "bar.msh", unit_scale=1e-3)      # file is in mm
    assert m.nodes[:, 0].max() == pytest.approx(1.0)
    assert (tet_volumes(m.nodes, m.elements) > 0).all()
    assert tet_volumes(m.nodes, m.elements).sum() == pytest.approx(0.01, rel=1e-6)


@needs_data
def test_bar_has_six_cad_faces():
    m = load_mesh(DATA / "bar.msh", unit_scale=1e-3)
    assert m.surface_groups is not None
    assert len(np.unique(m.surface_groups)) == 6
    assert m.surface_groups.shape == (len(m.surface_tris),)


@needs_data
def test_bracket_faces_and_volume():
    m = load_mesh(DATA / "bracket.msh", unit_scale=1e-3)
    assert len(np.unique(m.surface_groups)) >= 8          # top, bottom, 4 sides, 2 holes
    ideal = 0.2 * 0.1 * 0.02 - 2 * np.pi * 0.015**2 * 0.02
    assert tet_volumes(m.nodes, m.elements).sum() == pytest.approx(ideal, rel=0.03)


@needs_data
def test_feature_angle_fallback_matches_on_bar(tmp_path):
    src = meshio.read(DATA / "bar.msh")
    tets = [c for c in src.cells if c.type == "tetra"]
    out = tmp_path / "bar_notags.vtk"                      # no Gmsh tags -> fallback path
    meshio.write(out, meshio.Mesh(src.points, [("tetra", tets[0].data)]))
    m = load_mesh(out, unit_scale=1e-3)
    assert len(np.unique(m.surface_groups)) == 6


def test_segment_surface_box_has_six_faces():
    m = make_box_mesh(3, 3, 3, 1, 1, 1)
    assert len(np.unique(segment_surface(m.nodes, m.surface_tris))) == 6


def test_stl_gives_helpful_error(tmp_path):
    f = tmp_path / "part.stl"
    f.write_text("solid x\nendsolid x\n")
    with pytest.raises(ValueError, match="surface-only"):
        load_mesh(f)


def test_mesh_without_tets_errors(tmp_path):
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]])
    f = tmp_path / "tri.vtk"
    meshio.write(f, meshio.Mesh(pts, [("triangle", np.array([[0, 1, 2]]))]))
    with pytest.raises(ValueError, match="No 4-node tetrahedra"):
        load_mesh(f)


def test_orphan_nodes_dropped_and_orientation_fixed(tmp_path):
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [9, 9, 9.0]])
    f = tmp_path / "one.vtk"
    meshio.write(f, meshio.Mesh(pts, [("tetra", np.array([[0, 2, 1, 3]]))]))  # inverted order
    m = load_mesh(f)
    assert m.n_nodes == 4
    assert tet_volumes(m.nodes, m.elements)[0] == pytest.approx(1 / 6)
