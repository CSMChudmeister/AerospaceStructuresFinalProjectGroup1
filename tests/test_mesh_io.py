from pathlib import Path

import meshio
import numpy as np
import pytest

from fesolver.core.mesh_utils import tet_volumes
from fesolver.core.types import Mesh
from fesolver.mesh_io import load_mesh, load_stl_surface, mesh_quality_report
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


# ------------------------------------------------------------------ load_stl_surface (K4)
def _write_stl(path, binary):
    """Outer surface of a 10 x 20 x 30 box, as a CAD export in mm would give."""
    box = make_box_mesh(1, 1, 1, 10.0, 20.0, 30.0)
    meshio.write(path, meshio.Mesh(box.nodes, [("triangle", box.surface_tris)]),
                 file_format="stl", binary=binary)


@pytest.mark.parametrize("binary", [False, True])
def test_stl_surface_scaled_and_closed(tmp_path, binary):
    f = tmp_path / "box.stl"
    _write_stl(f, binary)
    verts, tris = load_stl_surface(f, unit_scale=1e-3)
    assert verts.dtype == np.float64 and tris.dtype == np.int64
    assert verts.shape == (8, 3)              # shared corners merged, not 36 loose ones
    assert tris.shape == (12, 3)
    np.testing.assert_allclose(np.ptp(verts, axis=0), [0.01, 0.02, 0.03], rtol=1e-6)
    # hand calc: divergence theorem, enclosed volume = sum(a . (b x c)) / 6 = 6e-6 m^3;
    # a positive sign also proves the outward orientation survived (rtol: STL is float32)
    a, b, c = verts[tris].transpose(1, 0, 2)
    assert np.einsum("ij,ij->", a, np.cross(b, c)) / 6 == pytest.approx(6e-6, rel=1e-5)


def test_stl_surface_rejects_bad_input(tmp_path):
    f = tmp_path / "box.stl"
    _write_stl(f, binary=True)
    with pytest.raises(ValueError, match="unit_scale"):
        load_stl_surface(f, unit_scale=0.0)
    with pytest.raises(ValueError, match="not an STL"):
        load_stl_surface(tmp_path / "part.msh")


# --------------------------------------------------------------- mesh_quality_report (K4)
def _mesh(nodes, elements):
    """A Mesh exactly as given (no orientation fix), to exercise the bad cases."""
    return Mesh(np.asarray(nodes, float), np.asarray(elements, np.int64),
                np.empty((0, 3), np.int64))


CORNER = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]]


def test_quality_regular_tet_has_aspect_ratio_one():
    # regular tet, edge 2*sqrt(2): V = edge^3 / (6 sqrt 2) = 8/3
    rep = mesh_quality_report(_mesh([[1, 1, 1], [-1, 1, -1], [1, -1, -1], [-1, -1, 1]],
                                    [[0, 1, 2, 3]]))
    assert rep["worst_aspect_ratio"] == pytest.approx(1.0, rel=1e-12)
    assert abs(rep["min_volume"]) == pytest.approx(8 / 3, rel=1e-12)


def test_quality_corner_tet_hand_calc():
    # unit corner tet: V = 1/6, longest edge sqrt 2, largest face sqrt(3)/2,
    # shortest altitude 3V/A = 1/sqrt 3 -> sqrt(2/3) * sqrt 2 / (1/sqrt 3) = 2
    rep = mesh_quality_report(_mesh(CORNER, [[0, 1, 2, 3]]))
    assert rep["n_nodes"] == 4 and rep["n_elements"] == 1
    assert rep["min_volume"] == rep["max_volume"] == pytest.approx(1 / 6, rel=1e-12)
    assert rep["worst_aspect_ratio"] == pytest.approx(2.0, rel=1e-12)
    assert rep["n_inverted"] == 0 and rep["n_orphan_nodes"] == 0


def test_quality_counts_inverted_and_orphans():
    rep = mesh_quality_report(_mesh([*CORNER, [9, 9, 9]], [[0, 1, 2, 3], [0, 2, 1, 3]]))
    assert rep["n_inverted"] == 1
    assert rep["n_orphan_nodes"] == 1
    assert rep["min_volume"] == pytest.approx(-1 / 6, rel=1e-12)


def test_quality_flat_tet_is_infinitely_bad():
    rep = mesh_quality_report(_mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], [[0, 1, 2, 3]]))
    assert rep["worst_aspect_ratio"] == np.inf
    assert rep["n_inverted"] == 1             # zero volume is as unusable as negative


def test_quality_empty_mesh_errors():
    with pytest.raises(ValueError, match="no elements"):
        mesh_quality_report(_mesh(CORNER, np.empty((0, 4))))


@needs_data
@pytest.mark.parametrize("name", ["bar.msh", "bracket.msh"])
def test_sample_meshes_are_good_quality(name):
    rep = mesh_quality_report(load_mesh(DATA / name, unit_scale=1e-3))
    assert rep["n_inverted"] == 0 and rep["n_orphan_nodes"] == 0
    assert rep["worst_aspect_ratio"] < 10
