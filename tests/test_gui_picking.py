"""Tests for the GUI's face-selection logic (S3). Pure numpy, no Qt: these run in CI."""
import numpy as np
import pytest

from fesolver.core.types import Mesh, Selection
from fesolver.gui.picking import FaceSelection
from fesolver.mesh_io import segment_surface
from fesolver.testing import make_box_mesh


@pytest.fixture
def mesh():
    box = make_box_mesh()     # 1.0 x 0.1 x 0.1 m -> 6 flat faces, 80 surface triangles
    return Mesh(box.nodes, box.elements, box.surface_tris,
                segment_surface(box.nodes, box.surface_tris))


def _tris_of(mesh, face):
    return np.flatnonzero(mesh.surface_groups == face)


def test_starts_empty(mesh):
    sel = FaceSelection(mesh)
    assert sel.faces == [] and sel.is_empty
    assert sel.tri_ids.size == 0
    s = sel.to_selection()
    assert isinstance(s, Selection) and s.tri_ids.size == 0 and s.node_ids.size == 0


def test_click_selects_whole_face(mesh):
    sel = FaceSelection(mesh)
    tri = int(_tris_of(mesh, 2)[3])
    sel.pick(tri)
    assert sel.faces == [2]
    np.testing.assert_array_equal(sel.tri_ids, _tris_of(mesh, 2))
    np.testing.assert_array_equal(sel.to_selection().tri_ids, _tris_of(mesh, 2))


def test_plain_click_replaces_selection(mesh):
    sel = FaceSelection(mesh)
    sel.pick(int(_tris_of(mesh, 0)[0]))
    sel.pick(int(_tris_of(mesh, 5)[0]))
    assert sel.faces == [5]


def test_shift_click_adds_and_toggles(mesh):
    sel = FaceSelection(mesh)
    sel.pick(int(_tris_of(mesh, 0)[0]))
    sel.pick(int(_tris_of(mesh, 5)[0]), additive=True)
    assert sel.faces == [0, 5]
    np.testing.assert_array_equal(sel.tri_ids, np.union1d(_tris_of(mesh, 0), _tris_of(mesh, 5)))
    sel.pick(int(_tris_of(mesh, 0)[1]), additive=True)     # another tri of face 0 -> off
    assert sel.faces == [5]


def test_tri_ids_sorted_unique_int(mesh):
    sel = FaceSelection(mesh)
    for f in (4, 1, 3):
        sel.pick(int(_tris_of(mesh, f)[0]), additive=True)
    t = sel.tri_ids
    assert np.issubdtype(t.dtype, np.integer)
    np.testing.assert_array_equal(t, np.unique(t))
    assert len(t) == 3 * 16


def test_click_on_nothing_clears_unless_shift(mesh):
    sel = FaceSelection(mesh)
    sel.pick(0)
    sel.pick(None, additive=True)
    assert sel.faces != []
    sel.pick(None)
    assert sel.is_empty


def test_clear(mesh):
    sel = FaceSelection(mesh)
    sel.pick(0)
    sel.clear()
    assert sel.is_empty and sel.tri_ids.size == 0


def test_whole_surface_area_when_all_faces_picked(mesh):
    # every face selected -> every surface triangle, area 0.42 m^2 (hand calc: 4*0.1 + 2*0.01)
    sel = FaceSelection(mesh)
    for f in range(6):
        sel.pick(int(_tris_of(mesh, f)[0]), additive=True)
    tris = mesh.nodes[mesh.surface_tris[sel.tri_ids]]
    area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]),
                                axis=1).sum()
    assert area == pytest.approx(0.42, rel=1e-12)


def test_without_surface_groups_picks_single_triangles():
    box = make_box_mesh()                       # surface_groups is None
    sel = FaceSelection(box)
    sel.pick(7)
    sel.pick(9, additive=True)
    np.testing.assert_array_equal(sel.tri_ids, [7, 9])


def test_bad_tri_id_raises(mesh):
    with pytest.raises(IndexError):
        FaceSelection(mesh).pick(len(mesh.surface_tris))


def test_summary_text(mesh):
    sel = FaceSelection(mesh)
    assert sel.summary() == "Nothing selected"
    sel.pick(int(_tris_of(mesh, 1)[0]))
    assert sel.summary() == "1 face (16 triangles)"
    sel.pick(int(_tris_of(mesh, 0)[0]), additive=True)
    assert sel.summary() == "2 faces (24 triangles)"
