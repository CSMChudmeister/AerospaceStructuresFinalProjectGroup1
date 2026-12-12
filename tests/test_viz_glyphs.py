"""Tests for support/load glyphs (S4). The seed helpers are pure numpy and run in CI; the
drawing tests need pyvista and skip without it."""
import numpy as np
import pytest

from fesolver.core.types import FixedSupport, ForceLoad, GravityLoad, Mesh, PressureLoad, Selection
from fesolver.testing import make_box_mesh
from fesolver.viz.glyphs import glyph_size, load_glyph_seeds, support_glyph_seeds

# box is [0,1] x [0,0.1] x [0,0.1] m


@pytest.fixture
def mesh():
    return make_box_mesh()


def _tris_on(mesh, axis, value):
    """Surface triangles whose three nodes all lie on the plane x_axis = value."""
    on = np.isclose(mesh.nodes[mesh.surface_tris][:, :, axis], value).all(axis=1)
    return np.flatnonzero(on)


def _nodes_of(mesh, tri_ids):
    return np.unique(mesh.surface_tris[tri_ids])


def test_glyph_size_is_fraction_of_diagonal(mesh):
    diag = np.sqrt(1.0 + 0.01 + 0.01)             # hand calc
    assert glyph_size(mesh) == pytest.approx(0.05 * diag, rel=1e-12)


def test_fixed_support_one_cone_per_node_and_axis(mesh):
    tris = _tris_on(mesh, 0, 0.0)                  # the x = 0 end, outward normal -x
    pts, dirs = support_glyph_seeds(mesh, FixedSupport("s", Selection(tri_ids=tris)))
    n = len(_nodes_of(mesh, tris))
    assert pts.shape == (3 * n, 3) and dirs.shape == (3 * n, 3)
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1.0)
    # every cone points along a global axis
    assert np.all(np.isclose(np.abs(dirs), 1.0).sum(axis=1) == 1)
    # the x cones point INTO the body (+x) because the face's outward normal is -x
    xcones = dirs[np.isclose(np.abs(dirs[:, 0]), 1.0)]
    np.testing.assert_allclose(xcones, np.tile([1.0, 0.0, 0.0], (n, 1)))


def test_roller_only_fixed_axes(mesh):
    tris = _tris_on(mesh, 2, 0.0)                  # bottom face z = 0, outward -z
    roller = FixedSupport("r", Selection(tri_ids=tris), fixed=(False, False, True))
    pts, dirs = support_glyph_seeds(mesh, roller)
    assert len(pts) == len(_nodes_of(mesh, tris))
    np.testing.assert_allclose(dirs, np.tile([0.0, 0.0, 1.0], (len(pts), 1)))
    np.testing.assert_allclose(pts[:, 2], 0.0)


def test_force_arrows_at_nodes_along_force(mesh):
    tris = _tris_on(mesh, 2, 0.1)                  # top face
    pts, dirs = load_glyph_seeds(mesh, ForceLoad("f", Selection(tri_ids=tris), (0, 0, -1000.0)))
    np.testing.assert_array_equal(np.sort(pts, axis=0),
                                  np.sort(mesh.nodes[_nodes_of(mesh, tris)], axis=0))
    np.testing.assert_allclose(dirs, np.tile([0.0, 0.0, -1.0], (len(pts), 1)))


def test_force_on_node_ids(mesh):
    sel = Selection(node_ids=np.array([0, 5]))
    pts, dirs = load_glyph_seeds(mesh, ForceLoad("f", sel, (3.0, 4.0, 0.0)))
    np.testing.assert_allclose(pts, mesh.nodes[[0, 5]])
    np.testing.assert_allclose(dirs, [[0.6, 0.8, 0.0]] * 2)


@pytest.mark.parametrize("p, expected_z", [(1e5, -1.0), (-1e5, 1.0)])
def test_pressure_arrows_at_centroids_into_body_when_positive(mesh, p, expected_z):
    tris = _tris_on(mesh, 2, 0.1)                  # top face, outward normal +z
    pts, dirs = load_glyph_seeds(mesh, PressureLoad("p", Selection(tri_ids=tris), p))
    np.testing.assert_allclose(pts, mesh.nodes[mesh.surface_tris[tris]].mean(axis=1))
    np.testing.assert_allclose(dirs, np.tile([0.0, 0.0, expected_z], (len(tris), 1)), atol=1e-12)


def test_gravity_one_arrow_at_centre(mesh):
    pts, dirs = load_glyph_seeds(mesh, GravityLoad(acceleration=(0.0, -9.81, 0.0)))
    np.testing.assert_allclose(pts, [[0.5, 0.05, 0.05]])
    np.testing.assert_allclose(dirs, [[0.0, -1.0, 0.0]])


def test_seeds_are_capped(mesh):
    every = np.arange(len(mesh.surface_tris))
    pts, _ = load_glyph_seeds(mesh, PressureLoad("p", Selection(tri_ids=every), 1.0),
                              max_points=10)
    assert len(pts) == 10
    pts, _ = support_glyph_seeds(mesh, FixedSupport("s", Selection(tri_ids=every)),
                                 max_points=10)
    assert len(pts) == 3 * 10


def test_single_tet_corner_gives_finite_directions():
    m = Mesh.from_tets(np.eye(4)[:, :3] + 0.0, np.array([[0, 1, 2, 3]]))
    pts, dirs = support_glyph_seeds(m, FixedSupport("s", Selection(node_ids=np.array([0]))))
    assert len(pts) == 3 and np.all(np.isfinite(dirs))


# ----------------------------------------------------------------------------- drawing
@pytest.fixture
def plotter():
    pv = pytest.importorskip("pyvista")
    pv.OFF_SCREEN = True
    pl = pv.Plotter(off_screen=True)
    yield pl
    pl.close()


def test_draw_glyphs_adds_named_actors_and_replaces(plotter, mesh):
    from fesolver.viz import add_force_arrows, add_support_glyphs

    top = Selection(tri_ids=_tris_on(mesh, 2, 0.1))
    end = Selection(tri_ids=_tris_on(mesh, 0, 0.0))
    add_support_glyphs(plotter, mesh, [FixedSupport("s", end)])
    add_force_arrows(plotter, mesh, [ForceLoad("f", top, (0, 0, -1.0)),
                                     PressureLoad("p", top, 1.0), GravityLoad()])
    names = set(plotter.renderer.actors)
    assert {"glyphs-supports", "glyphs-force", "glyphs-pressure", "glyphs-gravity"} <= names
    for name in ("glyphs-supports", "glyphs-force"):
        assert not plotter.renderer.actors[name].GetPickable()

    # force arrows end ON the top surface and sit above it
    bounds = plotter.renderer.actors["glyphs-force"].mapper.dataset.bounds
    assert bounds[4] == pytest.approx(0.1, abs=1e-6)     # glyph points are float32
    assert bounds[5] == pytest.approx(0.1 + glyph_size(mesh), rel=1e-6)

    # redraw with fewer conditions removes stale actors
    add_support_glyphs(plotter, mesh, [])
    add_force_arrows(plotter, mesh, [ForceLoad("f", top, (0, 0, -1.0))])
    names = set(plotter.renderer.actors)
    assert "glyphs-supports" not in names
    assert "glyphs-force" in names
    assert "glyphs-pressure" not in names and "glyphs-gravity" not in names
