"""Tests for fesolver.viz (S1). Skipped automatically where pyvista is not installed (CI)."""
import numpy as np
import pytest

pv = pytest.importorskip("pyvista")
pv.OFF_SCREEN = True

from fesolver.testing import make_box_mesh, make_fake_results  # noqa: E402
from fesolver.viz import build_grid, show_mesh, show_results  # noqa: E402

VM = "Von Mises stress [Pa]"


@pytest.fixture
def mesh():
    return make_box_mesh()


@pytest.fixture
def results(mesh):
    return make_fake_results(mesh)


@pytest.fixture
def plotter():
    pl = pv.Plotter(off_screen=True)
    yield pl
    pl.close()


def _drawn_grid(plotter):
    """The single dataset show_results added to the plotter."""
    actors = [a for a in plotter.renderer.actors.values()
              if hasattr(a, "mapper") and getattr(a.mapper, "dataset", None) is not None]
    assert len(actors) == 1
    return actors[0].mapper.dataset


# ----------------------------------------------------------------------------- build_grid
def test_build_grid_matches_mesh(mesh):
    grid = build_grid(mesh)
    assert isinstance(grid, pv.UnstructuredGrid)
    assert grid.n_points == mesh.n_nodes
    assert grid.n_cells == mesh.n_elements
    assert np.all(grid.celltypes == pv.CellType.TETRA)
    np.testing.assert_array_equal(grid.points, mesh.nodes)


def test_build_grid_connectivity_matches_elements(mesh):
    grid = build_grid(mesh)
    np.testing.assert_array_equal(grid.cell_connectivity.reshape(-1, 4), mesh.elements)


def test_build_grid_volume_matches_box(mesh):
    # make_box_mesh default box is 1.0 x 0.1 x 0.1 m -> 0.01 m^3 (hand calc)
    assert build_grid(mesh).volume == pytest.approx(0.01, rel=1e-12)


# ----------------------------------------------------------------------------- show_results
def test_deform_scale_zero_is_undeformed(plotter, mesh, results):
    show_results(plotter, mesh, results, VM, deform_scale=0.0)
    np.testing.assert_array_equal(_drawn_grid(plotter).points, mesh.nodes)


@pytest.mark.parametrize("k", [1.0, 250.0])
def test_deform_scale_warps_by_displacement(plotter, mesh, results, k):
    show_results(plotter, mesh, results, VM, deform_scale=k)
    expected = mesh.nodes + k * results.displacement
    np.testing.assert_allclose(_drawn_grid(plotter).points, expected, rtol=0, atol=1e-12)


def test_scalars_and_colour_range(plotter, mesh, results):
    show_results(plotter, mesh, results, VM)
    grid = _drawn_grid(plotter)
    vm = results.von_mises_nodal
    np.testing.assert_allclose(grid.point_data[VM], vm)
    lo, hi = plotter.renderer.actors[next(iter(plotter.renderer.actors))].mapper.scalar_range
    assert (lo, hi) == pytest.approx((vm.min(), vm.max()))


def test_explicit_clim_is_used(plotter, mesh, results):
    show_results(plotter, mesh, results, VM, clim=(0.0, 100e6))
    actor = next(iter(plotter.renderer.actors.values()))
    assert actor.mapper.scalar_range == pytest.approx((0.0, 100e6))


def test_scalar_bar_title_has_units(plotter, mesh, results):
    show_results(plotter, mesh, results, VM)
    assert len(plotter.scalar_bars) == 1
    title = next(iter(plotter.scalar_bars.keys()))
    assert "[Pa]" in title


@pytest.mark.parametrize("field", ["Displacement magnitude [m]", "Displacement Z [m]"])
def test_every_scalar_field_plots(plotter, mesh, results, field):
    show_results(plotter, mesh, results, field)
    np.testing.assert_allclose(_drawn_grid(plotter).point_data[field],
                               results.scalar_fields()[field])


def test_unknown_field_raises(plotter, mesh, results):
    with pytest.raises(KeyError, match="Available"):
        show_results(plotter, mesh, results, "not a field")


def test_mesh_and_results_not_mutated(plotter, mesh, results):
    nodes0, disp0 = mesh.nodes.copy(), results.displacement.copy()
    show_results(plotter, mesh, results, VM, deform_scale=500.0)
    np.testing.assert_array_equal(mesh.nodes, nodes0)
    np.testing.assert_array_equal(results.displacement, disp0)


def test_offscreen_screenshot_not_blank(plotter, mesh, results):
    show_results(plotter, mesh, results, VM, deform_scale=100.0, show_edges=True)
    img = plotter.screenshot(return_img=True)
    assert img.ndim == 3 and img.shape[2] >= 3
    assert len(np.unique(img.reshape(-1, img.shape[2]), axis=0)) > 10   # more than a flat background


# ----------------------------------------------------------------------------- show_mesh
def test_show_mesh_draws_boundary_triangles_in_order(plotter, mesh):
    show_mesh(plotter, mesh)
    surf = _drawn_grid(plotter)
    assert isinstance(surf, pv.PolyData)
    # cell i of the drawn surface is mesh.surface_tris[i] -> picking can map cells to tri_ids
    assert surf.n_cells == len(mesh.surface_tris)
    np.testing.assert_array_equal(surf.regular_faces, mesh.surface_tris)
    np.testing.assert_array_equal(surf.points, mesh.nodes)


def test_show_mesh_box_surface_area(plotter, mesh):
    # 1.0 x 0.1 x 0.1 m box: 4 * (1.0*0.1) + 2 * (0.1*0.1) = 0.42 m^2 (hand calc)
    show_mesh(plotter, mesh)
    assert _drawn_grid(plotter).area == pytest.approx(0.42, rel=1e-12)


def test_show_mesh_carries_face_ids(plotter):
    from fesolver.mesh_io import segment_surface

    m = make_box_mesh()
    m = type(m)(m.nodes, m.elements, m.surface_tris,
                segment_surface(m.nodes, m.surface_tris))
    show_mesh(plotter, m)
    np.testing.assert_array_equal(_drawn_grid(plotter).cell_data["face id"], m.surface_groups)


def test_show_mesh_does_not_mutate(plotter, mesh):
    nodes0 = mesh.nodes.copy()
    show_mesh(plotter, mesh)
    _drawn_grid(plotter).points[:] += 1.0
    np.testing.assert_array_equal(mesh.nodes, nodes0)


# ----------------------------------------------------------------------------- picking (S3)
def _tri_normals(mesh, tri_ids):
    p = mesh.nodes[mesh.surface_tris[tri_ids]]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def test_highlight_tris_draws_only_those_triangles(plotter, mesh):
    from fesolver.viz import highlight_tris

    show_mesh(plotter, mesh)
    ids = np.array([3, 4, 10])
    highlight_tris(plotter, mesh, ids)
    hl = plotter.renderer.actors["highlight"]
    np.testing.assert_array_equal(hl.mapper.dataset.regular_faces, mesh.surface_tris[ids])
    assert not hl.GetPickable()                   # never steals clicks from the mesh


def test_highlight_tris_replaces_and_empty_removes(plotter, mesh):
    from fesolver.viz import highlight_tris

    show_mesh(plotter, mesh)
    highlight_tris(plotter, mesh, [1, 2])
    highlight_tris(plotter, mesh, [5])
    assert plotter.renderer.actors["highlight"].mapper.dataset.n_cells == 1
    highlight_tris(plotter, mesh, [])
    assert "highlight" not in plotter.renderer.actors
    assert "mesh" in plotter.renderer.actors


def test_pick_tri_hits_face_toward_camera(mesh):
    from fesolver.viz import pick_tri

    pl = pv.Plotter(off_screen=True, window_size=(400, 300))
    show_mesh(pl, mesh)
    pl.view_xy()                                  # camera on +z looking down at the top face
    pl.render()
    w, h = pl.window_size
    tri = pick_tri(pl, w // 2, h // 2)
    assert tri is not None
    np.testing.assert_allclose(_tri_normals(mesh, [tri])[0], [0, 0, 1], atol=1e-12)
    assert pick_tri(pl, 1, 1) is None             # corner: background
    pl.close()


def test_pick_tri_ignores_highlight_overlay(mesh):
    from fesolver.viz import highlight_tris, pick_tri

    pl = pv.Plotter(off_screen=True, window_size=(400, 300))
    show_mesh(pl, mesh)
    top = np.flatnonzero(np.isclose(_tri_normals(mesh, np.arange(len(mesh.surface_tris)))[:, 2], 1))
    highlight_tris(pl, mesh, top)
    pl.view_xy()
    pl.render()
    w, h = pl.window_size
    assert pick_tri(pl, w // 2, h // 2) in set(top.tolist())
    pl.close()


# ----------------------------------------------------------------------------- results panel (S6)
def test_show_results_names_its_actors(plotter, mesh, results):
    from fesolver.viz import show_results

    show_results(plotter, mesh, results, VM)
    assert "results" in plotter.renderer.actors
    show_results(plotter, mesh, results, VM, deform_scale=10.0)     # redraw replaces, no pile-up
    assert sum(1 for n in plotter.renderer.actors if n == "results") == 1
    assert len(plotter.scalar_bars) == 1


def test_auto_deform_scale_box_hand_calc(mesh, results):
    from fesolver.viz import auto_deform_scale

    # box diagonal sqrt(1.0^2 + 0.1^2 + 0.1^2) = sqrt(1.02) m; fake max |u| = 1e-3 m (tip).
    # Largest drawn displacement = 10 % of the diagonal -> scale = 0.1 * sqrt(1.02) / 1e-3.
    assert auto_deform_scale(mesh, results) == pytest.approx(100.0 * np.sqrt(1.02), rel=1e-12)
    assert auto_deform_scale(mesh, results, fraction=0.05) == pytest.approx(50.0 * np.sqrt(1.02),
                                                                            rel=1e-12)


def test_auto_deform_scale_zero_displacement_is_one(mesh, results):
    from fesolver.viz import auto_deform_scale

    results.displacement[:] = 0.0
    assert auto_deform_scale(mesh, results) == 1.0


def _probe_view(mesh, results, deform_scale):
    from fesolver.viz import show_results

    pl = pv.Plotter(off_screen=True, window_size=(400, 300))
    show_results(pl, mesh, results, VM, deform_scale=deform_scale)
    pl.view_xy()                                  # camera on +z: looking at the top face
    pl.render()
    return pl


@pytest.mark.parametrize("k", [0.0, 20.0])
def test_probe_node_hits_top_face_node(mesh, results, k):
    from fesolver.viz import probe_node

    pl = _probe_view(mesh, results, k)
    w, h = pl.window_size
    node = probe_node(pl, w // 2, h // 2)
    assert node is not None and 0 <= node < mesh.n_nodes
    assert mesh.nodes[node, 2] == pytest.approx(mesh.nodes[:, 2].max())     # a top-face node
    # the middle of the screen is mid-span: the node is near x = 0.5 m (box mesh spacing 0.25 m)
    assert abs(mesh.nodes[node, 0] - 0.5) <= 0.25 + 1e-12
    assert probe_node(pl, 1, 1) is None           # background
    pl.close()


def test_probe_node_without_results_is_none(plotter, mesh):
    from fesolver.viz import probe_node

    show_mesh(plotter, mesh)
    assert probe_node(plotter, 10, 10) is None


def test_mark_probe_replaces_marker(plotter, mesh, results):
    from fesolver.viz import mark_probe

    show_results(plotter, mesh, results, VM, deform_scale=50.0)
    tip = int(np.argmax(mesh.nodes[:, 0] + mesh.nodes[:, 2]))      # a node at x = 1, z = top
    mark_probe(plotter, 0, "first")
    mark_probe(plotter, tip, "second")
    pts = plotter.renderer.actors["probe-points"].mapper.dataset.points
    # the marker sits on the DEFORMED node: nodes + 50 * u (fake tip u_z = -1e-3 m)
    np.testing.assert_allclose(pts[0], mesh.nodes[tip] + 50.0 * results.displacement[tip],
                               atol=1e-12)
    assert pts[0][2] == pytest.approx(0.1 - 0.05)
    probes = [n for n in plotter.renderer.actors if n.startswith("probe")]
    assert sorted(probes) == ["probe-labels", "probe-points"]     # one marker, not two
    mark_probe(plotter, None)
    assert not any(n.startswith("probe") for n in plotter.renderer.actors)
