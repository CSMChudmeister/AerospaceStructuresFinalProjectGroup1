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
