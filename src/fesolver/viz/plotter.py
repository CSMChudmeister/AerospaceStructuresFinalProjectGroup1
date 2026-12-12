"""PyVista rendering (SolidWorks-style contour plots). Owner: Shanko.  Spec: spec/SPEC-viz.md"""
from __future__ import annotations

import numpy as np

from fesolver.core.types import Mesh, Results

_VTK_TETRA = 10  # vtkCellType VTK_TETRA (== pyvista.CellType.TETRA)


def build_grid(mesh: Mesh):
    """Convert a tet4 `Mesh` to a `pyvista.UnstructuredGrid`.

    Args:
        mesh: nodes (N, 3) in metres, elements (M, 4) 0-based node indices.

    Returns:
        UnstructuredGrid with N points (a copy of `mesh.nodes`) and M TETRA cells, in the same
        node/element order as the mesh, so nodal arrays of shape (N,) attach directly.
    """
    import pyvista as pv

    m = mesh.n_elements
    cells = np.hstack([np.full((m, 1), 4, dtype=np.int64), mesh.elements]).ravel()
    celltypes = np.full(m, _VTK_TETRA, dtype=np.uint8)
    return pv.UnstructuredGrid(cells, celltypes, mesh.nodes.copy())


def show_mesh(plotter, mesh: Mesh, show_edges: bool = True, color: str = "lightgray") -> None:
    """Draw the undeformed boundary surface of a mesh on an existing plotter.

    The drawn `PolyData` has one triangle cell per `mesh.surface_tris` row, in the same order,
    so a picked cell id IS a `Selection.tri_ids` entry. When the mesh has `surface_groups`, they
    are attached as cell data "face id" (for face picking in the GUI).

    Args:
        plotter: pyvista/pyvistaqt plotter to draw into (never created, shown or closed here).
        mesh: nodes (N, 3) m, surface_tris (K, 3) outward triangles.
        show_edges: draw triangle edges.
        color: surface colour.
    """
    import pyvista as pv

    k = len(mesh.surface_tris)
    faces = np.hstack([np.full((k, 1), 3, dtype=np.int64), mesh.surface_tris]).ravel()
    surf = pv.PolyData(mesh.nodes.copy(), faces)
    if mesh.surface_groups is not None:
        surf.cell_data["face id"] = np.asarray(mesh.surface_groups)
    plotter.add_mesh(surf, color=color, show_edges=show_edges, scalars=None,
                     name="mesh", pickable=True)


def highlight_tris(plotter, mesh: Mesh, tri_ids, color: str = "orange") -> None:
    """Draw the selected surface triangles on top of the mesh (replaces any earlier highlight).

    Args:
        plotter: pyvista/pyvistaqt plotter that already shows the mesh (`show_mesh`).
        mesh: nodes (N, 3) m, surface_tris (K, 3).
        tri_ids: indices into `mesh.surface_tris`; empty removes the highlight.
        color: highlight colour.

    The overlay is not pickable, so clicks always reach the mesh underneath.
    """
    import pyvista as pv

    tri_ids = np.asarray(tri_ids, dtype=np.int64).ravel()
    if tri_ids.size == 0:
        plotter.remove_actor("highlight", render=False)
        return
    tris = mesh.surface_tris[tri_ids]
    faces = np.hstack([np.full((len(tris), 1), 3, dtype=np.int64), tris]).ravel()
    overlay = pv.PolyData(mesh.nodes.copy(), faces)
    actor = plotter.add_mesh(overlay, color=color, show_edges=True, edge_color="darkred",
                             name="highlight", pickable=False, reset_camera=False,
                             render=False)
    # draw slightly in front of the coplanar mesh so it is not z-fought away
    mapper = actor.GetMapper()
    mapper.SetResolveCoincidentTopologyToPolygonOffset()
    mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-1.0, -1.0)


def pick_tri(plotter, x: int, y: int) -> int | None:
    """Surface triangle under display pixel (x, y), or None if the mesh is not there.

    (x, y) are VTK display coordinates: pixels from the BOTTOM-left of the render window.
    Only the actor drawn by `show_mesh` is considered, and its cell id is the index into
    `mesh.surface_tris`.
    """
    from vtkmodules.vtkRenderingCore import vtkCellPicker

    mesh_actor = plotter.renderer.actors.get("mesh")
    if mesh_actor is None:
        return None
    picker = vtkCellPicker()
    picker.SetTolerance(0.0005)
    picker.PickFromListOn()
    picker.AddPickList(mesh_actor)
    if not picker.Pick(x, y, 0, plotter.renderer):
        return None
    cell = picker.GetCellId()
    return None if cell < 0 else int(cell)


def show_results(plotter, mesh: Mesh, results: Results, field: str,
                 deform_scale: float = 1.0, show_edges: bool = False, clim=None) -> None:
    """Draw a nodal result field as a contour plot on an existing plotter.

    Works on any pyvista `Plotter` or pyvistaqt `QtInteractor`; this function never creates,
    shows or closes a plotter, so the GUI can embed it.

    Args:
        plotter: pyvista/pyvistaqt plotter to draw into.
        mesh: the analysed mesh (nodes (N, 3) m, elements (M, 4)).
        results: solver/post output; `results.displacement` is (N, 3) m.
        field: a key of `results.scalar_fields()` (label includes units, e.g.
            "Von Mises stress [Pa]"); the values are (N,) nodal scalars.
        deform_scale: shape is drawn at `nodes + deform_scale * displacement` (dimensionless
            magnification; 0 draws the undeformed shape exactly).
        show_edges: draw element edges.
        clim: (min, max) colour range in the field's units; default is the field's own range.

    Raises:
        KeyError: if `field` is not one of `results.scalar_fields()`.
    """
    fields = results.scalar_fields()
    if field not in fields:
        raise KeyError(f"Unknown result field {field!r}. Available: {list(fields)}")
    scalars = np.asarray(fields[field], dtype=np.float64)
    if scalars.shape != (mesh.n_nodes,):
        raise ValueError(f"field {field!r} has shape {scalars.shape}, expected ({mesh.n_nodes},)")

    grid = build_grid(mesh)
    grid.points = mesh.nodes + float(deform_scale) * results.displacement
    grid.point_data[field] = scalars

    smin, smax = float(scalars.min()), float(scalars.max())
    if clim is None:
        clim = (smin, smax) if smax > smin else (smin - 0.5, smax + 0.5)

    # Named actors: drawing again (new field, scale or range) replaces them instead of piling up.
    # The scalar bar is keyed by its title, so drop any bar left by a previous field.
    for title in list(plotter.scalar_bars.keys()):
        plotter.remove_scalar_bar(title, render=False)
    plotter.add_mesh(
        grid, scalars=field, cmap="jet", show_edges=show_edges, clim=clim, name="results",
        reset_camera=False, render=False,
        scalar_bar_args={"title": field, "fmt": "%.3e", "vertical": True,
                         "position_x": 0.80, "position_y": 0.10, "width": 0.08, "height": 0.75},
    )
    plotter.add_text(f"max: {smax:.4g}\nmin: {smin:.4g}\ndeformation scale: {deform_scale:g}",
                     position="upper_left", font_size=10, name="results-info")


def auto_deform_scale(mesh: Mesh, results: Results, fraction: float = 0.1) -> float:
    """Deformation magnification that draws the largest displacement at `fraction` of the
    model's bounding-box diagonal (like SolidWorks' automatic deformation scale).

    Returns 1.0 when nothing moves (or the mesh has no extent), so true scale is shown.
    """
    umax = float(np.max(np.linalg.norm(results.displacement, axis=1), initial=0.0))
    diag = float(np.linalg.norm(np.ptp(mesh.nodes, axis=0)))
    if umax <= 0.0 or diag <= 0.0 or not np.isfinite(umax):
        return 1.0
    return fraction * diag / umax


def probe_node(plotter, x: int, y: int) -> int | None:
    """Mesh node nearest the click at display pixel (x, y) on the results contour.

    (x, y) are VTK display coordinates (pixels from the BOTTOM-left). Only the actor drawn by
    `show_results` is considered; its points are the mesh nodes in order (deformed), so the
    returned id indexes `mesh.nodes` and every `results.scalar_fields()` array.
    Returns None for background or when no results are drawn.
    """
    from vtkmodules.vtkRenderingCore import vtkCellPicker

    actor = plotter.renderer.actors.get("results")
    if actor is None:
        return None
    picker = vtkCellPicker()
    picker.SetTolerance(0.0005)
    picker.PickFromListOn()
    picker.AddPickList(actor)
    if not picker.Pick(x, y, 0, plotter.renderer):
        return None
    node = picker.GetPointId()        # the picked cell's point closest to the hit position
    return None if node < 0 else int(node)


def mark_probe(plotter, node: int | None, text: str = "") -> None:
    """Show a labelled marker on mesh node `node` of the drawn (deformed) results contour.

    `node` indexes `mesh.nodes`; None (or no contour drawn) removes the marker. pyvista draws
    it as two actors, "probe-points" and "probe-labels".
    """
    actor = plotter.renderer.actors.get("results")
    if node is None or actor is None:
        for name in ("probe-points", "probe-labels"):
            plotter.remove_actor(name, render=False)
        return
    # The contour's mapper is fed by a pyvista pipeline filter whose output is only filled when
    # it runs, so run it rather than trusting a stale (possibly empty) dataset.
    mapper = actor.GetMapper()
    if mapper.GetInputAlgorithm() is not None:
        mapper.GetInputAlgorithm().Update()
    from vtkmodules.util.numpy_support import vtk_to_numpy

    points = vtk_to_numpy(mapper.GetInput().GetPoints().GetData())
    point = np.array(points[int(node)], dtype=np.float64)     # deformed position, copied
    plotter.add_point_labels(point.reshape(1, 3), [text],
                             name="probe", point_size=12, point_color="black",
                             shape_opacity=0.8, always_visible=True, render_points_as_spheres=True,
                             reset_camera=False, render=False)
