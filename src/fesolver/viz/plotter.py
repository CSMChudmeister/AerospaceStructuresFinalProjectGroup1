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

    plotter.add_mesh(
        grid, scalars=field, cmap="jet", show_edges=show_edges, clim=clim,
        scalar_bar_args={"title": field, "fmt": "%.3e", "vertical": True,
                         "position_x": 0.80, "position_y": 0.10, "width": 0.08, "height": 0.75},
    )
    plotter.add_text(f"max: {smax:.4g}\nmin: {smin:.4g}\ndeformation scale: {deform_scale:g}",
                     position="upper_left", font_size=10)
