"""PyVista rendering (SolidWorks-style contour plots). Owner: Shanko.  Spec: spec/SPEC-viz.md"""
from __future__ import annotations

from fesolver.core.types import Mesh, Results


def build_grid(mesh: Mesh):
    """Mesh -> pyvista.UnstructuredGrid of tets (import pyvista lazily inside)."""
    raise NotImplementedError("owner: Shanko")


def show_results(plotter, mesh: Mesh, results: Results, field: str,
                 deform_scale: float = 1.0, show_edges: bool = False, clim=None) -> None:
    """Draw `results.scalar_fields()[field]` on the (optionally warped) mesh with a scalar bar,
    rainbow/jet-style colormap, on ANY pyvista/pyvistaqt plotter (so the GUI can embed it)."""
    raise NotImplementedError("owner: Shanko")
