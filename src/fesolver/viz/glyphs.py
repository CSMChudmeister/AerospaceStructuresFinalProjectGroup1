"""Support symbols and load arrows drawn over the mesh. Owner: Shanko.  Spec: spec/SPEC-viz.md

`*_glyph_seeds` are pure numpy (testable without pyvista): they return where each symbol sits
and which unit direction it points. `add_support_glyphs` / `add_force_arrows` draw them.

Conventions (SolidWorks-like):
  * support: one green cone per fixed axis at each selected node, tip on the node, pointing
    into the body along that axis;
  * force: one arrow per selected node, tip on the node, along the force;
  * pressure: one arrow per selected triangle centroid, tip on the surface, along -normal for
    positive pressure (pushing INTO the body, as `PressureLoad` defines it);
  * gravity: one arrow at the centre of the bounding box, along the acceleration.
Glyph length is `glyph_size(mesh)`, independent of the load magnitude.
"""
from __future__ import annotations

import numpy as np

from fesolver.core.types import (
    FixedSupport,
    FloatArray,
    ForceLoad,
    GravityLoad,
    IntArray,
    Mesh,
    PressureLoad,
    Selection,
)

MAX_GLYPHS = 400            # per condition; more just clutters the view and slows rendering
GLYPH_FRACTION = 0.05       # glyph length as a fraction of the bounding-box diagonal

COLORS = {"supports": "green", "force": "magenta", "pressure": "red", "gravity": "purple"}
_LOAD_KIND = {ForceLoad: "force", PressureLoad: "pressure", GravityLoad: "gravity"}


def glyph_size(mesh: Mesh) -> float:
    """Glyph length in metres: 5 % of the mesh bounding-box diagonal."""
    lo, hi = mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)
    return GLYPH_FRACTION * float(np.linalg.norm(hi - lo))


def _cap(n: int, max_points: int) -> IntArray:
    """Evenly spaced indices into range(n), at most `max_points` of them."""
    if n <= max_points:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_points).round().astype(np.int64))


def _tri_normals(mesh: Mesh, tri_ids: IntArray) -> FloatArray:
    """Area-weighted (unnormalised, = 2*area*n) outward normals of the given surface tris."""
    p = mesh.nodes[mesh.surface_tris[tri_ids]]
    return np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])


def _selected_nodes(mesh: Mesh, sel: Selection) -> IntArray:
    tri_nodes = mesh.surface_tris[np.asarray(sel.tri_ids, dtype=np.int64)].ravel()
    return np.union1d(tri_nodes, np.asarray(sel.node_ids, dtype=np.int64)).astype(np.int64)


def support_glyph_seeds(mesh: Mesh, support: FixedSupport, max_points: int = MAX_GLYPHS
                        ) -> tuple[FloatArray, FloatArray]:
    """(points (P, 3), unit directions (P, 3)) of the cones for one support.

    Cone directions point into the body: along -sign(n_a) * e_a, where n is the node's
    area-averaged outward normal over the selected triangles (or over the whole surface for
    `node_ids` nodes not on a selected triangle). Where n_a is ~0 the cone points along -e_a.
    """
    nodes = _selected_nodes(mesh, support.selection)
    nodes = nodes[_cap(len(nodes), max_points)]

    tri_ids = np.asarray(support.selection.tri_ids, dtype=np.int64)
    if tri_ids.size == 0:
        tri_ids = np.arange(len(mesh.surface_tris))
    normal = np.zeros((mesh.n_nodes, 3))
    np.add.at(normal, mesh.surface_tris[tri_ids].ravel(),
              np.repeat(_tri_normals(mesh, tri_ids), 3, axis=0))
    n = normal[nodes]
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, norm, out=np.zeros_like(n), where=norm > 0)

    pts, dirs = [], []
    for a in range(3):
        if not support.fixed[a]:
            continue
        sign = np.where(np.abs(n[:, a]) > 1e-6, -np.sign(n[:, a]), -1.0)
        d = np.zeros((len(nodes), 3))
        d[:, a] = sign
        pts.append(mesh.nodes[nodes])
        dirs.append(d)
    if not pts:
        return np.empty((0, 3)), np.empty((0, 3))
    return np.concatenate(pts), np.concatenate(dirs)


def load_glyph_seeds(mesh: Mesh, load, max_points: int = MAX_GLYPHS
                     ) -> tuple[FloatArray, FloatArray]:
    """(points (P, 3), unit directions (P, 3)) of the arrows for one load (tips at points)."""
    if isinstance(load, GravityLoad):
        g = np.asarray(load.acceleration, dtype=np.float64)
        centre = 0.5 * (mesh.nodes.min(axis=0) + mesh.nodes.max(axis=0))
        return centre[None, :], (g / np.linalg.norm(g))[None, :]
    if isinstance(load, ForceLoad):
        nodes = _selected_nodes(mesh, load.selection)
        nodes = nodes[_cap(len(nodes), max_points)]
        f = np.asarray(load.force, dtype=np.float64)
        return mesh.nodes[nodes], np.tile(f / np.linalg.norm(f), (len(nodes), 1))
    if isinstance(load, PressureLoad):
        tri_ids = np.asarray(load.selection.tri_ids, dtype=np.int64)
        tri_ids = tri_ids[_cap(len(tri_ids), max_points)]
        centroids = mesh.nodes[mesh.surface_tris[tri_ids]].mean(axis=1)
        n = _tri_normals(mesh, tri_ids)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        return centroids, -np.sign(load.pressure) * n
    raise TypeError(f"not a load: {type(load).__name__}")


# ----------------------------------------------------------------------------- drawing
def _draw(plotter, name: str, pts: list[FloatArray], dirs: list[FloatArray], geom,
          size: float) -> None:
    import pyvista as pv

    if not pts or sum(len(p) for p in pts) == 0:
        plotter.remove_actor(name, render=False)
        return
    seeds = pv.PolyData(np.concatenate(pts))
    seeds.point_data["dir"] = np.concatenate(dirs)
    glyphs = seeds.glyph(orient="dir", scale=False, factor=size, geom=geom)
    plotter.add_mesh(glyphs, color=COLORS[name.removeprefix("glyphs-")], name=name,
                     pickable=False, reset_camera=False, render=False, lighting=True)


def _cone():
    """Unit-length cone along +x with its tip at the origin."""
    import pyvista as pv

    return pv.Cone(center=(-0.5, 0.0, 0.0), direction=(1.0, 0.0, 0.0), height=1.0,
                   radius=0.3, resolution=12)


def _arrow():
    """Unit-length arrow along +x with its tip at the origin."""
    import pyvista as pv

    return pv.Arrow(start=(-1.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0), scale=1.0)


def add_support_glyphs(plotter, mesh: Mesh, supports: list[FixedSupport]) -> None:
    """Draw every support as green cones (actor "glyphs-supports"; replaces the old one).

    An empty list removes the actor. The glyphs are not pickable, so face picking still works.
    """
    pts, dirs = [], []
    for s in supports:
        p, d = support_glyph_seeds(mesh, s)
        pts.append(p)
        dirs.append(d)
    _draw(plotter, "glyphs-supports", pts, dirs, _cone(), glyph_size(mesh))


def add_force_arrows(plotter, mesh: Mesh, loads: list) -> None:
    """Draw loads as arrows, one actor per type: "glyphs-force", "glyphs-pressure",
    "glyphs-gravity" (each replaced; a type with no loads is removed). Not pickable."""
    by_kind: dict[str, tuple[list, list]] = {k: ([], []) for k in _LOAD_KIND.values()}
    for load in loads:
        p, d = load_glyph_seeds(mesh, load)
        pts, dirs = by_kind[_LOAD_KIND[type(load)]]
        pts.append(p)
        dirs.append(d)
    size = glyph_size(mesh)
    for kind, (pts, dirs) in by_kind.items():
        geom = _arrow()
        # gravity: one bigger arrow so it reads as a body force, not a surface load
        _draw(plotter, f"glyphs-{kind}", pts, dirs, geom, 3 * size if kind == "gravity" else size)
