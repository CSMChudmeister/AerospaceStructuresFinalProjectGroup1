"""Mesh a flat extruded part (constant outline along z) from its STL, for bending in z.

    python examples/mesh_extruded_stl.py examples/data/Simple_Beam.STL examples/data/Simple_Beam.msh

Needs `pip install gmsh`. Lengths are in the STL's units. Gmsh extrudes the STL's exact outline in
`--layers` layers. Tet4 elements are too stiff in bending, so the mesh is short along x (`--size`)
and fine through the thickness, and `--stretch` times coarser across the width (y) to save elements.
"""
from __future__ import annotations

import argparse

import gmsh
import meshio
import numpy as np

from fesolver.mesh_io import load_stl_surface


def outline_loops(verts: np.ndarray, tris: np.ndarray) -> list[np.ndarray]:
    """Ordered (x, y) boundary loops of the bottom face, outer loop first."""
    z = verts[:, 2]
    if not np.all(np.isclose(z, z.min()) | np.isclose(z, z.max())):
        raise ValueError("The part is not a plain extrusion along z.")
    bottom = tris[np.isclose(z[tris], z.min()).all(axis=1)]
    edges = np.concatenate([bottom[:, [0, 1]], bottom[:, [1, 2]], bottom[:, [2, 0]]]).tolist()
    reverse = {(b, a) for a, b in edges}
    following = {a: b for a, b in edges if (a, b) not in reverse}
    loops = []
    while following:
        start = node = next(iter(following))
        loop = []
        while True:
            loop.append(node)
            node = following.pop(node)
            if node == start:
                break
        p = verts[loop][:, :2]
        d1, d2 = p - np.roll(p, 1, axis=0), np.roll(p, -1, axis=0) - p
        cross = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        lengths = np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1)
        loops.append(p[cross > 1e-9 * lengths])                  # drop points on straight lines
    return sorted(loops, key=lambda p: -np.ptp(p, axis=0).prod())


def side_faces(loops: list[np.ndarray], angle_deg: float = 30.0):
    """Outline segments (start, end) and a face id for each, starting at 3.

    Neighbours that turn less than the angle share a face; flat ends (x = min or max) stand alone.
    """
    starts = np.concatenate(loops)
    ends = np.concatenate([np.roll(p, -1, axis=0) for p in loops])
    direction = (ends - starts) / np.linalg.norm(ends - starts, axis=1)[:, None]
    x0, x1 = starts[:, 0].min(), starts[:, 0].max()
    flat_end = np.isclose(starts[:, 0], ends[:, 0]) & (
        np.isclose(starts[:, 0], x0) | np.isclose(starts[:, 0], x1))
    face, first = np.arange(len(starts)), 0
    for p in loops:
        for i in range(first, first + len(p)):
            j = first + (i - first + 1) % len(p)
            smooth = direction[i] @ direction[j] > np.cos(np.radians(angle_deg))
            if smooth and not flat_end[i] and not flat_end[j]:
                face[face == face[j]] = face[i]
        first += len(p)
    return starts, ends, np.unique(face, return_inverse=True)[1] + 3


def mesh_extrusion(stl: str, out: str, size: float, layers: int, stretch: float) -> None:
    verts, tris = load_stl_surface(stl)
    z0, z1 = verts[:, 2].min(), verts[:, 2].max()
    loops = outline_loops(verts, tris)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        geo, curve_loops = gmsh.model.geo, []
        for p in loops:                                  # mesh with y squeezed, undone below
            pts = [geo.addPoint(x, y / stretch, z0, size) for x, y in p]
            curve_loops.append(geo.addCurveLoop(
                [geo.addLine(a, b) for a, b in zip(pts, pts[1:] + pts[:1], strict=True)]))
        geo.extrude([(2, geo.addPlaneSurface(curve_loops))], 0, 0, z1 - z0, [layers])
        geo.synchronize()
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.model.mesh.generate(3)
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        row = np.zeros(int(tags.max()) + 1, dtype=int)
        row[tags.astype(int)] = np.arange(len(tags))
        tets = row[gmsh.model.mesh.getElementsByType(4)[1].astype(int)].reshape(-1, 4)
        surf = row[gmsh.model.mesh.getElementsByType(2)[1].astype(int)].reshape(-1, 3)
    finally:
        gmsh.finalize()
    xyz = xyz.reshape(-1, 3) * [1.0, stretch, 1.0]

    # face ids: 1 bottom, 2 top, then the sides by nearest outline segment
    z, centre = xyz[surf][:, :, 2], xyz[surf].mean(axis=1)[:, :2]
    ids = np.where(np.isclose(z, z0).all(axis=1), 1, np.where(np.isclose(z, z1).all(axis=1), 2, 0))
    starts, ends, face = side_faces(loops)
    side = np.flatnonzero(ids == 0)
    along = ends - starts
    rel = centre[side, None] - starts
    frac = np.clip(np.einsum("sij,ij->si", rel, along) / (along**2).sum(axis=1), 0, 1)
    ids[side] = face[np.linalg.norm(rel - frac[..., None] * along, axis=2).argmin(axis=1)]

    tags_out = [ids.astype(np.int32), np.ones(len(tets), dtype=np.int32)]
    meshio.write(out, meshio.Mesh(
        xyz, [("triangle", surf.astype(np.int32)), ("tetra", tets.astype(np.int32))],
        cell_data={"gmsh:physical": tags_out, "gmsh:geometrical": tags_out}),
        file_format="gmsh22", binary=True)
    print(f"{out}: {len(xyz)} nodes, {len(tets)} tets, {ids.max()} faces")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("stl")
    ap.add_argument("out")
    ap.add_argument("--size", type=float, default=25.0, help="element size along x (default 25)")
    ap.add_argument("--layers", type=int, default=10, help="layers through z (default 10)")
    ap.add_argument("--stretch", type=float, default=4.0, help="y size / x size (default 4)")
    a = ap.parse_args()
    mesh_extrusion(a.stl, a.out, a.size, a.layers, a.stretch)
