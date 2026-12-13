"""Mesh import. Owner: Kaden.  Spec: spec/SPEC-mesh-io.md"""
from __future__ import annotations

import warnings
from pathlib import Path

import meshio
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from fesolver.core.mesh_utils import tet_volumes, tri_areas_normals
from fesolver.core.types import FloatArray, IntArray, Mesh

_IGNORED_CELLS = {"vertex", "line", "triangle"}   # normal companions of a volume mesh


def load_mesh(path: str | Path, unit_scale: float = 1.0, segment_angle_deg: float = 30.0) -> Mesh:
    """Read a volume tet mesh (.msh/.vtk/.vtu/.inp/... via meshio) into a `Mesh`.

    `unit_scale` converts file units to metres (mm file -> 1e-3). Keeps only 4-node tets,
    drops unused nodes, fixes tet orientation and fills `surface_groups`: Gmsh's own CAD face
    ids when the file has them, otherwise a feature-angle segmentation.
    """
    path = Path(path)
    if path.suffix.lower() == ".stl":
        raise ValueError(
            f"{path.name} is an STL: a surface-only file. The solver needs a VOLUME mesh of "
            "tetrahedra (.msh, .vtk, .inp...). Mesh it first, see docs/MESHING.md.")
    if unit_scale <= 0:
        raise ValueError("unit_scale must be > 0 (use 1e-3 for a mesh in millimetres)")

    data = meshio.read(path)
    tet_blocks = [c for c in data.cells if c.type == "tetra"]
    if not tet_blocks:
        found = sorted({c.type for c in data.cells})
        raise ValueError(
            f"No 4-node tetrahedra in {path.name} (cell types found: {found}). "
            "Export a first-order tet mesh, see docs/MESHING.md.")
    unsupported = sorted({c.type for c in data.cells} - _IGNORED_CELLS - {"tetra"})
    if unsupported:
        warnings.warn(f"{path.name}: ignoring unsupported cell types {unsupported}", stacklevel=2)

    elements = np.concatenate([c.data for c in tet_blocks]).astype(np.int64)

    # drop nodes no tet uses (Gmsh files often carry extras) and renumber
    used = np.unique(elements)
    remap = np.full(len(data.points), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    nodes = np.asarray(data.points, dtype=np.float64)[used, :3] * unit_scale
    mesh = Mesh.from_tets(nodes, remap[elements])

    groups = _gmsh_face_ids(data, remap, mesh)
    if groups is None:
        groups = segment_surface(mesh.nodes, mesh.surface_tris, segment_angle_deg)
    return Mesh(mesh.nodes, mesh.elements, mesh.surface_tris, groups)


def _tri_keys(tris: IntArray, n_nodes: int) -> IntArray:
    s = np.sort(tris, axis=1).astype(np.int64)
    return (s[:, 0] * n_nodes + s[:, 1]) * n_nodes + s[:, 2]


def _gmsh_face_ids(data: meshio.Mesh, remap: IntArray, mesh: Mesh) -> IntArray | None:
    """Per-surface-triangle CAD face id from Gmsh's 'gmsh:geometrical' tags, or None."""
    tags = data.cell_data.get("gmsh:geometrical")
    if tags is None:
        return None
    tri_nodes, tri_tags = [], []
    for block, tag in zip(data.cells, tags, strict=True):
        if block.type == "triangle":
            tri_nodes.append(remap[block.data])
            tri_tags.append(np.asarray(tag, dtype=np.int64))
    if not tri_nodes:
        return None
    tri_nodes, tri_tags = np.concatenate(tri_nodes), np.concatenate(tri_tags)
    ok = (tri_nodes >= 0).all(axis=1)
    keys, tags_ok = _tri_keys(tri_nodes[ok], mesh.n_nodes), tri_tags[ok]
    order = np.argsort(keys)
    keys, tags_ok = keys[order], tags_ok[order]
    want = _tri_keys(mesh.surface_tris, mesh.n_nodes)
    pos = np.searchsorted(keys, want)
    pos[pos == len(keys)] = 0
    if not (keys[pos] == want).all():
        return None                      # some boundary triangles are untagged -> fall back
    _, compact = np.unique(tags_ok[pos], return_inverse=True)
    return compact.astype(np.int64)


def load_stl_surface(path: str | Path, unit_scale: float = 1.0) -> tuple[FloatArray, IntArray]:
    """Read the original STL for display/reference only -> (vertices (V,3) m, triangles (T,3)).

    `unit_scale` converts file units to metres (mm file -> 1e-3). ASCII or binary; corners
    repeated between facets are merged. This cannot be solved on: it has no volume elements.
    """
    path = Path(path)
    if path.suffix.lower() != ".stl":
        raise ValueError(f"{path.name} is not an STL file. Use load_mesh for volume meshes.")
    if unit_scale <= 0:
        raise ValueError("unit_scale must be > 0 (use 1e-3 for an STL in millimetres)")
    data = meshio.read(path, file_format="stl")
    tris = np.asarray(data.cells_dict.get("triangle", np.empty((0, 3))), dtype=np.int64)
    if not len(tris):
        raise ValueError(f"{path.name} contains no triangles.")
    vertices, index = np.unique(np.asarray(data.points, dtype=np.float64), axis=0,
                                return_inverse=True)
    return vertices * unit_scale, index.ravel()[tris].astype(np.int64)


def segment_surface(mesh_nodes: FloatArray, tris: IntArray, angle_deg: float = 30.0) -> IntArray:
    """Label surface triangles into CAD-like faces: neighbours sharing an edge join the same
    group when the angle between their normals is below `angle_deg`. Returns (K,) group ids.

    Limit: a coarsely meshed curved face (>= angle_deg per facet) will be split into pieces.
    """
    k, n = len(tris), len(mesh_nodes)
    if k == 0:
        return np.empty(0, dtype=np.int64)
    _, normals = tri_areas_normals(mesh_nodes, tris)
    edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    owner = np.tile(np.arange(k), 3)
    key = np.sort(edges, axis=1)
    key = key[:, 0].astype(np.int64) * n + key[:, 1]
    order = np.argsort(key, kind="stable")
    ks, ow = key[order], owner[order]
    same = ks[1:] == ks[:-1]
    a, b = ow[:-1][same], ow[1:][same]
    smooth = np.einsum("ij,ij->i", normals[a], normals[b]) >= np.cos(np.radians(angle_deg))
    a, b = a[smooth], b[smooth]
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(k, k))
    _, labels = connected_components(graph, directed=False)
    return labels.astype(np.int64)


def mesh_quality_report(mesh: Mesh) -> dict[str, float]:
    """Size and quality numbers for a mesh, to check it before solving.

    Keys: n_nodes, n_elements, min_volume and max_volume (signed, m^3), worst_aspect_ratio,
    n_inverted (elements with volume <= 0), n_orphan_nodes (nodes no element uses).
    Aspect ratio is longest edge / shortest altitude, scaled so a regular tet is 1; a flat
    element gives inf.
    """
    if not mesh.n_elements:
        raise ValueError("mesh has no elements")
    volumes = tet_volumes(mesh.nodes, mesh.elements)
    p = mesh.nodes[mesh.elements]                                       # (M, 4, 3)
    i, j = np.triu_indices(4, k=1)
    longest = np.linalg.norm(p[:, i] - p[:, j], axis=2).max(axis=1)
    faces = p[:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]]          # (M, 4, 3, 3)
    areas = 0.5 * np.linalg.norm(
        np.cross(faces[:, :, 1] - faces[:, :, 0], faces[:, :, 2] - faces[:, :, 0]), axis=2)
    # altitude = 3 V / A, so the shortest one stands on the largest face
    aspect = np.full(mesh.n_elements, np.inf)
    np.divide(np.sqrt(2 / 3) * longest * areas.max(axis=1), 3 * np.abs(volumes),
              out=aspect, where=volumes != 0)
    return {
        "n_nodes": mesh.n_nodes,
        "n_elements": mesh.n_elements,
        "min_volume": float(volumes.min()),
        "max_volume": float(volumes.max()),
        "worst_aspect_ratio": float(aspect.max()),
        "n_inverted": int(np.count_nonzero(volumes <= 0)),
        "n_orphan_nodes": int(mesh.n_nodes - len(np.unique(mesh.elements))),
    }
