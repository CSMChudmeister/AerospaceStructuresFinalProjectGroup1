"""Small, dependency-free mesh helpers shared by every module. Owner: Kaden."""
from __future__ import annotations

import numpy as np


def tet_volumes(nodes: np.ndarray, elements: np.ndarray) -> np.ndarray:
    """Signed volume of each linear tet (positive = right-handed node order)."""
    p = nodes[elements]
    a, b, c = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]
    return np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0


def fix_orientation(nodes: np.ndarray, elements: np.ndarray) -> np.ndarray:
    """Return a copy of `elements` with every tet reordered to positive volume."""
    out = elements.copy()
    neg = tet_volumes(nodes, out) < 0
    out[neg, 1], out[neg, 2] = elements[neg, 2], elements[neg, 1]
    return out


def extract_surface_tris(elements: np.ndarray) -> np.ndarray:
    """Boundary triangles (faces used by exactly one tet), outward-oriented.

    Assumes every tet has positive volume (see `fix_orientation`).
    """
    faces = np.concatenate(
        [elements[:, [0, 2, 1]], elements[:, [0, 1, 3]],
         elements[:, [1, 2, 3]], elements[:, [0, 3, 2]]]
    )
    key = np.sort(faces, axis=1)
    _, idx, counts = np.unique(key, axis=0, return_index=True, return_counts=True)
    return faces[idx[counts == 1]]


def tri_areas_normals(nodes: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Area (K,) and unit outward normal (K,3) of each surface triangle."""
    p = nodes[tris]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    norm = np.linalg.norm(n, axis=1)
    return 0.5 * norm, n / np.maximum(norm, 1e-300)[:, None]
