"""Shared test/demo data so nobody is blocked waiting on another person's module. Owner: Kaden."""
from __future__ import annotations

from itertools import permutations

import numpy as np

from fesolver.core.types import Mesh, Results


def make_box_mesh(nx: int = 4, ny: int = 2, nz: int = 2,
                  lx: float = 1.0, ly: float = 0.1, lz: float = 0.1) -> Mesh:
    """Structured tet mesh of a box [0,lx]x[0,ly]x[0,lz] (6 tets per cell, conforming)."""
    xs, ys, zs = (np.linspace(0, L, n + 1) for L, n in ((lx, nx), (ly, ny), (lz, nz)))
    nodes = np.array([(x, y, z) for x in xs for y in ys for z in zs])
    ex, ey, ez = (ny + 1) * (nz + 1), nz + 1, 1
    i, j, k = np.meshgrid(range(nx), range(ny), range(nz), indexing="ij")
    base = (i * ex + j * ey + k * ez).ravel()
    tets = []
    for a, b, c in permutations((ex, ey, ez)):          # Kuhn subdivision along main diagonal
        tets.append(np.stack([base, base + a, base + a + b, base + a + b + c], axis=1))
    return Mesh.from_tets(nodes, np.concatenate(tets))


def make_fake_results(mesh: Mesh) -> Results:
    """Plausible-looking but meaningless results, so GUI/viz work can start on day one."""
    n, m = mesh.n_nodes, mesh.n_elements
    x = mesh.nodes[:, 0]
    span = max(float(np.ptp(x)), 1e-12)
    t = (x - x.min()) / span
    disp = np.zeros((n, 3))
    disp[:, 2] = -1e-3 * t**2
    vm = 250e6 * (1 - t) + 5e6
    stress = np.zeros((n, 6))
    stress[:, 0] = vm
    return Results(
        displacement=disp, reactions=np.zeros((n, 3)),
        strain_elem=np.zeros((m, 6)), stress_elem=np.zeros((m, 6)),
        stress_nodal=stress, strain_nodal=np.zeros((n, 6)),
        von_mises_nodal=vm, von_mises_elem=np.full(m, vm.mean()),
    )
