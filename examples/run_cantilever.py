"""Axial/cantilever demo using only the public pipeline. Works once all modules are implemented.
Run:  python examples/run_cantilever.py
"""
import numpy as np

from fesolver.conditions import select_tris_on_plane
from fesolver.core.types import FixedSupport, ForceLoad, Study
from fesolver.materials import get_material
from fesolver.pipeline import run_study
from fesolver.testing import make_box_mesh

L, W, P = 1.0, 0.1, 1000.0
mesh = make_box_mesh(20, 3, 3, L, W, W)
mat = get_material("Aluminum 6061-T6")
wall = select_tris_on_plane(mesh, np.array([0, 0, 0.0]), np.array([1, 0, 0.0]), 1e-9)
tip = select_tris_on_plane(mesh, np.array([L, 0, 0.0]), np.array([1, 0, 0.0]), 1e-9)

results = run_study(Study(mesh, mat, [FixedSupport("wall", wall)], [ForceLoad("tip", tip, (0, 0, -P))]))

I_z = W**4 / 12
print(f"Beam-theory tip deflection : {P * L**3 / (3 * mat.youngs_modulus * I_z):.4e} m")
print(f"FE max |displacement|      : {abs(results.displacement[:, 2]).max():.4e} m")
print(f"Beam-theory root stress    : {P * L * (W / 2) / I_z / 1e6:.2f} MPa")
print(f"FE max von Mises           : {results.von_mises_nodal.max() / 1e6:.2f} MPa")
