"""Cantilever demo using only the public pipeline, compared with beam theory.
Run:  python examples/run_cantilever.py        (about 15 s)

tet4 elements are too stiff in bending, so the mesh has to be fine: a 20x3x3 box is 39 % low
in deflection, this 80x8x8 one about 7 %. See docs/CONVERGENCE.md.
"""
import numpy as np

from fesolver.conditions import select_tris_on_plane
from fesolver.core.types import FixedSupport, ForceLoad, Study
from fesolver.materials import get_material
from fesolver.pipeline import run_study
from fesolver.testing import make_box_mesh

L, W, P = 1.0, 0.1, 1000.0      # length (m), square section side (m), tip load (N)
I_y = W**4 / 12                 # second moment of area (m^4)

mesh = make_box_mesh(80, 8, 8, L, W, W)
mat = get_material("Aluminum 6061-T6")
wall = select_tris_on_plane(mesh, np.array([0, 0, 0.0]), np.array([1, 0, 0.0]), 1e-9)
tip = select_tris_on_plane(mesh, np.array([L, 0, 0.0]), np.array([1, 0, 0.0]), 1e-9)

results = run_study(Study(mesh, mat, [FixedSupport("wall", wall)], [ForceLoad("tip", tip, (0, 0, -P))]))

# Tip deflection: mean over the loaded face.
tip_fe = -results.displacement[np.isclose(mesh.nodes[:, 0], L), 2].mean()
tip_theory = P * L**3 / (3 * mat.youngs_modulus * I_y)

# Bending stress: least-squares fit of element sigma_xx to M z / I over the middle of the span,
# away from the clamp (a stress concentration beam theory does not model) and the loaded face.
x, _, z = mesh.nodes[mesh.elements].mean(axis=1).T
middle = (x > 0.4 * L) & (x < 0.6 * L)
theory = P * (L - x[middle]) * (z[middle] - W / 2) / I_y
ratio = (results.stress_elem[middle, 0] @ theory) / (theory @ theory)
surface_theory = P * (L / 2) * (W / 2) / I_y


def row(label: str, fe: float, exact: float, unit: str) -> None:
    print(f"{label:<36}{fe:>12.4g}{exact:>12.4g} {unit:<4}{100 * (fe / exact - 1):>+7.1f} %")


print(f"Cantilever {L} x {W} x {W} m, {mat.name}, {P:.0f} N tip load, {mesh.n_elements} tets\n")
print(f"{'':<36}{'FE':>12}{'theory':>12}      {'error':>8}")
row("Tip deflection", tip_fe * 1e3, tip_theory * 1e3, "mm")
row("Mid-span surface bending stress", ratio * surface_theory / 1e6, surface_theory / 1e6, "MPa")
row("Vertical reaction at the wall", results.reactions[:, 2].sum(), P, "N")
print(f"\nMax nodal von Mises {results.von_mises_nodal.max() / 1e6:.2f} MPa (at the clamp; "
      f"beam theory root stress is {P * L * (W / 2) / I_y / 1e6:.2f} MPa)")
