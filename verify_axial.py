"""Axial bar in tension against PL/AE and P/A (docs/VERIFICATION.md).  Run: python verify_axial.py"""
import numpy as np

from fesolver.conditions import select_tris_on_plane
from fesolver.core.types import FixedSupport, ForceLoad, Study
from fesolver.materials import get_material
from fesolver.pipeline import run_study
from fesolver.testing import make_box_mesh

L, w = 1.0, 0.1
mesh = make_box_mesh(10, 2, 2, L, w, w)
steel = get_material("Steel AISI 1020 (as rolled)")

wall = select_tris_on_plane(
    mesh, np.array([0, 0, 0.0]), np.array([1, 0, 0.0]), 1e-9
)

tip = select_tris_on_plane(
    mesh, np.array([L, 0, 0.0]), np.array([1, 0, 0.0]), 1e-9
)

P = 1e4

study = Study(
    mesh,
    steel,
    [FixedSupport("wall", wall)],
    [ForceLoad("pull", tip, (P, 0, 0))],
)

res = run_study(study)

# Analytical results
area = w * w
expected_stress = P / area
expected_tip_u = P * L / (area * steel.youngs_modulus)

# FEA results
tip_nodes = np.isclose(mesh.nodes[:, 0], L)
mid = np.isclose(mesh.nodes[:, 0], L / 2)
wall_nodes = np.isclose(mesh.nodes[:, 0], 0)

actual_tip_u = res.displacement[tip_nodes, 0].mean()
actual_stress = res.von_mises_nodal[mid].mean()
actual_reaction = res.reactions[wall_nodes, 0].sum()

# Percent errors
displacement_error = abs(
    (actual_tip_u - expected_tip_u) / expected_tip_u
) * 100

stress_error = abs(
    (actual_stress - expected_stress) / expected_stress
) * 100

print("AXIAL BAR VERIFICATION")
print("Elements:", mesh.n_elements)
print("Nodes:", mesh.n_nodes)
print("Young's modulus (Pa):", steel.youngs_modulus)

print("\nDisplacement")
print("Analytical (m):", expected_tip_u)
print("FEA (m):", actual_tip_u)
print("Error (%):", displacement_error)

print("\nStress")
print("Analytical (Pa):", expected_stress)
print("FEA (Pa):", actual_stress)
print("Error (%):", stress_error)

print("\nReaction force")
print("Analytical (N):", -P)
print("FEA (N):", actual_reaction)
