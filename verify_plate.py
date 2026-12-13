"""Plate with a circular hole in tension: stress concentration factor (docs/VERIFICATION.md).

Run:  python verify_plate.py [size]     size = element size at the hole in m, default 0.003
Needs gmsh:  pip install -e .[meshing]
"""
import sys

import gmsh
import numpy as np

from fesolver.conditions import select_tris_on_plane
from fesolver.core.types import FixedSupport, ForceLoad, Mesh, Study
from fesolver.materials import get_material
from fesolver.pipeline import run_study

# Plate dimensions (m)
L = 1.4
W = 1.0
t = 0.01
r = 0.05

# Element size at the hole (m)
hole_size = float(sys.argv[1]) if len(sys.argv) > 1 else 0.003

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)

try:
    gmsh.model.add("plate_with_hole")

    # Rectangular plate
    plate = gmsh.model.occ.addBox(
        -L / 2, -W / 2, 0, L, W, t
    )

    # Cylindrical hole
    hole = gmsh.model.occ.addCylinder(
        0, 0, 0, 0, 0, t, r
    )

    # Subtract hole from plate
    gmsh.model.occ.cut(
        [(3, plate)], [(3, hole)]
    )

    gmsh.model.occ.synchronize()

    # Mesh settings
    gmsh.option.setNumber("Mesh.ElementOrder", 1)
    gmsh.option.setNumber("Mesh.MeshSizeMin", hole_size)
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.04)

    # Refine the mesh near the hole
    for dim, tag in gmsh.model.getEntities(0):
        x, y, z = gmsh.model.getValue(dim, tag, [])
        if np.hypot(x, y) <= r * 1.01:
            gmsh.model.mesh.setSize([(dim, tag)], hole_size)

    gmsh.model.mesh.generate(3)
    gmsh.model.mesh.optimize("Netgen")

    # Extract mesh nodes
    node_tags, coordinates, _ = gmsh.model.mesh.getNodes()
    nodes = coordinates.reshape(-1, 3)

    # Extract linear tetrahedral elements
    _, connectivity = gmsh.model.mesh.getElementsByType(4)

    # Convert Gmsh node tags to zero-based indices
    node_map = {
        tag: i for i, tag in enumerate(node_tags)
    }

    elements = np.array(
        [node_map[tag] for tag in connectivity],
        dtype=np.int64,
    ).reshape(-1, 4)

    mesh = Mesh.from_tets(nodes, elements)

    print("\nPLATE WITH HOLE MESH")
    print("Nodes:", mesh.n_nodes)
    print("Elements:", mesh.n_elements)
    print("Surface triangles:", len(mesh.surface_tris))

finally:
    gmsh.finalize()

# Material
steel = get_material("Steel AISI 1020 (as rolled)")

# Nominal tensile stress
nominal_stress = 1e6

# Applied force based on gross cross-sectional area
area = W * t
P = nominal_stress * area

# Select left and right faces
left = select_tris_on_plane(
    mesh,
    np.array([-L / 2, 0, 0]),
    np.array([1, 0, 0]),
    1e-9,
)

right = select_tris_on_plane(
    mesh,
    np.array([L / 2, 0, 0]),
    np.array([1, 0, 0]),
    1e-9,
)

# Boundary conditions and loading
study = Study(
    mesh,
    steel,
    [FixedSupport("left", left)],
    [ForceLoad("tension", right, (P, 0, 0))],
)

# Run FEA
res = run_study(study)

# Identify nodes near the hole
radius = np.hypot(mesh.nodes[:, 0], mesh.nodes[:, 1])
hole_nodes = np.isclose(radius, r, atol=1e-5)

# Stress concentration using axial normal stress: the highest node on the hole, and the mean over
# the crown (|x| < r/10 at the top and bottom of the hole), which is less sensitive to the mesh
sigma_x = res.stress_nodal[:, 0]
peak = np.flatnonzero(hole_nodes)[sigma_x[hole_nodes].argmax()]
crown = hole_nodes & (np.abs(mesh.nodes[:, 0]) < 0.1 * r)
Kt_peak = sigma_x[peak] / nominal_stress
Kt_crown = sigma_x[crown].mean() / nominal_stress

# Theory, on the gross section (nominal stress = P / (W t)). An infinite plate gives 3; for a
# finite width Heywood's formula is Kt_net = 2 + (1 - d/W)^3 and Kt_gross = Kt_net / (1 - d/W)
ratio = 2 * r / W
expected_Kt = (2 + (1 - ratio)**3) / (1 - ratio)

print("\nPLATE WITH HOLE VERIFICATION")
print("Element size at hole (m):", hole_size)
print("Applied force (N):", P)
print("Reaction force (N):", res.reactions[:, 0].sum())
print("Nominal stress (Pa):", nominal_stress)
print("Peak node position (m):", mesh.nodes[peak].round(4))
print(f"Theoretical Kt (d/W = {ratio:g}): {expected_Kt:.3f}   (infinite plate: 3)")
print(f"FEA Kt, peak node:  {Kt_peak:.3f}  error {100 * (Kt_peak / expected_Kt - 1):+.1f} %")
print(f"FEA Kt, crown mean: {Kt_crown:.3f}  error {100 * (Kt_crown / expected_Kt - 1):+.1f} %")
