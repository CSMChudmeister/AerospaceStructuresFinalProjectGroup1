import gmsh
import numpy as np

from fesolver.core.types import Mesh

# Plate dimensions (m)
L = 1.4
W = 1.0
t = 0.01
r = 0.05

gmsh.initialize()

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
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.003)
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.04)

    # Refine the mesh near the hole
    for dim, tag in gmsh.model.getEntities(0):
        x, y, z = gmsh.model.getValue(dim, tag, [])
        if np.hypot(x, y) <= r * 1.01:
            gmsh.model.mesh.setSize([(dim, tag)], 0.003)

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
from fesolver.conditions import select_tris_on_plane
from fesolver.core.types import FixedSupport, ForceLoad, Study
from fesolver.materials import get_material
from fesolver.pipeline import run_study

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

# Stress concentration using axial normal stress
max_stress = res.stress_nodal[hole_nodes, 0].max()
Kt = max_stress / nominal_stress

# Compare against theoretical value
expected_Kt = 3.0
error = abs(Kt - expected_Kt) / expected_Kt * 100

print("\nPLATE WITH HOLE VERIFICATION")
print("Applied force (N):", P)
print("Nominal stress (Pa):", nominal_stress)
print("Hole nodes:", np.count_nonzero(hole_nodes))
print("Maximum axial stress near hole (Pa):", max_stress)
print("Theoretical Kt:", expected_Kt)
print("FEA Kt:", Kt)
print("Error (%):", error)