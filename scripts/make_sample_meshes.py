"""Generate sample volume meshes (first-order tets, millimetres) into examples/data/.

Run from the repo root:  python scripts/make_sample_meshes.py
Needs:  pip install gmsh
"""
from pathlib import Path

import gmsh

OUT = Path("examples/data")
OUT.mkdir(parents=True, exist_ok=True)


def mesh_and_save(name: str, size_mm: float) -> None:
    gmsh.option.setNumber("Mesh.MeshSizeMax", size_mm)
    gmsh.option.setNumber("Mesh.MeshSizeMin", size_mm / 4)
    gmsh.option.setNumber("Mesh.ElementOrder", 1)
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.option.setNumber("Mesh.Binary", 0)
    gmsh.model.mesh.generate(3)
    path = OUT / f"{name}.msh"
    gmsh.write(str(path))
    n_tets = len(gmsh.model.mesh.getElementsByType(4)[0])
    print(f"wrote {path}: {n_tets} tets")


def new_model(name: str) -> None:
    gmsh.clear()
    gmsh.model.add(name)


gmsh.initialize()

# 1) Bar: 1000 x 100 x 100 mm (axial / cantilever benchmark)
new_model("bar")
gmsh.model.occ.addBox(0, 0, 0, 1000, 100, 100)
gmsh.model.occ.synchronize()
mesh_and_save("bar", 25.0)

# 2) Bracket: 200 x 100 x 20 mm plate with two 30 mm holes
new_model("bracket")
plate = gmsh.model.occ.addBox(0, 0, 0, 200, 100, 20)
h1 = gmsh.model.occ.addCylinder(40, 50, -1, 0, 0, 22, 15)
h2 = gmsh.model.occ.addCylinder(160, 50, -1, 0, 0, 22, 15)
gmsh.model.occ.cut([(3, plate)], [(3, h1), (3, h2)])
gmsh.model.occ.synchronize()
mesh_and_save("bracket", 8.0)

gmsh.finalize()
