# Making a mesh from an STL (free tools)

**Important:** an STL is only a *surface* (triangles). FEM needs a *volume* mesh of tetrahedra. The solver
reads the volume mesh; the STL is optional, for display. Linear tets (4-node) are what V1 supports, so export **first-order tetrahedra**.

| Tool | Cost | Best for | Notes |
|---|---|---|---|
| **Gmsh** (gmsh.info) | Free, GPL | Default choice; GUI + Python API | Import STL -> classify surfaces -> create volume -> mesh 3D -> save `.msh` (v4 ASCII/binary or v2). Set element order = 1. |
| **FreeCAD + FEM workbench** | Free | Start from CAD (STEP) instead of STL; GUI-driven | Meshes via Gmsh/Netgen; export mesh as `.inp`/`.vtk`/`.med`. |
| **SALOME** | Free | Heavy/complex geometry | Steeper learning curve. |
| **Netgen / NGSolve** | Free | Scriptable | Good Python API. |
| **pytetwild** (`pip install pytetwild`) | Free | Dirty/non-watertight STLs | Robust STL -> tets; returns arrays, easy to feed `Mesh.from_tets`. Check Windows wheel availability. |
| MeshLab / Blender | Free | Repairing/decimating the STL *surface* | Cannot make volume meshes; use to clean the STL first. |

## Gmsh recipe (Python, repeatable)
```python
import gmsh
gmsh.initialize()
gmsh.merge("part.stl")
gmsh.model.mesh.classifySurfaces(40 * 3.14159 / 180, True, True)   # angle in radians
gmsh.model.mesh.createGeometry()
gmsh.model.geo.addSurfaceLoop([s[1] for s in gmsh.model.getEntities(2)], 1)
gmsh.model.geo.addVolume([1])
gmsh.model.geo.synchronize()
gmsh.option.setNumber("Mesh.MeshSizeMax", 2.0)   # in the STL's units (e.g. mm)
gmsh.option.setNumber("Mesh.ElementOrder", 1)
gmsh.model.mesh.generate(3)
gmsh.write("part.msh")
gmsh.finalize()
```
(Recipe follows Gmsh's STL tutorial pattern; K6 verifies it on the sample part and updates this page.)

## Checklist before importing
- STL is watertight (no holes) and units known (mm vs m vs in) -> set `unit_scale` in the loader.
- Mesh is first-order tets, no inverted elements, no orphan nodes (`mesh_quality_report`).
- Refine near holes/fillets; stress there converges slowly with tet4.

## The two beam meshes (`examples/data/Simple_Beam.msh`, `Modified_Beam.msh`)
Both are in **mm** (10 m x 1 m x 0.15 m, length along x) and were made from the STLs next to them:
```
python examples/mesh_extruded_stl.py examples/data/Simple_Beam.STL examples/data/Simple_Beam.msh
python examples/mesh_extruded_stl.py examples/data/Modified_Beam.STL examples/data/Modified_Beam.msh
```
They are built for bending in **z**: 10 layers through the thickness, 25 mm along x, about 100 mm across y.
Check, x = 0 fixed and 1 kPa on the top face, Aluminum 6061-T6 (the solver is linear, so results scale with pressure):

| | fesolver (tet4) | Reference | Error |
|---|---|---|---|
| Simple: tip deflection | 59.2 mm | 64.5 mm (wL^4/8EI) | -8 % |
| Modified: tip deflection | 48.1 mm | 52.7 mm (quadratic tet10 solve) | -9 % |
| Modified: peak von Mises, edge of hole nearest the wall | 13.5 MPa | about 17.9 MPa (tet10, still rising slightly) | about -25 % |

Tet4 is too stiff in bending, so these errors are all on the **unconservative** side.
