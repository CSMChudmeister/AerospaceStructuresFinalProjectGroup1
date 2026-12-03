# Capability Map: fesolver

| Module id | Responsibility | Owner | Depends on |
|---|---|---|---|
| core | Shared dataclasses, conventions, mesh helpers (`core/types.py`) | Kaden (all 4 sign off on changes) | — |
| mesh-io | STL/volume-mesh import, unit scaling, orientation fix, face segmentation | Kaden | core |
| materials | Material database + lookup | Kaden | core |
| conditions | Face selection, supports, loads -> DOF-level BCs and nodal forces | Brian | core |
| solver | tet4 stiffness, sparse assembly, Dirichlet BCs, solve, reactions | Xander | core |
| post | Strain/stress recovery, von Mises, nodal averaging, safety factor | Brian | core |
| viz | PyVista contour plots, deformed shape, colorbar | Shanko | core |
| gui | Qt app: import, material, picking, BCs, run, results | Shanko | core, viz (+ mesh-io, materials, conditions via `pipeline`) |
| pipeline | `run_study(Study) -> Results` glue | Kaden | conditions, solver, post |

Build order: core -> (mesh-io, materials, conditions, solver, post, viz in PARALLEL) -> pipeline -> gui wiring.

Data flow (every arrow is a type in `core/types.py`):

    file --mesh_io--> Mesh --+
    name --materials-> Material --+--> Study --conditions--> BoundaryConditions
                                                  |
        GUI picks Selections/Supports/Loads ------+--solver--> Solution --post--> Results --viz--> screen

Everyone can work in parallel from day one because `fesolver.testing` provides `make_box_mesh()`
and `make_fake_results()`, and every stub raises `NotImplementedError` against a frozen signature.
