# fesolver — Aerospace Structures Final Project (Group 1)

Linear-static finite element solver with a GUI: import a tetrahedral mesh (made from an STL with free
software), pick a material, click faces to apply supports/loads, solve, and view von Mises stress and
displacement contours on the model.

Team: Kaden (mesh-io, materials, integration), Xander (solver), Brian (conditions, post), Shanko (viz, GUI).

## Quick start (Windows)
    git clone <repo-url> && cd AerospaceStructuresFinalProjectGroup1
    powershell -ExecutionPolicy Bypass -File scripts/setup_windows.ps1
    powershell -File scripts/install_skills.ps1 -Role <YourName>

## Read in this order
1. `spec/SPEC.md` and `spec/capability-map.md` — what/who/how modules connect
2. `src/fesolver/core/types.py` — the contract every module obeys
3. `spec/SPEC-<your module>.md` and `tasks/todo.md` — your tasks
4. `docs/GIT_WORKFLOW.md` — branches, PRs, definition of done
5. `docs/MESHING.md` — making a volume mesh from an STL with free tools

## Pipeline
    mesh file --mesh_io--> Mesh      name --materials--> Material
    GUI selections --> Study --conditions--> BoundaryConditions --solver--> Solution --post--> Results --viz--> screen
    (glue: fesolver.pipeline.run_study)
