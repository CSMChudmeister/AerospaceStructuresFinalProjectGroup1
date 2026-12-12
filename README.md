# fesolver — Aerospace Structures Final Project (Group 1)

Linear-static finite element solver with a GUI: import a tetrahedral mesh (made from an STL with free
software), pick a material, click faces to apply supports/loads, solve, and view von Mises stress and
displacement contours on the model.

Team: Kaden (mesh-io, materials, integration), Xander (solver), Brian (conditions, post), Shanko (viz, GUI).

## Quick start (Windows)
    git clone <repo-url> && cd AerospaceStructuresFinalProjectGroup1
    powershell -ExecutionPolicy Bypass -File scripts/setup_windows.ps1
    powershell -File scripts/install_skills.ps1 -Role <YourName>

## Running the GUI
    pip install -e .[gui]
    fesolver            # the real modules
    fesolver --mock     # fixture box mesh and fake results, while solver modules are unfinished

Open a mesh (pick its file units), choose a material, click a face and add a support, click
another face and add a load, then Run. Shift-click adds faces to the selection.

![Setup: fixed support (green cones) and a 1 kN force (arrows) on the selected face](docs/img/setup.png)
![Results: von Mises contour on the deformed shape, with the probe on the most stressed node](docs/img/results.png)

The screenshots come from the mock backend, so the numbers in them are fake. Refresh them with
`python -m fesolver.gui.screenshots docs/img` (add `--real` once the solver modules are done).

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
