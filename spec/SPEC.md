# Spec: fesolver V1 — Linear-static FEM solver with GUI

## Objective
A desktop Python app where a user (aerospace structures student) imports a volume tet mesh
(generated from an STL with free meshing software), assigns a material from a library, applies
supports and loads on faces, solves, and sees von Mises stress / displacement contours on the model
(SolidWorks-Simulation style). Success = the cantilever and axial-bar benchmarks match hand calcs and
the full workflow runs from the GUI without touching code.

## Tech Stack
Python 3.11-3.12, numpy, scipy.sparse, meshio, PyVista (+pyvistaqt), PySide6, pytest, ruff.
Meshing (external, free): Gmsh, FreeCAD FEM + Gmsh/Netgen, SALOME, pytetwild (see docs/MESHING.md).

## Commands
    Setup:  powershell -File scripts/setup_windows.ps1
    Test:   pytest -q -m "not gui"          # GUI tests: pytest -m gui
    Lint:   ruff check src tests            # auto-fix: ruff check --fix src tests
    Run:    python -m fesolver.gui.main_window
    Demo:   python examples/run_cantilever.py

## Project Structure
    src/fesolver/core/        contract: types.py, mesh_utils.py          (Kaden)
    src/fesolver/mesh_io/     load_mesh, STL, segmentation, quality      (Kaden)
    src/fesolver/materials/   library.py + data/materials.json           (Kaden)
    src/fesolver/conditions/  selection.py, apply.py                     (Brian)
    src/fesolver/solver/      static.py                                  (Xander)
    src/fesolver/post/        stress.py                                  (Brian)
    src/fesolver/viz/         plotter.py                                 (Shanko)
    src/fesolver/gui/         main_window.py ...                         (Shanko)
    src/fesolver/pipeline.py  run_study glue                             (Kaden)
    src/fesolver/testing/     shared fixtures                            (Kaden)
    tests/                    unit tests mirror src/; tests/integration end-to-end
    spec/ tasks/ docs/        specs, plan, guides

## Code Style
Type-hinted, small pure functions, numpy vectorised (no per-element Python loops in hot paths).
Public functions: docstring stating units and shapes.

    def tet_volumes(nodes: np.ndarray, elements: np.ndarray) -> np.ndarray:
        """Signed volume (m^3) of each tet. nodes (N,3), elements (M,4) -> (M,)."""

## Testing Strategy
pytest. Every public function has a unit test against a hand-calculable case. Contract tests in
`tests/test_contract.py` guard conventions. `tests/integration/test_pipeline.py` is the end-to-end gate.
Numerics: compare to analytical results with stated tolerances (tet4 is stiff; see benchmarks).

## Boundaries
- Always: work in your own module; write the test first; run `pytest` + `ruff` before pushing; keep SI units; open a PR.
- Ask first (open a `contract-change` issue, 4 approvals): edit `core/types.py`; add a dependency; change CI.
- Never: push to `main`; commit large meshes/secrets; change another owner's module without telling them;
  delete a failing test to get green; do numerics inside the GUI.

## Success Criteria
1. `pytest -m "not gui"` green on Windows + Linux CI; integration test no longer xfails.
2. Axial bar & cantilever match analytical within documented tolerance (see tasks/todo.md B7/X6).
3. From the GUI: open mesh -> pick material -> click face to fix -> click face to load -> Run -> contour shown.
4. A 50k-element mesh solves in < 60 s on a laptop.

## Out of Scope (V1 — deferred)
- Tet10 / hex / shell / beam elements (quality upgrade; V2, needs contract change).
- Nonlinear, dynamic, thermal, buckling, contact. Orthotropic/composite materials.
- Built-in meshing from STL (we call external tools; optional pytetwild helper only if time).
- Saving/loading project files (V2 unless time remains).

## Open Questions
- Hard deadline and presentation date? (Sets milestone dates.)
- Must the GUI build into a standalone .exe?
- Does the instructor require comparison against a commercial/open solver (CalculiX, SolidWorks)?
