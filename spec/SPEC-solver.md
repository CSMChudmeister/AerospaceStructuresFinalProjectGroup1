# SPEC solver — owner Xander — depends on: core
Goal: correct, fast linear static solve.
- tet4 element: B matrix from shape-function gradients, Ke = V * B^T D B; vectorised over all elements (einsum), assembled via COO -> CSR (scipy.sparse).
- Dirichlet BCs by elimination (support non-zero prescribed values), solve with `scipy.sparse.linalg.spsolve`/`splu`; option `method="cg"` with a preconditioner for big meshes.
- Reactions R = K u - f (nonzero only at fixed DOFs). Raise `ValueError` with a clear message when singular (no/too-few supports -> rigid-body motion).
Acceptance: single-tet hand calc; K symmetric, null space = 6 rigid-body modes before BCs; patch test passes to 1e-8; sum of reactions = -sum of applied forces to 1e-6; 50k elements < 60 s.
Tests: `tests/test_solver.py` (tests use `make_box_mesh` and hand-built `BoundaryConditions`, so no dependence on Brian).
