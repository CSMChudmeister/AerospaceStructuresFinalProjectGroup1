# Agent Usage Log — Xander (Solver Module)

- **Tool:** Google Antigravity (VS Code)
- **Workspace Skills:** `.agents/skills/` (Addy Osmani agent-skills, role: Xander)

---

## Task X1 — Vectorized tet4 Element Stiffness (`Ke`, `B`, `V`)
- **Date:** 2026-12-12
- **Branch:** `feat/solver-element-stiffness`
- **Skills Invoked:** `spec-driven-development`, `test-driven-development`, `incremental-implementation`, `doubt-driven-development`
- **Exact Prompt:**
  > I'm starting on task X1 from tasks/todo.md. Can you read spec/SPEC-solver.md, src/fesolver/core/types.py, and whatever is currently in src/fesolver/solver/ and tests/test_solver.py first? Make sure you use the workspace skills for spec/TDD and double checking the numerics.

  > Only build X1 right now (vectorized tet4 volumes, B matrices, and Ke matrices). Do not jump ahead to X2-X6 and don't edit types.py.

  > For the math, use the 5 ingredients (static, no thermal):
  > - Kinematics: standard normal strains and engineering shear strains (gamma_xy = du_x/dy + du_y/dx, plus gamma_yz and gamma_zx).
  > - Compatibility: linear tet4 shape functions (constant strain inside each element).
  > - Constitutive law: sigma = D @ eps using material.D from types.py. Watch the Voigt order in types.py — it's [xx, yy, zz, xy, yz, zx], so make sure rows 4-6 of B match that order.
  > - Equilibrium: Ke = V * B^T D B, vectorized across all elements using np.einsum instead of a Python loop.

  > Stick to the types.py conventions (SI units, 0-based interleaved DOFs) and raise a ValueError if any element has volume <= 0.

  > Add tests in tests/test_solver.py for a single right-angle unit tet hand calc (checking V, B, and Ke), symmetry of Ke, and checking that Ke has 6 zero eigenvalues for the rigid-body modes and 6 positive ones. Run pytest when you're done and tell me what passed.

**Follow up Prompt:**
  > skip the cross-model check and go ahead and fix the practical findings.
  > - explicitly symmetrize Ke with 0.5 * (Ke + Ke.swapaxes(1, 2)) so it's exact for CG.
  > - use direct division instead of 1.0 / six_v. also add finiteness checks on B, D, and Ke.
  > - reject non-integer element indices and non-real node coordinates instead of silently casting. also still validate inputs when m == 0.
  > - for the degeneracy check: use dimensionless scale-relative tolerance (compared to edge length cubed) so small millimeter-scale meshes in SI units still work fine.
  > - add edge-case tests in tests/test_solver.py for empty elements, bad shapes, out-of-range/negative indices, and NaN/inf inputs.

Run pytest and ruff check when done and let send the results to me

- **Files Created / Modified:**
  - `src/fesolver/solver/tet4.py`
  - `src/fesolver/solver/__init__.py`
  - `tests/test_solver.py`
- **Manual Verification:**
  - Checked `tet4.py` to confirm `B` uses engineering shear in `[xx, yy, zz, xy, yz, zx]` Voigt order matching `types.py` and computes `Ke = V * B^T D B` with `np.einsum`.
  - Ran `pytest tests/test_solver.py -v` (14 passed) and `ruff check src tests` (clean). Verified single right-angle unit tet hand calc (`V = 1/6`), exact symmetry, and 6 zero eigenvalues for rigid-body modes.
- **Bugs Caught / Follow-up Iterations:**
  - The adversarial numerics review flagged ~1e-16 floating-point asymmetry in `Ke` from contraction order, potential overflow from `1.0 / six_v`, missing finiteness/dtype checks, and no scale-relative degeneracy check for coplanar slivers.
  - Followed up to explicitly symmetrize `Ke = 0.5 * (Ke + Ke.swapaxes(1, 2))` (important for CG in X5), switch to direct division, add a dimensionless degeneracy check so mm-scale SI meshes still pass, and expand edge-case tests from 7 to 14.

---

## Task X2 — COO -> CSR Assembly
- **Date:** 2026-12-12
- **Branch:** `feat/solver-assembly`
- **Skills Invoked:** `spec-driven-development`, `test-driven-development`, `incremental-implementation`, `doubt-driven-development`
- **Exact Prompt:**
  > Moving on to task X2 from tasks/todo.md. Check spec/SPEC-solver.md, src/fesolver/core/types.py, and what we currently have in src/fesolver/solver/ (including tet4.py and static.py) and tests/test_solver.py first. use the workspace skills for spec/TDD and double checking numbers.

  > Only build X2 right now: assembling the vectorized tet4 Ke matrices into a global scipy.sparse stiffness matrix using COO to CSR format. do not jump ahead to X3-X6 and do not edit types.py.

  > confirm the following:
  > - uses the 0-based interleaved DOF mapping from types.py (3*n + 0/1/2) and builds the COO row/col/data arrays vectorized with NumPy (no Python loop over elements), then converts to CSR.
  > - handles edge cases (ex. an empty mesh with M == 0) and keeps global K symmetric.
  > - adds unit tests in tests/test_solver.py verifying that the CSR matrix matches a basic dense assembly on a 2-element mesh, is symmetric, and has 6 zero eigenvalues (rigid-body modes) before BCs are applied.

  > Run pytest and ruff check when you're done and let me know what passed.

- **Files Created / Modified:**
  - `src/fesolver/solver/assembly.py`
  - `src/fesolver/solver/__init__.py`
  - `tests/test_solver.py`
- **Manual Verification:**
  - Checked `assembly.py` to confirm vectorized COO -> CSR assembly using 0-based interleaved DOFs (`3*n + 0/1/2`), no Python loop over elements, and `0.5 * K + 0.5 * K.T` symmetrization.
  - Ran `pytest tests/test_solver.py -v` (20 passed: 14 X1 + 6 X2) and `ruff check src tests` (clean). Verified sparse CSR matches a loop-based dense assembly on a 2-element mesh, exact symmetry, and 6 zero eigenvalues for rigid-body modes before BCs.
- **Bugs Caught / Follow-up Iterations:**
  - Adversarial numerics review flagged ULP-level summation-order asymmetry from COO -> CSR conversion and suggested using `int32` COO indices when DOF count fits; agent folded those fixes in (`0.5 * K + 0.5 * K.T`, `int32` indices, finiteness check on `K.data`) and re-ran tests. Skipped cross-model review.

  ---

## Task X3 — Dirichlet BC Elimination & Direct Solve
- **Date:** 2026-12-12
- **Branch:** `feat/solver-dirichlet-direct`
- **Skills Invoked:** `spec-driven-development`, `test-driven-development`, `incremental-implementation`, `doubt-driven-development`
- **Exact Prompt:**
  > on to task X3 from tasks/todo.md. Check spec/SPEC-solver.md, src/fesolver/core/types.py, and what we currently have in src/fesolver/solver/ (especially static.py, assembly.py, and tet4.py) and tests/test_solver.py first. Use the workspace skills for spec/TDD and reviewing the numbers.

  > only build X3 right now: Dirichlet boundary condition elimination (supporting both zero and non-zero prescribed displacements) and the direct linear solve using scipy.sparse.linalg.spsolve / splu. Do not jump ahead to X4-X6 (save reactions, equilibrium checks, singular-matrix handling, and CG for their own tasks) and do not edit types.py.

  > confirm it:
  > - matches the public function signature already in static.py (and uses BoundaryConditions and Solution from types.py, reshaping displacement back to (N, 3)).
  > - eliminates fixed DOFs properly by partitioning into free (f) and prescribed (p) DOFs: K_ff u_f = f_f - K_fp u_p, so non-zero prescribed displacements work accurately and K_ff stays symmetric for later tasks.
  > - handles edge cases (like all DOFs fixed, where u_f is empty).
  > -adds unit tests in tests/test_solver.py using make_box_mesh and hand-built BoundaryConditions. including a 3D patch test (applying a linear displacement field on the boundary and also checking that interior node displacements match the linear field to at least 1e-8, plus a uniform uniaxial tension / shear check).

  > Run pytest and ruff check when you're done and let me know what passed.

- **Files Created / Modified:**
  - `src/fesolver/solver/static.py`
  - `tests/test_solver.py`
- **Manual Verification:**
  - Checked `static.py` to confirm Dirichlet elimination partitions `K_ff u_f = f_f - K_fp u_p` while preserving `K_ff` symmetry, validates `BoundaryConditions`, and returns displacements reshaped to `(N, 3)` with a zero reactions placeholder for X4.
  - Ran `pytest tests/test_solver.py -v` (29 passed: 20 X1/X2 + 9 new X3 tests), `pytest -q -m "not gui"` (46 passed, 1 xfailed), and `ruff check src tests` (clean). Verified 3D affine patch test to `< 1e-8`, analytical uniaxial tension with Poisson effect, pure shear, and non-zero prescribed displacements.
- **Bugs Caught / Follow-up Iterations:**
  - Adversarial numerics review caught missing finiteness checks on reduced `rhs` and solved `u_free`, potential `uint64` wraparound if `fixed_dofs` bounds weren't checked before casting to `int64`, unnecessary sparse slicing when `len(fixed_dofs) == 0`, and pinning `use_umfpack=False` on `spsolve`. All fixes were folded in and re-tested; skipped cross-model review.

---

## Task X4 — Reactions, Equilibrium Check & Singular-System Error
- **Date:** 2026-12-12
- **Branch:** `feat/solver-reactions`
- **Skills Invoked:** `spec-driven-development`, `test-driven-development`, `incremental-implementation`, `doubt-driven-development`
- **Prompt:**
  > Now doing task X4 from tasks/todo.md. Read spec/SPEC-solver.md, src/fesolver/core/types.py, src/fesolver/solver/static.py, and tests/test_solver.py first, and use the workspace skills for spec/TDD and double-checking numbers.

  > Only build X4 right now: computing nodal reaction forces, verifying global equilibrium, and raising a clear ValueError when the stiffness matrix is singular (missing or insufficient supports allowing rigid-body motion). Do not jump ahead to X5 (CG/benchmarks) or X6, and do not edit types.py.

  > Confirm the following:
  > - Computes reactions as R = K @ u - f, sets free DOFs strictly to 0.0 so reactions are only nonzero at fixed DOFs, and returns reactions shaped (N, 3) in Solution.
  > - detects singular / under-constrained systems and raises a clear ValueError mentioning missing/insufficient supports and rigid-body motion. Watch out for SuperLU returning huge finite bad values or only emitting a MatrixRankWarning instead of raising an error. Make sure it catches 0 supports, fewer than 6 fixed DOFs on a 3D mesh and for cases with 6+ fixed DOFs that still allow rigid-body rotation/translation (ex. collinear fixed nodes or missing constraints along one axis). 
  > Also adds unit tests in tests/test_solver.py using make_box_mesh and hand-built BoundaryConditions. Needs to check: 
  > - Sum of reactions equals -sum(applied forces) to at least 1e-6 (plus moment equilibrium).
  > - Reactions are strictly zero at all free DOFs.
  > - A simple hand-calc reaction check (like uniaxial tension or a known total load on a fixed face).
  > - ValueError is raised for an unconstrained mesh (no fixed DOFs), an under-constrained mesh (e.g. only 1 node fixed), and a mesh with 6+ fixed DOFs that still has a rigid-body mode (e.g. all fixed nodes on one line or only x/y fixed).

  > Run pytest -q -m "not gui" and ruff check src tests when done and let me know what passed.

- **Files Created / Modified:**
  - `src/fesolver/solver/static.py`
  - `tests/test_solver.py`
- **Manual Verification:**
  - Checked `static.py` to confirm reactions compute `R = K @ u - f`, verify free-DOF residuals before strictly zeroing free DOFs, check global force and moment equilibrium, and raise a clear `ValueError` for singular/under-constrained meshes.
  - Ran `pytest tests/test_solver.py -v` (38 passed: 29 X1-X3 + 9 new X4 tests), `pytest -q -m "not gui"` (55 passed, 1 xfailed), and `ruff check src tests` (clean). Verified uniaxial tension hand-calc reaction, zero reactions on free DOFs, force/moment equilibrium, and `ValueError` on 0-support, <6 DOF, and 6+ DOF collinear/missing-axis rigid-body cases.
- **Bugs Caught / Follow-up Iterations:**
  - Adversarial numerics review recommended switching from raw `spsolve` to Jacobi-equilibrated `splu` plus a 2-step inverse-iteration nullspace check (to catch singular/rigid-body modes without silent `MatrixRankWarning` or rejecting valid `nu = 0.499999` materials), adding a `|K||u|` cancellation bound and finiteness guards to equilibrium checks, and checking free-DOF solve residuals. All findings were folded in and re-tested; skipped cross-model review.

---

## Task X5 — CG Solver, Preconditioner & 50k-Element Benchmark
- **Date:** 2026-12-12
- **Branch:** `feat/solver-cg-benchmark`
- **Skills Invoked:** `spec-driven-development`, `test-driven-development`, `incremental-implementation`, `performance-optimization`, `doubt-driven-development`
- **Prompt:**
  > Moving on to task X5 from tasks/todo.md. Can you check spec/SPEC-solver.md, src/fesolver/core/types.py, src/fesolver/solver/static.py, tests/test_solver.py, and docs/ first? Make sure you use the workspace skills for spec/TDD, performance, and double-checking the numbers.

  > Only build X5 right now: add method="cg" with a preconditioner to solve_static, benchmark a 50k+ element mesh to make sure it solves in under 60 seconds, and write the benchmark results to docs/BENCHMARKS.md. Don't jump ahead to X6 (cantilever convergence) and don't edit types.py. If you write a small benchmark helper/script, keep it inside src/fesolver/solver/ so the other modules aren't touched.

  > Confirm the following:
  > - keeps the existing solve_static(mesh, material, bcs, *, method="direct") signature working as is while turning on method="cg" (any extra CG options like rtol or maxiter should just be optional with reasonable defaults).
  > - uses a symmetric preconditioner that works with CG (like diagonal Jacobi or 3x3 block-Jacobi, not non-symmetric ILU) and checks what keyword args our version of SciPy expects for cg (rtol vs tol).
  > - still computes reactions, runs the equilibrium check, and raises a ValueError if the mesh is singular/under-constrained or if CG fails to converge.
  > - adds tests in tests/test_solver.py checking that method="cg" matches method="direct" for displacements and reactions (patch test, tension/bending box mesh, non-zero prescribed BCs) and still raises ValueError on unconstrained meshes. keep default pytest fast so it doesn't run a 50k-element solve every time.
  > - runs a benchmark on a >= 50,000-element box mesh using make_box_mesh (logging assembly time, direct vs CG solve time, total time, DOF count, CG iterations, and residual/equilibrium error) and writes the measured numbers, machine specs, and command to re-run it into docs/BENCHMARKS.md.

  > Run pytest -q -m "not gui" and ruff check src tests when you're done and tell me the benchmark timings and what passed.

- **Files Created / Modified:**
  - `src/fesolver/solver/static.py`
  - `src/fesolver/solver/benchmark.py`
  - `tests/test_solver.py`
  - `docs/BENCHMARKS.md`
- **Manual Verification:**
  - Checked `static.py` to confirm `method="cg"` keeps the existing `solve_static` signature backward-compatible, uses a symmetric diagonal Jacobi preconditioner with SciPy 1.18.1 `rtol` syntax, and preserves reaction/equilibrium/singularity checks.
  - Reviewed `docs/BENCHMARKS.md` results from `python -m fesolver.solver.benchmark`: 50,400-tet 3D block solved in `2.37 s` total with CG (`1.95 s` solve, 1,447 iters, ~3.2x faster than Direct's `7.67 s`); 50,700-tet slender cantilever solved in `8.54 s` total with CG vs `5.37 s` Direct. Both well under the 60 s target and matched Direct to `< 5e-9`.
  - Ran `pytest -q -m "not gui"` (59 passed, 1 xfailed in 2.09 s) and `ruff check src tests` (clean).
- **Bugs Caught / Follow-up Iterations:**
  - Single-model adversarial review caught hinge/ball-joint detection under zero RHS, alignment between CG `rtol` and equilibrium tolerances, RHS scaling, fixed-node RBM centering, and the true-residual guard for ill-conditioned float64 solves (`cond(K) * eps`). Folded all fixes in, re-ran the 50k benchmark and test suite, and skipped cross-model review.

---

## Task X6 — Cantilever Mesh Convergence Study
- **Date:** 2026-12-12
- **Branch:** `feat/solver-cantilever-convergence`
- **Skills Invoked:** `spec-driven-development`, `test-driven-development`, `incremental-implementation`, `doubt-driven-development`
- **Exact Prompt:**
  > Onto the last core task, X6 from tasks/todo.md. Check spec/SPEC-solver.md, src/fesolver/core/types.py, src/fesolver/solver/static.py, tests/test_solver.py, and docs/ first. Make sure you use the workspace skills for spec/TDD and double-checking the numerics.

  > Only build X6 right now: a mesh convergence study on a cantilever beam (tip deflection vs element count) compared against analytical beam theory. Don't edit types.py, don't touch examples/run_cantilever.py or docs/VERIFICATION.md. keep the study script inside src/fesolver/solver/ (like python -m fesolver.solver.convergence) and put the results table/notes in docs/CONVERGENCE.md (or wherever SPEC-solver.md says if it specifies a doc).

  > Make sure it:
  > - uses make_box_mesh and solve_static on a slender cantilever beam (fixed face at x=0, consistent transverse tip load at x=L) across a series of increasingly refined meshes (coarse to fine, refining both length and cross-section so tet4 shear locking clears up).
  > - compares mean tip deflection against both Euler-Bernoulli (P*L^3 / (3*E*I)) and Timoshenko beam theory (accounting for shear deformation), reporting element count, DOF count, tip deflection, % error vs both theories, and solve time.
  > - runs the convergence study at runtime and writes the measured table, beam parameters, command to reproduce, and a short note explaining tet4 shear locking / convergence behavior into docs/CONVERGENCE.md.
  > - adds a fast unit test in tests/test_solver.py checking monotonic convergence toward beam theory across a few coarse-to-medium meshes (keeping default pytest fast).

  > Run pytest -q -m "not gui" and ruff check src tests when you're done and tell me the convergence table and what passed.

- **Files Created / Modified:**
  - `src/fesolver/solver/convergence.py`
  - `tests/test_solver.py`
  - `docs/CONVERGENCE.md`
- **Manual Verification:**
  - Hand-checked Euler-Bernoulli (`P*L^3 / (3*E*I) = 0.200000 mm`) and Timoshenko (`+ P*L / (kappa*G*A) = 0.201560 mm`) deflections for the `1.0 x 0.1 x 0.1 m` steel cantilever under a `1000 N` area-weighted tip traction.
  - Reviewed `docs/CONVERGENCE.md` results from `python -m fesolver.solver.convergence`: monotonic convergence from `0.044217 mm` (`-77.89%`, 60 tets, shear-locked) to `0.194171 mm` (`-2.91%` vs. EB / `-3.67%` vs. Timoshenko, 103,680 tets, `13.76 s` solve).
  - Ran `pytest -q -m "not gui"` (63 passed, 1 xfailed in 2.41 s) and `ruff check src tests` (clean). Confirmed `types.py`, `examples/run_cantilever.py`, and `docs/VERIFICATION.md` were untouched.
- **Bugs Caught / Follow-up Iterations:**
  - Single-model adversarial review caught scale-relative tolerance handling, bool/dtype/overflow guards, `+X` outward-normal validation for tip traction, and missing non-square (`ly != lz`) cross-section tests. All fixes were folded in and re-verified; skipped cross-model review.