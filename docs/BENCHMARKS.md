# Solver Benchmarks (Task X5)

Performance and accuracy benchmarks for linear static `tet4` solves on `>= 50,000`-element meshes generated via `fesolver.testing.make_box_mesh`.

Acceptance target (`spec/SPEC-solver.md`):
- Solve a `>= 50,000`-element `tet4` mesh in **< 60 s**
- Global force/moment equilibrium error `<= 1e-6`

## Reproducing

Run the benchmark helper module from the repository root:

```powershell
.\.venv\Scripts\python.exe -m fesolver.solver.benchmark
```

(Or `python -m fesolver.solver.benchmark` with the virtual environment activated.)

## Machine & Software Environment

- **OS:** Windows 11 (`Windows-11-10.0.26300-SP0`)
- **CPU:** 12th Gen Intel(R) Core(TM) i9-12900H (20 logical cores)
- **RAM:** 15.7 GiB
- **Python:** 3.12.10
- **NumPy:** 2.5.5
- **SciPy:** 1.18.1

## Problem Setup

- **Material:** Steel AISI 1020 (`E = 200 GPa`, `nu = 0.3`, `rho = 7850 kg/m^3`)
- **Supports:** All DOFs fixed (`u = 0`) on the `x = 0` face
- **Load:** `-1000 N` total transverse (`-Z`) nodal force distributed uniformly across nodes on the `x = lx` face
- **Solvers compared:**
  - `method="direct"`: Jacobi-equilibrated SuperLU (`scipy.sparse.linalg.splu`)
  - `method="cg"`: Scalar-normalized symmetric Jacobi-preconditioned Conjugate Gradient (`scipy.sparse.linalg.cg`, `rtol=1e-10`, `atol=0.0`)

## Measured Results

| Metric | 3D Block (`21x20x20`, `1.0 x 0.2 x 0.2 m`) | Slender Cantilever (`50x13x13`, `2.0 x 0.1 x 0.1 m`) |
|---|---|---|
| Elements (`tet4`) | 50,400 | 50,700 |
| Nodes | 9,702 | 9,996 |
| Total DOFs (Free DOFs) | 29,106 (27,783) | 29,988 (29,400) |
| `K_ff` nonzeros (`nnz`) | 957,541 | 1,002,724 |
| Mesh build (`make_box_mesh`) | 0.075 s | 0.075 s |
| Stiffness assembly (`assemble_stiffness`) | 0.407 s | 0.414 s |
| Direct solve only (`_solve_direct`) | 7.047 s | 5.052 s |
| **Direct total (`solve_static`)** | **7.671 s** | **5.373 s** |
| CG solve only (`_solve_cg`) | 1.952 s | 7.944 s |
| **CG total (`solve_static`)** | **2.369 s** | **8.535 s** |
| CG iterations | 1,447 | 5,875 |
| CG relative residual `\|\|K_ff u - rhs\|\|_2 / \|\|rhs\|\|_2` | `6.213e-10` | `6.646e-08` |
| Force equilibrium error `\|\|sum(R + f)\|\|_2` (rel) | `5.080e-08 N` (`2.253e-12`) | `8.149e-06 N` (`8.030e-11`) |
| Moment equilibrium error `\|\|sum(r x (R + f))\|\|_2` | `7.843e-09 N*m` | `5.128e-06 N*m` |
| CG vs Direct displacement rel diff | `1.443e-11` | `3.938e-09` |
| CG vs Direct reaction rel diff | `1.742e-11` | `4.352e-09` |

## Observations

1. **Both >50k-element cases solve well under 60 s:** CG completes end-to-end in **2.369 s** on the 50,400-element 3D block (**3.2x faster** than Direct's 7.671 s) and **8.535 s** on the 50,700-element 20:1 slender cantilever.
2. **Geometry & conditioning tradeoff:** On compact 3D blocks with wider matrix bandwidth, SuperLU experiences heavier sparse fill-in (`7.047 s` vs `1.952 s` for CG). On slender 20:1 bending beams, bandwidth is narrower while bending conditioning increases CG iterations (`1,447` -> `5,875`), making Direct slightly faster there (`5.373 s` vs `8.535 s`).
3. **Accuracy & equilibrium:** With `rtol=1e-10`, CG matches Direct displacements to `1.44e-11` (block) and `3.94e-09` (20:1 cantilever), and satisfies global force/moment equilibrium orders of magnitude tighter than the `1e-6` spec limit.
