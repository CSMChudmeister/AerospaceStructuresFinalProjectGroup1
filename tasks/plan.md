# Plan: fesolver V1

## Ownership (swap names freely; keep one owner per module)
| Person | Modules | Why this is balanced |
|---|---|---|
| **Kaden** | core, mesh-io, materials, pipeline, CI/integration | Many small/medium tasks + repo owner; unblocks everyone |
| **Xander** | solver | One hard module: vectorised FEM, sparse linear algebra, performance |
| **Brian** | conditions, post | Load/BC math and stress recovery; both are verification-heavy |
| **Shanko** | viz, gui | Biggest surface area; mitigated by mock-first fixtures and Kaden helping with face picking |

## Dependency graph
    core (frozen at M0)
      |-- mesh-io ----+
      |-- materials --+--> pipeline --> gui wiring
      |-- conditions -+          ^
      |-- solver -----+          |
      |-- post -------+     viz -+
All six leaf modules are independent of each other -> fully parallel from M1.

## Milestones (set dates once the deadline is known)
| # | Name | Exit criteria |
|---|---|---|
| M0 | Contract freeze | Scaffold merged; all four reviewed `core/types.py`; CI green; everyone can run `pytest` |
| M1 | Modules v1 | Each module meets its SPEC acceptance using only fixtures/hand-built inputs |
| M2 | Integration | `tests/integration/test_pipeline.py` passes (xfail removed); `examples/run_cantilever.py` prints correct numbers |
| M3 | GUI + viz wired | Full click-through workflow on a real Gmsh mesh |
| M4 | Verification & report | Benchmarks documented (bar, cantilever, plate with hole); README demo; polish |

## Checkpoints (human review each)
- After M0: do we agree on conventions (SI, Voigt order, DOF numbering, tet4)?
- After M1: demo each module's tests live; fix interface surprises BEFORE integrating.
- After M2: run on a real part; decide whether tet10 (stretch) is worth it for accuracy.

## Risks (fail early)
1. tet4 is overly stiff and gives piecewise-constant stress -> use fine meshes; stress concentrations under-predicted. Mitigation: nodal averaging, mesh-convergence study, optional tet10 later.
2. STL is surface only; users must produce a volume mesh. Mitigation: docs/MESHING.md + sample meshes + clear loader error.
3. Qt + VTK threading bugs. Mitigation: solve in QThread, render only on the main thread.
4. Interface drift. Mitigation: `core/types.py` changes need 4 approvals; contract tests.
5. Solver performance. Mitigation: vectorised assembly from day one, benchmark at M1.
