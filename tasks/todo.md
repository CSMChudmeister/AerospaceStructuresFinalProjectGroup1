# Task list (IDs match GitHub issues created by scripts/setup_github.ps1)
Size: XS/S/M. Every task: test first, PR, 1 approval, CI green (docs/GIT_WORKFLOW.md).

## M0 — Contract freeze
- [ ] **K1 (S)** Merge scaffold; everyone reviews `core/types.py` + conventions; add each person's GitHub handle to `.github/CODEOWNERS`.
- [ ] **ALL (XS)** Run `scripts/setup_windows.ps1` and `scripts/install_skills.ps1`; `pytest` passes locally.

## Kaden — mesh-io, materials, pipeline, CI
- [ ] **K2 (M)** `load_mesh`: meshio read, tet-only, `unit_scale`, orientation fix. AC: box + curved sample mesh load; mm->m verified.
- [ ] **K3 (M)** `segment_surface` feature-angle flood fill -> `surface_groups`. AC: box has 6 groups; cylinder has 3 (cap, cap, side).
- [ ] **K4 (S)** `load_stl_surface`, `mesh_quality_report`, helpful STL-as-mesh error.
- [ ] **K5 (M)** Materials DB >= 40 verified rows with sources + custom materials saved to user dir.
- [ ] **K6 (S)** `examples/data/` sample meshes (box, bracket) made with Gmsh; `docs/MESHING.md` tested end-to-end.
- [ ] **K7 (S)** At M2: remove xfail from integration test, finish `examples/run_cantilever.py`, tag `v0.1`.
- [ ] **K8 (M)** Help Shanko: wire real loaders into GUI after M1; review GUI PRs.

## Xander — solver
- [ ] **X1 (M)** Vectorised tet4 `Ke` (B matrix, V). AC: single-tet hand calc; symmetric; 6 zero eigenvalues.
- [ ] **X2 (S)** COO->CSR assembly. AC: matches dense assembly on a 2-element mesh.
- [ ] **X3 (M)** Dirichlet elimination (incl. non-zero values) + direct solve. AC: patch test to 1e-8.
- [ ] **X4 (S)** Reactions + equilibrium check + singular-system error.
- [ ] **X5 (M)** CG + preconditioner option; benchmark 50k elements < 60 s; write numbers to `docs/BENCHMARKS.md`.
- [ ] **X6 (S)** Convergence study on cantilever (tip deflection vs element count) vs beam theory.
- [ ] *Stretch* **X7** tet10 element (needs contract change issue first).

## Brian — conditions, post
- [ ] **B1 (S)** Selection helpers (plane, box, group).
- [ ] **B2 (S)** Supports -> fixed DOFs/values incl. rollers and prescribed displacement.
- [ ] **B3 (M)** Consistent nodal loads: force (area-weighted), pressure (normal, sign convention documented).
- [ ] **B4 (S)** Gravity body force.
- [ ] **B5 (M)** Element strain/stress recovery + von Mises. AC: uniaxial, pure shear, hydrostatic checks.
- [ ] **B6 (M)** Nodal averaging, principal stresses, safety factor field.
- [ ] **B7 (S)** Verification report: axial bar, cantilever, plate-with-hole (Kt ~ 3 for large plate) in `docs/VERIFICATION.md`.

## Shanko — viz, gui
- [ ] **S1 (M)** `build_grid`, `show_results` contour + colorbar + warp, using fake results.
- [x] **S2 (M)** GUI shell: open mesh, unit dropdown, material combo, central `QtInteractor`, mock-backed.
- [x] **S3 (M)** Face picking via `surface_groups` (highlight, multi-select) -> `Selection`.
- [x] **S4 (M)** Supports/loads panels (add/edit/delete) + glyphs (support symbols, force arrows).
- [ ] **S5 (S)** Run button in `QThread`, busy state, error dialog (singular matrix etc.).
- [ ] **S6 (M)** Results panel: field dropdown, deform slider, legend range, probe.
- [ ] **S7 (S)** Offscreen GUI smoke test; README screenshots. *Stretch:* PyInstaller exe.

## Manual acceptance script for the GUI (S-checklist)
1. Open `examples/data/bracket.msh` (mm). 2. Choose Aluminum 7075-T6. 3. Click bolt-hole face -> Fixed.
4. Click opposite face -> Force 1 kN. 5. Run. 6. Contour appears with colorbar in Pa/MPa; deformed shape scales.

## Checkpoint after M1 (all four): demo module tests, fix interface surprises before integrating.
