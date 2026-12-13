# Verification Report (Task B7)

Three benchmarks with known answers, run through the full pipeline
(`Study` -> conditions -> solver -> post). All use linear tetrahedra (`tet4`) and SI units.

| Benchmark | Quantity | Theory | FE | Error |
|---|---|---:|---:|---:|
| Axial bar | Tip displacement | 4.878e-6 m | 4.821e-6 m | -1.2 % |
| | Mid-length stress | 1.000 MPa | 1.000 MPa | < 0.001 % |
| Cantilever | Tip deflection | 0.581 mm | 0.540 mm | -7.0 % |
| | Mid-span bending stress | 3.00 MPa | 2.85 MPa | -5.2 % |
| Plate with hole | Stress concentration, peak node | 3.032 | 3.066 | +1.1 % |
| | Stress concentration, crown mean | 3.032 | 2.965 | -2.2 % |

In every case the wall reaction equals the applied load to better than 1e-6 relative.

## 1. Axial bar

`python verify_axial.py`

- **Model:** 1.0 x 0.1 x 0.1 m steel bar (AISI 1020, E = 205 GPa), 240 elements, fully fixed at x = 0, 10 kN pull on the other end.
- **Theory:** u = PL/(AE), stress = P/A.
- **Why the displacement is 1.2 % low:** the clamp stops the end section contracting sideways (Poisson effect), which PL/(AE) does not model. Replacing the clamp with rollers on three perpendicular faces, so the bar can contract freely, gives displacement and stress equal to theory to about 1e-13 on the same mesh. With the clamp, a 40x8x8 mesh reduces the difference to 0.4 %.

## 2. Cantilever

`python examples/run_cantilever.py`

- **Model:** 1.0 x 0.1 x 0.1 m beam, aluminum 6061-T6, 80x8x8 box mesh (30,720 elements), fixed at x = 0, 1 kN downward on the free end.
- **Theory (Euler-Bernoulli):** tip deflection = PL^3/(3EI), bending stress = Mz/I. The FE stress is a least-squares fit of element stresses to Mz/I between 40 % and 60 % of the span, away from the clamp.
- **Why it is low:** `tet4` has constant strain in each element, so it is too stiff in bending. The error is a mesh effect: 20x3x3 is 39 % low, 80x8x8 is 7.0 % low. [CONVERGENCE.md](CONVERGENCE.md) has the full refinement study.

## 3. Plate with a circular hole

`python verify_plate.py [size]` (needs gmsh: `pip install -e .[meshing]`)

- **Model:** 1.4 x 1.0 x 0.01 m steel plate, hole diameter 0.1 m, fixed at one end, 10 kN pull on the other (1 MPa on the gross section W t).
- **Theory:** an infinitely wide plate has Kt = 3. This one has d/W = 0.1, so Heywood's finite-width formula applies: Kt(net) = 2 + (1 - d/W)^3 = 2.729, which is Kt(gross) = 2.729 / 0.9 = 3.032.
- **Measured:** highest nodal axial stress on the hole, and the mean over the crown (hole nodes with |x| < r/10).

| Element size at hole | Elements | Kt, peak node | Error | Kt, crown mean | Error |
|---:|---:|---:|---:|---:|---:|
| 12 mm | 12,035 | 2.980 | -1.7 % | 2.762 | -8.9 % |
| 6 mm | 15,794 | 2.978 | -1.8 % | 2.912 | -4.0 % |
| 3 mm (default) | 23,471 | 3.066 | +1.1 % | 2.965 | -2.2 % |
| 2 mm | 32,801 | 3.088 | +1.9 % | 2.980 | -1.7 % |

- The peak is at the top or bottom of the hole on every mesh, where theory puts it.
- The crown mean rises steadily towards theory. The peak node does not settle in the same way: it is one node out of hundreds, so it picks up element-to-element scatter. Quote Kt as 3.0 to 3.1, not to three decimals.
- Exact element counts can vary with the gmsh version (4.15.2 here).

## What this does not cover

- Pressure, gravity and roller supports are checked by hand calculations in `tests/test_conditions.py`, not by a benchmark here.
- No comparison against another FE program has been made.
- Peak stress at a fully clamped edge is not verified: it is a stress concentration that depends on the mesh.
