# Cantilever Mesh Convergence Study (Task X6)

Mesh refinement convergence study for linear-static `tet4` finite elements (`fesolver.solver.static.solve_static`) on a slender cantilever beam generated via `fesolver.testing.make_box_mesh`, compared against Euler-Bernoulli and Timoshenko beam theories.

## Reproducing

Run the convergence module from the repository root:

```powershell
.\.venv\Scripts\python.exe -m fesolver.solver.convergence
```

(Or `python -m fesolver.solver.convergence` with the virtual environment activated.)

## Beam Parameters & Analytical References

- **Geometry:** Rectangular cantilever beam `[0, L] x [0, b] x [0, h]` with `L = 1.0 m`, `b = 0.1 m`, `h = 0.1 m` (`L / h = 10.0`)
- **Section properties:** $A = b h = 0.01\text{ m}^2$, $I_y = \frac{b h^3}{12} = 8.3333 \times 10^{-6}\text{ m}^4$
- **Material:** Steel AISI 1020 (`E = 200 GPa`, `nu = 0.3`, `G = E / (2(1 + nu)) = 76.923 GPa`, `rho = 7850 kg/m^3`)
- **Supports:** All DOFs fixed (`u_x = u_y = u_z = 0`) on the `x = 0` face
- **Load:** Total transverse load `P = 1000 N` in `-Z`, applied as a uniform consistent surface traction (`-100 kPa`) integrated over the `+X` face triangles at `x = L` (`area * traction / 3` per triangle vertex)
- **Solver:** `solve_static(..., method="direct")` (Jacobi-equilibrated SuperLU)
- **Tip deflection metric:** Mean downward displacement $-\overline{u_z}$ across all nodes on `x = L`
- **Analytical references:**
  - **Euler-Bernoulli:**
    $$\delta_{\text{EB}} = \frac{P L^3}{3 E I_y} = 0.200000\text{ mm}\ (2.000000 \times 10^{-4}\text{ m})$$
  - **Timoshenko ($\kappa = 5/6$ for rectangular cross section):**
    $$\delta_{\text{Timo}} = \frac{P L^3}{3 E I_y} + \frac{P L}{\kappa G A} = 0.201560\text{ mm}\ (2.015600 \times 10^{-4}\text{ m})$$

## Measured Convergence Results

Refinements scale uniformly as `(10n, n, n)` (`dx = dy = dz = 0.1 / n` m) so both the span and cross-section are refined together without distorting element aspect ratios:

| Mesh (`nx x ny x nz`) | Elements (`tet4`) | Total DOFs (Free) | Mean Tip Deflection (mm) | Error vs. Euler-Bernoulli | Error vs. Timoshenko | Solve Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `10x1x1` | 60 | 132 (120) | 0.044217 | -77.89% | -78.06% | 0.003 |
| `20x2x2` | 480 | 567 (540) | 0.101526 | -49.24% | -49.63% | 0.008 |
| `30x3x3` | 1,620 | 1,488 (1,440) | 0.137777 | -31.11% | -31.64% | 0.024 |
| `40x4x4` | 3,840 | 3,075 (3,000) | 0.158655 | -20.67% | -21.29% | 0.061 |
| `60x6x6` | 12,960 | 8,967 (8,820) | 0.178780 | -10.61% | -11.30% | 0.280 |
| `80x8x8` | 30,720 | 19,683 (19,440) | 0.187367 | -6.32% | -7.04% | 2.005 |
| `100x10x10` | 60,000 | 36,663 (36,300) | 0.191703 | -4.15% | -4.89% | 5.232 |
| `120x12x12` | 103,680 | 61,347 (60,840) | 0.194171 | -2.91% | -3.67% | 13.764 |

*(Signed % error is `(FE - theory) / theory * 100`; negative values indicate the FE model is stiffer than beam theory.)*

## Why `tet4` Shear Locking Occurs & Convergence Behavior

1. **Severe stiffness on coarse meshes (`tet4` shear locking):** A linear 4-node tetrahedron (`tet4`) has linear displacement interpolation and therefore **constant strain** within each element. Under pure bending ($u_x \propto -x z$), exact beam kinematics require $\partial u_x / \partial z + \partial u_z / \partial x = 0$ (zero transverse shear strain), which varies linearly with $z$ and $x$. Because a `tet4` element cannot represent linear bending strain without introducing spurious constant shear strain $\gamma_{xz}$, a large share of bending work is erroneously absorbed as stiff shear strain energy. With only 1 element through the beam depth (`10x1x1`), the mesh recovers only `22%` of the analytical tip deflection (`-77.89%` error).
2. **Clearing locking via coupled axial + through-thickness refinement:** Refining both the length (`nx`) and cross-section (`ny, nz`) together reduces element size $h$ uniformly across the beam depth and span, allowing piecewise-constant strains to approximate the linear normal-strain profile $\varepsilon_{xx}(z)$ with diminishing parasitic shear. Tip deflection increases monotonically from `0.0442 mm` (`60` tets) to `0.1942 mm` (`103,680` tets), cutting error from `-78.06%` to `-3.67%` vs. Timoshenko (`-2.91%` vs. Euler-Bernoulli).
3. **3D clamped-root effect & residual offset:** Because all 3 displacement DOFs (`u_x = u_y = u_z = 0`) are restrained on the `x = 0` face, lateral Poisson contraction/expansion ($\nu = 0.3$) is prevented at the root, making the 3D elasticity boundary-value problem slightly stiffer than 1D Timoshenko beam theory even in the continuum limit.
