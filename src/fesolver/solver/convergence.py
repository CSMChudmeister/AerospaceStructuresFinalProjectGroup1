"""Mesh convergence study for a slender cantilever beam (tet4 vs. beam theory).

Run with:
    python -m fesolver.solver.convergence
"""
from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from fesolver.core.mesh_utils import tri_areas_normals
from fesolver.core.types import BoundaryConditions, FloatArray, Material, Mesh, dofs_of
from fesolver.solver.static import solve_static
from fesolver.testing import make_box_mesh

DEFAULT_REFINEMENTS: tuple[tuple[int, int, int], ...] = (
    (10, 1, 1),
    (20, 2, 2),
    (30, 3, 3),
    (40, 4, 4),
    (60, 6, 6),
    (80, 8, 8),
    (100, 10, 10),
    (120, 12, 12),
)


def _require_positive_real(value: object, name: str) -> float:
    """Validate that `value` is a finite positive real scalar (not bool) and return float."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return val


def _require_positive_int(value: object, name: str) -> int:
    """Validate that `value` is a positive integer (not bool) and return int."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    val = int(value)
    if val <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return val


@dataclass(frozen=True)
class CantileverSpec:
    """Slender cantilever beam geometry, material, and tip load (SI units)."""

    lx: float = 1.0
    ly: float = 0.1
    lz: float = 0.1
    tip_load: float = 1000.0
    youngs_modulus: float = 200e9
    poissons_ratio: float = 0.3
    density: float = 7850.0
    shear_correction: float = 5.0 / 6.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "lx", _require_positive_real(self.lx, "lx"))
        object.__setattr__(self, "ly", _require_positive_real(self.ly, "ly"))
        object.__setattr__(self, "lz", _require_positive_real(self.lz, "lz"))
        object.__setattr__(self, "tip_load", _require_positive_real(self.tip_load, "tip_load"))
        object.__setattr__(
            self,
            "youngs_modulus",
            _require_positive_real(self.youngs_modulus, "youngs_modulus"),
        )
        object.__setattr__(self, "density", _require_positive_real(self.density, "density"))
        object.__setattr__(
            self,
            "shear_correction",
            _require_positive_real(self.shear_correction, "shear_correction"),
        )
        if isinstance(self.poissons_ratio, bool) or not isinstance(
            self.poissons_ratio, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                f"poissons_ratio must be a real number, got {type(self.poissons_ratio).__name__}"
            )
        nu = float(self.poissons_ratio)
        if not math.isfinite(nu) or not -1.0 < nu < 0.5:
            raise ValueError(
                f"poissons_ratio must be finite and in (-1, 0.5), got {self.poissons_ratio!r}"
            )
        object.__setattr__(self, "poissons_ratio", nu)


@dataclass(frozen=True)
class ConvergenceRow:
    """Measured convergence diagnostics for a single cantilever mesh resolution (SI units + s)."""

    nx: int
    ny: int
    nz: int
    n_elements: int
    n_nodes: int
    n_dofs: int
    n_free_dofs: int
    tip_deflection_m: float
    eb_deflection_m: float
    timoshenko_deflection_m: float
    error_vs_eb_pct: float
    error_vs_timoshenko_pct: float
    solve_s: float


def analytical_cantilever_deflection(spec: CantileverSpec) -> tuple[float, float]:
    """Return (delta_euler_bernoulli, delta_timoshenko) tip deflections in metres.

    Uses I = ly * lz^3 / 12 (m^4), A = ly * lz (m^2), G = E / (2 * (1 + nu)) (Pa),
    and kappa = spec.shear_correction (5/6 for a rectangular cross section).
    """
    second_moment = spec.ly * (spec.lz**3) / 12.0
    area = spec.ly * spec.lz
    shear_modulus = spec.youngs_modulus / (2.0 * (1.0 + spec.poissons_ratio))
    if not math.isfinite(second_moment) or second_moment <= 0.0:
        raise ValueError("Second moment of area underflowed or overflowed.")
    if not math.isfinite(area) or area <= 0.0:
        raise ValueError("Cross-sectional area underflowed or overflowed.")
    if not math.isfinite(shear_modulus) or shear_modulus <= 0.0:
        raise ValueError("Shear modulus underflowed or overflowed.")

    bending_denom = 3.0 * spec.youngs_modulus * second_moment
    shear_denom = spec.shear_correction * shear_modulus * area
    if not math.isfinite(bending_denom) or bending_denom <= 0.0:
        raise ValueError("Bending stiffness denominator underflowed or overflowed.")
    if not math.isfinite(shear_denom) or shear_denom <= 0.0:
        raise ValueError("Shear stiffness denominator underflowed or overflowed.")

    delta_eb = (spec.tip_load * (spec.lx**3)) / bending_denom
    delta_shear = (spec.tip_load * spec.lx) / shear_denom
    delta_timo = delta_eb + delta_shear
    if (
        not math.isfinite(delta_eb)
        or delta_eb <= 0.0
        or not math.isfinite(delta_timo)
        or delta_timo <= 0.0
    ):
        raise ValueError("Analytical tip deflection underflowed or overflowed.")
    return delta_eb, delta_timo


def consistent_tip_traction_force(mesh: Mesh, lx: float, tip_load: float) -> FloatArray:
    """Distribute total -Z force `tip_load` (N) as uniform traction over the +X tip face at `lx` (m).

    Args:
        mesh: Volume tet4 mesh with nodes of shape (N, 3) in m and outward surface_tris (K, 3).
        lx: Beam length / tip face x-coordinate (m), strictly positive.
        tip_load: Total downward (-Z) load magnitude (N), strictly positive.

    Returns:
        Global consistent nodal force vector of shape (3N,) in N.
    """
    lx_val = _require_positive_real(lx, "lx")
    load_val = _require_positive_real(tip_load, "tip_load")

    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    if not np.all(np.isfinite(nodes)):
        raise ValueError("mesh.nodes must contain only finite coordinates.")
    if len(mesh.surface_tris) == 0:
        raise ValueError("mesh.surface_tris is empty; cannot select tip face.")
    if not np.issubdtype(mesh.surface_tris.dtype, np.integer):
        raise ValueError("mesh.surface_tris must have an integer dtype.")
    if mesh.surface_tris.min() < 0 or mesh.surface_tris.max() >= mesh.n_nodes:
        raise ValueError("mesh.surface_tris references node indices out of range.")

    tri_x = nodes[mesh.surface_tris, 0]
    tol = 1e-12 * lx_val
    on_tip_plane = np.all(np.isclose(tri_x, lx_val, rtol=0.0, atol=tol), axis=1)
    areas_all, normals_all = tri_areas_normals(nodes, mesh.surface_tris)
    tip_tri_mask = on_tip_plane & (normals_all[:, 0] > 0.99)
    selected_tris = mesh.surface_tris[tip_tri_mask]
    if len(selected_tris) == 0:
        raise ValueError(f"No +X surface triangles found on x = {lx_val} m face.")

    areas = areas_all[tip_tri_mask]
    total_area = float(np.sum(areas))
    if not math.isfinite(total_area) or total_area <= 0.0:
        raise ValueError("Selected tip face has zero or non-finite area.")

    traction = np.array([0.0, 0.0, -load_val / total_area], dtype=np.float64)
    if not np.all(np.isfinite(traction)):
        raise ValueError("Tip face traction overflowed to non-finite values.")
    tri_forces = (areas[:, None] / 3.0) * traction[None, :]  # (K_tip, 3)

    force_3d = np.zeros((mesh.n_nodes, 3), dtype=np.float64)
    np.add.at(force_3d, selected_tris.ravel(), np.repeat(tri_forces, 3, axis=0))
    force_flat = force_3d.ravel()
    if not np.all(np.isfinite(force_flat)):
        raise ValueError("Consistent nodal force vector overflowed to non-finite values.")
    return force_flat


def run_cantilever_case(
    spec: CantileverSpec,
    nx: int,
    ny: int,
    nz: int,
    *,
    method: Literal["direct", "cg"] = "direct",
) -> ConvergenceRow:
    """Build a box mesh (nx, ny, nz), solve the clamped cantilever, and compare to beam theory.

    Args:
        spec: Cantilever geometry (m), material (Pa, -, kg/m^3), and tip load (N).
        nx: Subdivisions along x (length), > 0.
        ny: Subdivisions along y (width), > 0.
        nz: Subdivisions along z (height), > 0.
        method: Linear solver passed to `solve_static` ("direct" or "cg").

    Returns:
        ConvergenceRow with element/DOF counts, mean tip deflection (m), analytical
        beam-theory deflections (m), signed percent errors (%), and solve time (s).
    """
    nx_i = _require_positive_int(nx, "nx")
    ny_i = _require_positive_int(ny, "ny")
    nz_i = _require_positive_int(nz, "nz")

    mesh = make_box_mesh(nx=nx_i, ny=ny_i, nz=nz_i, lx=spec.lx, ly=spec.ly, lz=spec.lz)
    material = Material(
        name="Steel AISI 1020",
        youngs_modulus=spec.youngs_modulus,
        poissons_ratio=spec.poissons_ratio,
        density=spec.density,
    )

    x_tol = 1e-9 * (spec.lx / nx_i)
    x0_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0, rtol=0.0, atol=x_tol))
    xmax_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], spec.lx, rtol=0.0, atol=x_tol))
    if len(x0_nodes) == 0 or len(xmax_nodes) == 0:
        raise ValueError("Expected non-empty clamped (x=0) and tip (x=lx) node sets.")

    fixed_dofs = dofs_of(x0_nodes)
    fixed_values = np.zeros(len(fixed_dofs), dtype=np.float64)
    force = consistent_tip_traction_force(mesh, spec.lx, spec.tip_load)
    bcs = BoundaryConditions(fixed_dofs=fixed_dofs, fixed_values=fixed_values, force=force)

    t0 = time.perf_counter()
    sol = solve_static(mesh, material, bcs, method=method)
    solve_s = time.perf_counter() - t0

    tip_deflection_m = float(-np.mean(sol.displacement[xmax_nodes, 2]))
    delta_eb, delta_timo = analytical_cantilever_deflection(spec)
    error_vs_eb_pct = 100.0 * (tip_deflection_m - delta_eb) / delta_eb
    error_vs_timoshenko_pct = 100.0 * (tip_deflection_m - delta_timo) / delta_timo

    return ConvergenceRow(
        nx=nx_i,
        ny=ny_i,
        nz=nz_i,
        n_elements=mesh.n_elements,
        n_nodes=mesh.n_nodes,
        n_dofs=3 * mesh.n_nodes,
        n_free_dofs=3 * mesh.n_nodes - len(fixed_dofs),
        tip_deflection_m=tip_deflection_m,
        eb_deflection_m=delta_eb,
        timoshenko_deflection_m=delta_timo,
        error_vs_eb_pct=error_vs_eb_pct,
        error_vs_timoshenko_pct=error_vs_timoshenko_pct,
        solve_s=solve_s,
    )


def run_convergence_study(
    spec: CantileverSpec | None = None,
    refinements: Sequence[tuple[int, int, int]] | None = None,
    *,
    method: Literal["direct", "cg"] = "direct",
) -> list[ConvergenceRow]:
    """Run the cantilever mesh convergence study across `(nx, ny, nz)` mesh refinements.

    Args:
        spec: Optional CantileverSpec (defaults to 1.0 x 0.1 x 0.1 m steel beam, 1000 N load).
        refinements: Non-empty sequence of (nx, ny, nz) positive integer tuples.
        method: Linear solver passed to `solve_static` ("direct" or "cg").

    Returns:
        List of ConvergenceRow entries in the order of `refinements` (lengths in m, time in s).
    """
    active_spec = spec if spec is not None else CantileverSpec()
    active_refs = list(DEFAULT_REFINEMENTS if refinements is None else refinements)
    if len(active_refs) == 0:
        raise ValueError("refinements must be non-empty.")

    validated_refs: list[tuple[int, int, int]] = []
    for idx, entry in enumerate(active_refs):
        if len(entry) != 3:
            raise ValueError(
                f"refinements[{idx}] must be a 3-tuple (nx, ny, nz), got length {len(entry)}"
            )
        nx, ny, nz = entry
        validated_refs.append(
            (
                _require_positive_int(nx, f"refinements[{idx}][0]"),
                _require_positive_int(ny, f"refinements[{idx}][1]"),
                _require_positive_int(nz, f"refinements[{idx}][2]"),
            )
        )

    return [
        run_cantilever_case(active_spec, nx, ny, nz, method=method)
        for nx, ny, nz in validated_refs
    ]


def format_markdown_table(rows: Sequence[ConvergenceRow]) -> str:
    """Format ConvergenceRow entries (m, %, s) as a GitHub-flavored Markdown table."""
    lines = [
        "| Mesh (`nx x ny x nz`) | Elements (`tet4`) | Total DOFs (Free) | Mean Tip Deflection (mm) | Error vs. Euler-Bernoulli | Error vs. Timoshenko | Solve Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r.nx}x{r.ny}x{r.nz}` | {r.n_elements:,} | {r.n_dofs:,} ({r.n_free_dofs:,}) | "
            f"{r.tip_deflection_m * 1e3:.6f} | {r.error_vs_eb_pct:+.2f}% | "
            f"{r.error_vs_timoshenko_pct:+.2f}% | {r.solve_s:.3f} |"
        )
    return "\n".join(lines)


def main() -> None:
    """Run the default cantilever convergence study and print parameters and Markdown table."""
    spec = CantileverSpec()
    delta_eb, delta_timo = analytical_cantilever_deflection(spec)
    print("=== Cantilever Beam Parameters ===")
    print(f"Geometry:           {spec.lx} m x {spec.ly} m x {spec.lz} m (L/h = {spec.lx / spec.lz:.1f})")
    print(f"Material:           E = {spec.youngs_modulus / 1e9:.1f} GPa, nu = {spec.poissons_ratio}")
    print(f"Tip load (total):   {spec.tip_load:.1f} N (-Z consistent face traction at x = L)")
    print(f"Euler-Bernoulli:    {delta_eb * 1e3:.6f} mm ({delta_eb:.6e} m)")
    print(
        f"Timoshenko (k=5/6): {delta_timo * 1e3:.6f} mm ({delta_timo:.6e} m)"
    )
    print()

    rows = run_convergence_study(spec)
    print(format_markdown_table(rows))


if __name__ == "__main__":
    main()
