"""Benchmark direct vs. Jacobi-preconditioned CG linear static solvers on 50k+ tet4 meshes.

Run with:
    python -m fesolver.solver.benchmark
"""
from __future__ import annotations

import ctypes
import os
import platform
import time
from dataclasses import dataclass

import numpy as np
import scipy

from fesolver.core.types import BoundaryConditions, Material, dofs_of
from fesolver.solver.assembly import assemble_stiffness
from fesolver.solver.static import _partition_dirichlet, _solve_cg, _solve_direct, solve_static
from fesolver.testing import make_box_mesh


@dataclass(frozen=True)
class BenchmarkResult:
    """Measured timings and accuracy diagnostics for a single mesh configuration."""

    label: str
    nx: int
    ny: int
    nz: int
    lx: float
    ly: float
    lz: float
    n_elements: int
    n_nodes: int
    n_dofs: int
    n_free_dofs: int
    k_ff_nnz: int
    mesh_s: float
    assembly_s: float
    direct_solve_s: float
    direct_total_s: float
    cg_solve_s: float
    cg_total_s: float
    cg_iters: int
    rel_residual: float
    force_equil_abs: float
    force_equil_rel: float
    moment_equil_abs: float
    rel_disp_vs_direct: float
    rel_react_vs_direct: float


def _windows_ram_gb() -> float | None:
    """Return physical RAM in GiB on Windows, or None on other platforms."""
    if os.name != "nt":
        return None

    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = _MemoryStatusEx()
    stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
        return stat.ullTotalPhys / (1024.0**3)
    return None


def _cpu_description() -> str:
    """Best-effort CPU description using stdlib."""
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                return str(name).strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def run_benchmark_case(
    label: str,
    *,
    nx: int,
    ny: int,
    nz: int,
    lx: float,
    ly: float,
    lz: float,
    rtol: float = 1e-10,
) -> BenchmarkResult:
    """Build a box mesh, solve with both direct and CG, and collect timings & errors."""
    steel = Material(
        name="Steel AISI 1020",
        youngs_modulus=200e9,
        poissons_ratio=0.3,
        density=7850.0,
    )

    t0 = time.perf_counter()
    mesh = make_box_mesh(nx=nx, ny=ny, nz=nz, lx=lx, ly=ly, lz=lz)
    mesh_s = time.perf_counter() - t0

    x0_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0))
    xmax_nodes = np.flatnonzero(np.isclose(mesh.nodes[:, 0], lx))
    fixed_dofs = dofs_of(x0_nodes)
    fixed_values = np.zeros(len(fixed_dofs), dtype=np.float64)

    force = np.zeros(3 * mesh.n_nodes, dtype=np.float64)
    force[3 * xmax_nodes + 2] = -1000.0 / len(xmax_nodes)
    bcs = BoundaryConditions(fixed_dofs=fixed_dofs, fixed_values=fixed_values, force=force)

    t0 = time.perf_counter()
    K = assemble_stiffness(mesh, steel)
    assembly_s = time.perf_counter() - t0

    K_ff, rhs, free_dofs, _ = _partition_dirichlet(K, bcs)

    # Pure solve times (already-assembled K_ff, rhs)
    t0 = time.perf_counter()
    _solve_direct(K_ff, rhs)
    direct_solve_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    u_cg_free = _solve_cg(K_ff, rhs, rtol=rtol)
    cg_solve_s = time.perf_counter() - t0

    # End-to-end solve_static times (assembly + BCs + solve + reactions + equilibrium)
    t0 = time.perf_counter()
    sol_direct = solve_static(mesh, steel, bcs, method="direct")
    direct_total_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    sol_cg = solve_static(mesh, steel, bcs, method="cg", rtol=rtol)
    cg_total_s = time.perf_counter() - t0

    # Count CG iterations separately so callback overhead does not affect timed runs.
    iters = 0

    def _count(_xk: np.ndarray) -> None:
        nonlocal iters
        iters += 1

    _solve_cg(K_ff, rhs, rtol=rtol, callback=_count)

    rel_residual = float(np.linalg.norm(K_ff @ u_cg_free - rhs) / np.linalg.norm(rhs))
    force_3d = force.reshape(mesh.n_nodes, 3)
    residual_3d = sol_cg.reactions + force_3d
    force_equil_abs = float(np.linalg.norm(residual_3d.sum(axis=0)))
    force_scale = float(np.sum(np.abs(sol_cg.reactions)) + np.sum(np.abs(force_3d)))
    force_equil_rel = force_equil_abs / force_scale
    lever = mesh.nodes - np.mean(mesh.nodes, axis=0, keepdims=True)
    moment_equil_abs = float(np.linalg.norm(np.sum(np.cross(lever, residual_3d), axis=0)))

    rel_disp_vs_direct = float(
        np.linalg.norm(sol_cg.displacement - sol_direct.displacement)
        / np.linalg.norm(sol_direct.displacement)
    )
    rel_react_vs_direct = float(
        np.linalg.norm(sol_cg.reactions - sol_direct.reactions)
        / np.linalg.norm(sol_direct.reactions)
    )

    return BenchmarkResult(
        label=label,
        nx=nx,
        ny=ny,
        nz=nz,
        lx=lx,
        ly=ly,
        lz=lz,
        n_elements=mesh.n_elements,
        n_nodes=mesh.n_nodes,
        n_dofs=3 * mesh.n_nodes,
        n_free_dofs=len(free_dofs),
        k_ff_nnz=int(K_ff.nnz),
        mesh_s=mesh_s,
        assembly_s=assembly_s,
        direct_solve_s=direct_solve_s,
        direct_total_s=direct_total_s,
        cg_solve_s=cg_solve_s,
        cg_total_s=cg_total_s,
        cg_iters=iters,
        rel_residual=rel_residual,
        force_equil_abs=force_equil_abs,
        force_equil_rel=force_equil_rel,
        moment_equil_abs=moment_equil_abs,
        rel_disp_vs_direct=rel_disp_vs_direct,
        rel_react_vs_direct=rel_react_vs_direct,
    )


def main() -> None:
    """Run the 50k+ element solver benchmarks and print system + timing summaries."""
    ram_gb = _windows_ram_gb()
    ram_str = f"{ram_gb:.1f} GiB" if ram_gb is not None else "unknown"
    print("=== Environment ===")
    print(f"OS:       {platform.platform()}")
    print(f"CPU:      {_cpu_description()} ({os.cpu_count()} logical cores)")
    print(f"RAM:      {ram_str}")
    print(f"Python:   {platform.python_version()}")
    print(f"NumPy:    {np.__version__}")
    print(f"SciPy:    {scipy.__version__}")
    print()

    cases = [
        run_benchmark_case(
            "3D Block (21x20x20)",
            nx=21,
            ny=20,
            nz=20,
            lx=1.0,
            ly=0.2,
            lz=0.2,
        ),
        run_benchmark_case(
            "Cantilever Beam (50x13x13)",
            nx=50,
            ny=13,
            nz=13,
            lx=2.0,
            ly=0.1,
            lz=0.1,
        ),
    ]

    for res in cases:
        print(f"=== {res.label} ===")
        print(
            f"Mesh: {res.nx}x{res.ny}x{res.nz} ({res.lx}m x {res.ly}m x {res.lz}m) -> "
            f"{res.n_elements:,} tets, {res.n_nodes:,} nodes, "
            f"{res.n_dofs:,} total DOFs ({res.n_free_dofs:,} free), K_ff nnz={res.k_ff_nnz:,}"
        )
        print(f"Mesh build:          {res.mesh_s:.3f} s")
        print(f"Stiffness assembly:  {res.assembly_s:.3f} s")
        print(f"Direct solve only:   {res.direct_solve_s:.3f} s")
        print(f"Direct total:        {res.direct_total_s:.3f} s")
        print(f"CG solve only:       {res.cg_solve_s:.3f} s ({res.cg_iters} iters)")
        print(f"CG total:            {res.cg_total_s:.3f} s")
        print(f"CG rel residual:     {res.rel_residual:.3e}")
        print(
            f"Equilibrium error:   |sum(R+f)|={res.force_equil_abs:.3e} N "
            f"(rel={res.force_equil_rel:.3e}), |sum(r x (R+f))|={res.moment_equil_abs:.3e} N*m"
        )
        print(
            f"CG vs Direct:        disp rel={res.rel_disp_vs_direct:.3e}, "
            f"react rel={res.rel_react_vs_direct:.3e}"
        )
        print()


if __name__ == "__main__":
    main()
