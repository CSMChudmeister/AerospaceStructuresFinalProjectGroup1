"""End-to-end glue. Owner: Kaden. The GUI and scripts both call this; nothing else orchestrates."""
from __future__ import annotations

from fesolver.conditions import build_boundary_conditions
from fesolver.core.types import Results, Study
from fesolver.post import compute_results
from fesolver.solver import solve_static


def run_study(study: Study) -> Results:
    bcs = build_boundary_conditions(study)
    solution = solve_static(study.mesh, study.material, bcs)
    return compute_results(study.mesh, study.material, solution)
