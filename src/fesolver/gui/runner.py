"""Checks around a run and user-facing error messages. Owner: Shanko.  Spec: spec/SPEC-gui.md (S5)

No Qt here (testable in CI). The window calls `preflight` before starting the worker thread,
the worker calls `check_results` on what the pipeline returns, and `describe_error` turns any
exception from the run into the text of the error dialog. None of this is numerics: it only
inspects the inputs/outputs the other modules produce.
"""
from __future__ import annotations

import numpy as np

from fesolver.core.types import Results, Study

SINGULAR_HELP = (
    "The stiffness matrix is singular: the part can still move as a rigid body.\n"
    "Add supports that stop it translating and rotating in every direction, e.g. one "
    "fully fixed face, or rollers on three faces that are not parallel."
)


class SolveError(RuntimeError):
    """A run finished but its output cannot be shown (e.g. NaN from a singular system)."""


def preflight(study: Study) -> list[str]:
    """Problems that make running pointless; empty list means go ahead."""
    problems = []
    if not study.supports:
        problems.append("Add at least one support: without one the part is free to move and "
                        "the stiffness matrix is singular.")
    prescribed = any(v != 0.0 for s in study.supports
                     for f, v in zip(s.fixed, s.values, strict=True) if f)
    if not study.loads and not prescribed:
        problems.append("Add at least one load (or a non-zero prescribed displacement): "
                        "with nothing applied every result is zero.")
    return problems


def check_results(results: Results) -> None:
    """Raise `SolveError` if the displacement is not finite (singular or ill-posed system)."""
    if not np.all(np.isfinite(results.displacement)):
        raise SolveError("The solution is not finite: the stiffness matrix is singular "
                         "or very badly conditioned.")


def _is_singular(exc: BaseException) -> bool:
    return isinstance(exc, np.linalg.LinAlgError) or "singular" in str(exc).lower()


def describe_error(exc: BaseException) -> str:
    """The message shown in the run error dialog for `exc`."""
    if _is_singular(exc):
        return f"The analysis failed.\n\n{SINGULAR_HELP}\n\nDetails: {exc}"
    if isinstance(exc, NotImplementedError):
        return ("The analysis could not run because part of the solver is not finished yet "
                f"({exc}).\nTry `fesolver --mock` to exercise the GUI with fake results.")
    if isinstance(exc, MemoryError):
        return ("The analysis ran out of memory. Use a coarser mesh (fewer elements) "
                "and run again.")
    return f"The analysis failed.\n\n{type(exc).__name__}: {exc}"
