"""Runs a study off the GUI thread. Owner: Shanko.  Spec: spec/SPEC-gui.md (S5)

`SolveWorker` is moved to a `QThread`; its `run` slot calls `backend.run_study` there and
reports back with signals, which Qt delivers on the GUI thread. Rendering stays on the GUI
thread (VTK is not thread-safe): the worker never touches the plotter.
"""
from __future__ import annotations

import time
import traceback

from PySide6.QtCore import QObject, Signal, Slot

from fesolver.core.types import Study
from fesolver.gui.runner import check_results, describe_error


class SolveWorker(QObject):
    succeeded = Signal(object, float)   # Results, wall time [s]
    failed = Signal(str, str)           # dialog message, traceback for "Show Details"

    def __init__(self, backend, study: Study) -> None:
        super().__init__()
        self.backend = backend
        self.study = study

    @Slot()
    def run(self) -> None:
        t0 = time.perf_counter()
        try:
            results = self.backend.run_study(self.study)
            check_results(results)
        except Exception as exc:  # every failure becomes a dialog, never a dead thread
            self.failed.emit(describe_error(exc), traceback.format_exc())
        else:
            self.succeeded.emit(results, time.perf_counter() - t0)
