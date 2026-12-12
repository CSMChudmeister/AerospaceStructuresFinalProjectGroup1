"""Offscreen smoke tests for the GUI shell (S2). Marked `gui`: skipped in CI.

Run locally with:  pytest -q -m gui
"""
import os

import numpy as np
import pytest

pytestmark = pytest.mark.gui

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pyvistaqt")
pv = pytest.importorskip("pyvista")

from fesolver.core.types import Study  # noqa: E402
from fesolver.gui.backend import UNIT_SCALES, MockBackend  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def window(qapp):
    from fesolver.gui.main_window import MainWindow

    errors: list[str] = []
    w = MainWindow(backend=MockBackend(), off_screen=True)
    w.report_error = errors.append          # no modal dialogs in tests
    w.errors = errors
    yield w
    w.close()


def test_window_constructs_with_interactor(window):
    from pyvistaqt import QtInteractor

    assert isinstance(window.plotter, QtInteractor)
    assert window.centralWidget() is not None


def test_unit_combo_lists_units_default_mm(window):
    items = [window.unit_combo.itemText(i) for i in range(window.unit_combo.count())]
    assert items == list(UNIT_SCALES)
    assert window.unit_combo.currentText() == "mm"
    assert window.unit_scale == pytest.approx(1e-3)


def test_material_combo_filled_from_backend(window):
    names = [window.material_combo.itemText(i) for i in range(window.material_combo.count())]
    assert names == MockBackend().list_materials()
    window.material_combo.setCurrentIndex(len(names) - 1)
    assert window.material.name == names[-1]
    assert "E =" in window.material_info.text()


def test_open_mesh_draws_it(window):
    window.open_mesh("box.msh")
    assert window.mesh is not None
    assert window.mesh.n_nodes > 0
    assert "box.msh" in window.mesh_info.text()
    assert len(window.plotter.renderer.actors) > 0


def test_changing_unit_reloads_mesh(window):
    window.open_mesh("box.msh")                 # mm by default
    mm_nodes = window.mesh.nodes.copy()
    window.unit_combo.setCurrentText("m")
    np.testing.assert_allclose(window.mesh.nodes, mm_nodes / 1e-3, rtol=1e-12)


def test_build_study(window):
    assert window.build_study() is None and window.errors   # no mesh yet -> error reported
    window.open_mesh("box.msh")
    study = window.build_study()
    assert isinstance(study, Study)
    assert study.mesh is window.mesh and study.material == window.material
    assert study.supports == [] and study.loads == []


def test_open_mesh_failure_reports_error(qapp):
    from fesolver.gui.main_window import MainWindow

    class Broken(MockBackend):
        def load_mesh(self, path, unit_scale):
            raise ValueError("not a volume mesh")

    w = MainWindow(backend=Broken(), off_screen=True)
    errors: list[str] = []
    w.report_error = errors.append
    w.open_mesh("bad.stl")
    assert w.mesh is None
    assert errors and "not a volume mesh" in errors[0]
    w.close()
