"""Manual acceptance script for the GUI (tasks/todo.md) run offscreen on the real modules:
bracket.msh in mm -> Aluminum 7075-T6 -> click a bolt hole, fix it -> click the far end face,
1 kN -> Run -> contour. Marked `gui` (skipped in CI); run with:  pytest -q -m gui
"""
import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.gui

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pyvistaqt")
pytest.importorskip("pyvista")

from fesolver.core.types import ForceLoad  # noqa: E402
from fesolver.gui.backend import RealBackend  # noqa: E402

BRACKET = Path(__file__).resolve().parents[2] / "examples" / "data" / "bracket.msh"


@pytest.fixture
def window():
    from PySide6.QtWidgets import QApplication

    from fesolver.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(off_screen=True)             # no backend argument: what `fesolver` starts
    w.errors = []
    w.report_error = lambda message, details="": w.errors.append(message)
    yield w
    w.close()
    app.processEvents()


def _click_face_at(window, centre):
    """Click, at its on-screen pixel, a visible triangle of the face centred on `centre` (m)."""
    mesh, renderer = window.mesh, window.plotter.renderer
    centroids = mesh.nodes[mesh.surface_tris].mean(axis=1)
    groups = np.unique(mesh.surface_groups)
    middles = np.array([0.5 * (centroids[mesh.surface_groups == g].min(axis=0)
                               + centroids[mesh.surface_groups == g].max(axis=0)) for g in groups])
    face = groups[np.linalg.norm(middles - centre, axis=1).argmin()]
    for tri in np.flatnonzero(mesh.surface_groups == face):
        renderer.SetWorldPoint(*centroids[tri], 1.0)
        renderer.WorldToDisplay()
        x, y, _ = renderer.GetDisplayPoint()
        window.click_at(round(x), round(y))
        if window.faces.faces == [face]:        # otherwise that triangle is hidden: next one
            return
    pytest.fail(f"no visible triangle on the face at {centre}")


def test_acceptance_script_on_bracket(window):
    from fesolver.gui.screenshots import solve

    assert type(window.backend) is RealBackend
    window.unit_combo.setCurrentText("mm")
    window.plotter.window_size = (900, 700)     # an unshown off-screen widget has size 0x0
    window.open_mesh(BRACKET)
    window.material_combo.setCurrentText("Aluminum 7075-T6")
    assert window.material.name == "Aluminum 7075-T6"

    window._exec_dialog = lambda dialog: True           # press OK on the default: fully fixed
    _click_face_at(window, [0.04, 0.05, 0.01])          # bolt hole
    window.open_condition_dialog("support")
    assert window.setup.supports[0].fixed == (True, True, True)
    _click_face_at(window, [0.2, 0.05, 0.01])           # far end face
    assert window.add_condition(ForceLoad("Force 1 kN", window.selection(), (0, 0, -1000.0)))

    solve(window)
    assert window.errors == []
    assert window.showing_results
    assert list(window.plotter.scalar_bars.keys()) == ["Von Mises stress [Pa]"]

    res, mesh = window.results, window.mesh
    # statics by hand: the hole carries 1 kN up, and nothing else reacts
    np.testing.assert_allclose(res.reactions.sum(axis=0), [0, 0, 1000.0], atol=1e-3)
    hole = np.unique(mesh.surface_tris[window.setup.supports[0].selection.tri_ids])
    assert np.all(res.displacement[hole] == 0)
    end = np.isclose(mesh.nodes[:, 0], 0.2)
    assert res.displacement[end, 2].mean() < 0          # the loaded end goes down
    # every field in the dropdown draws
    for field in res.scalar_fields():
        window.field_combo.setCurrentText(field)
        assert list(window.plotter.scalar_bars.keys()) == [field]
