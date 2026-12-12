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
    w.report_error = lambda message, details="": errors.append(message)   # no modal dialogs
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
    w.report_error = lambda message, details="": errors.append(message)
    w.open_mesh("bad.stl")
    assert w.mesh is None
    assert errors and "not a volume mesh" in errors[0]
    w.close()


# ----------------------------------------------------------------------------- face picking (S3)
def _face_tris(mesh, face):
    return np.flatnonzero(mesh.surface_groups == face)


def test_pick_highlights_face_and_updates_label(window):
    window.open_mesh("box.msh")
    tri = int(_face_tris(window.mesh, 2)[0])
    window.pick_tri(tri)
    np.testing.assert_array_equal(window.selection().tri_ids, _face_tris(window.mesh, 2))
    assert "highlight" in window.plotter.renderer.actors
    assert "1 face" in window.selection_info.text()


def test_shift_pick_multi_select_and_clear(window):
    window.open_mesh("box.msh")
    window.pick_tri(int(_face_tris(window.mesh, 0)[0]))
    window.pick_tri(int(_face_tris(window.mesh, 5)[0]), additive=True)
    assert len(window.selection().tri_ids) == 16
    window.clear_button.click()
    assert window.selection().tri_ids.size == 0
    assert "highlight" not in window.plotter.renderer.actors


def test_reload_clears_selection(window):
    window.open_mesh("box.msh")
    window.pick_tri(0)
    window.unit_combo.setCurrentText("m")
    assert window.selection().tri_ids.size == 0


def test_click_in_viewport_picks_surface(window):
    window.open_mesh("box.msh")
    window.plotter.window_size = (400, 300)     # an unshown off-screen widget has size 0x0
    window.plotter.view_xy()
    window.plotter.render()
    w, h = window.plotter.window_size
    window.click_at(w // 2, h // 2)
    assert window.selection().tri_ids.size > 0
    window.click_at(1, 1)                       # background, no shift -> clears
    assert window.selection().tri_ids.size == 0


def test_selection_before_mesh_is_empty(window):
    assert window.selection().tri_ids.size == 0


# ----------------------------------------------------------------------------- supports/loads (S4)
from fesolver.core.types import (  # noqa: E402
    FixedSupport,
    ForceLoad,
    GravityLoad,
    PressureLoad,
)


def _pick_face(window, face):
    window.pick_tri(int(_face_tris(window.mesh, face)[0]))


def _accept_with(fill):
    """A stand-in for QDialog.exec: fill in the dialog's widgets, then 'press OK'."""
    def run(dialog):
        fill(dialog)
        return True
    return run


def test_panels_enabled_after_mesh(window):
    assert not window.supports_box.isEnabled() and not window.loads_box.isEnabled()
    window.open_mesh("box.msh")
    assert window.supports_box.isEnabled() and window.loads_box.isEnabled()


def test_add_fixed_support_from_dialog(window):
    window.open_mesh("box.msh")
    _pick_face(window, 0)
    window._exec_dialog = _accept_with(lambda d: None)      # defaults: fully fixed
    window.add_support_button.click()
    assert window.errors == []
    [sup] = window.setup.supports
    assert isinstance(sup, FixedSupport) and sup.fixed == (True, True, True)
    np.testing.assert_array_equal(sup.selection.tri_ids, _face_tris(window.mesh, 0))
    assert window.support_list.count() == 1
    assert window.support_list.item(0).text().startswith("Fixed 1: fixed")
    assert "glyphs-supports" in window.plotter.renderer.actors


def test_add_roller_with_prescribed_value(window):
    window.open_mesh("box.msh")
    _pick_face(window, 1)

    def fill(d):
        d.fixed_checks[0].setChecked(False)
        d.fixed_checks[1].setChecked(False)
        d.value_edits[2].setText("1e-3")
    window._exec_dialog = _accept_with(fill)
    window.add_support_button.click()
    sup = window.setup.supports[0]
    assert sup.fixed == (False, False, True) and sup.values == (0.0, 0.0, 1e-3)


def test_add_support_without_selection_reports_error(window):
    window.open_mesh("box.msh")
    window._exec_dialog = _accept_with(lambda d: None)
    window.add_support_button.click()
    assert window.setup.supports == []
    assert window.errors and "elect" in window.errors[0]


def test_cancelled_dialog_adds_nothing(window):
    window.open_mesh("box.msh")
    _pick_face(window, 0)
    window._exec_dialog = lambda d: False
    window.add_support_button.click()
    window.add_load_button.click()
    assert window.setup.supports == [] and window.setup.loads == [] and window.errors == []


def test_add_force_pressure_gravity(window):
    window.open_mesh("box.msh")
    _pick_face(window, 5)

    def force(d):
        d.type_combo.setCurrentText("Force")
        d.force_edits[2].setText("-1000")
    window._exec_dialog = _accept_with(force)
    window.add_load_button.click()

    def pressure(d):
        d.type_combo.setCurrentText("Pressure")
        d.pressure_edit.setText("2e5")
    window._exec_dialog = _accept_with(pressure)
    window.add_load_button.click()

    window._exec_dialog = _accept_with(lambda d: d.type_combo.setCurrentText("Gravity"))
    window.add_load_button.click()

    assert window.errors == []
    f, p, g = window.setup.loads
    assert isinstance(f, ForceLoad) and f.force == (0.0, 0.0, -1000.0) and f.name == "Force 1"
    assert isinstance(p, PressureLoad) and p.pressure == 2e5 and p.name == "Pressure 1"
    assert isinstance(g, GravityLoad) and g.acceleration == (0.0, 0.0, -9.81)
    assert window.load_list.count() == 3
    for name in ("glyphs-force", "glyphs-pressure", "glyphs-gravity"):
        assert name in window.plotter.renderer.actors


def test_bad_number_reports_error(window):
    window.open_mesh("box.msh")
    _pick_face(window, 5)

    def fill(d):
        d.type_combo.setCurrentText("Force")
        d.force_edits[0].setText("lots")
    window._exec_dialog = _accept_with(fill)
    window.add_load_button.click()
    assert window.setup.loads == []
    assert window.errors and "lots" in window.errors[0]


def test_edit_keeps_selection_unless_asked(window):
    window.open_mesh("box.msh")
    _pick_face(window, 5)
    window.add_condition(ForceLoad("F", window.selection(), (1.0, 0.0, 0.0)))
    _pick_face(window, 0)                         # a different face is now selected
    window.load_list.setCurrentRow(0)

    def fill(d):
        assert d.type_combo.currentText() == "Force" and d.force_edits[0].text() == "1"
        d.force_edits[0].setText("2")
    window._exec_dialog = _accept_with(fill)
    window.edit_load_button.click()
    load = window.setup.loads[0]
    assert load.force == (2.0, 0.0, 0.0)
    np.testing.assert_array_equal(load.selection.tri_ids, _face_tris(window.mesh, 5))

    def reselect(d):
        d.reselect_check.setChecked(True)
    window._exec_dialog = _accept_with(reselect)
    window.edit_load_button.click()
    np.testing.assert_array_equal(window.setup.loads[0].selection.tri_ids,
                                  _face_tris(window.mesh, 0))


def test_delete_condition(window):
    window.open_mesh("box.msh")
    _pick_face(window, 0)
    window.add_condition(FixedSupport("S", window.selection()))
    window.add_condition(GravityLoad())
    window.support_list.setCurrentRow(0)
    window.delete_support_button.click()
    window.load_list.setCurrentRow(0)
    window.delete_load_button.click()
    assert window.setup.supports == [] and window.setup.loads == []
    assert window.support_list.count() == 0 and window.load_list.count() == 0
    assert "glyphs-supports" not in window.plotter.renderer.actors


def test_edit_and_delete_need_a_row(window):
    window.open_mesh("box.msh")
    assert not window.edit_support_button.isEnabled()
    assert not window.delete_load_button.isEnabled()
    window.add_condition(GravityLoad())
    window.load_list.setCurrentRow(0)
    assert window.edit_load_button.isEnabled() and window.delete_load_button.isEnabled()


def test_build_study_includes_conditions(window):
    window.open_mesh("box.msh")
    _pick_face(window, 0)
    sup = FixedSupport("S", window.selection())
    window.add_condition(sup)
    window.add_condition(GravityLoad())
    study = window.build_study()
    assert study.supports == [sup] and study.loads == [GravityLoad()]


def test_unit_change_keeps_conditions_new_file_clears(window):
    window.open_mesh("box.msh")
    _pick_face(window, 0)
    window.add_condition(FixedSupport("S", window.selection()))
    window.unit_combo.setCurrentText("m")
    assert len(window.setup.supports) == 1
    assert "glyphs-supports" in window.plotter.renderer.actors   # redrawn after reload
    window.open_mesh("other.msh")
    assert window.setup.supports == [] and window.support_list.count() == 0


# ----------------------------------------------------------------------------- run (S5)
import threading  # noqa: E402
import time  # noqa: E402

from fesolver.core.types import Results  # noqa: E402
from fesolver.gui.backend import RealBackend  # noqa: E402
from fesolver.testing import make_fake_results  # noqa: E402


def _wait_for_run(qapp, window, timeout=10.0):
    deadline = time.monotonic() + timeout
    while window.is_running():
        assert time.monotonic() < deadline, "run did not finish"
        qapp.processEvents()
        time.sleep(0.005)
    qapp.processEvents()


def _ready(window):
    """A mesh with a fixed face and a force: enough for a run."""
    window.open_mesh("box.msh")
    _pick_face(window, 0)
    window.add_condition(FixedSupport("S", window.selection()))
    _pick_face(window, 5)
    window.add_condition(ForceLoad("F", window.selection(), (0.0, 0.0, -1000.0)))


def _window_with(qapp, backend):
    from fesolver.gui.main_window import MainWindow

    w = MainWindow(backend=backend, off_screen=True)
    w.errors, w.error_details = [], []

    def report(message, details=""):
        w.errors.append(message)
        w.error_details.append(details)
    w.report_error = report
    return w


class _Blocking(MockBackend):
    """run_study waits until the test releases it, so the busy state can be inspected."""

    def __init__(self):
        self.release = threading.Event()
        self.thread_ids = []

    def run_study(self, study):
        self.thread_ids.append(threading.get_ident())
        assert self.release.wait(10)
        return make_fake_results(study.mesh)


def test_run_button_needs_a_mesh(window):
    assert not window.run_button.isEnabled()
    window.open_mesh("box.msh")
    assert window.run_button.isEnabled()


def test_run_without_supports_reports_and_does_not_start(window):
    window.open_mesh("box.msh")
    window.add_condition(GravityLoad())
    window.run_button.click()
    assert not window.is_running() and window.results is None
    assert window.errors and "support" in window.errors[0].lower()


def test_run_shows_results(qapp, window):
    _ready(window)
    window.run_button.click()
    _wait_for_run(qapp, window)
    assert window.errors == []
    assert isinstance(window.results, Results)
    assert window.showing_results
    assert len(window.plotter.scalar_bars) == 1
    assert "Solved" in window.run_status.text()
    assert window.run_button.isEnabled()


def test_run_is_off_the_gui_thread_and_busy_meanwhile(qapp):
    backend = _Blocking()
    w = _window_with(qapp, backend)
    _ready(w)
    w.run_button.click()
    assert w.is_running()
    assert not w.run_button.isEnabled()
    assert not w.supports_box.isEnabled() and not w.loads_box.isEnabled()
    assert not w.model_box.isEnabled() and not w.material_box.isEnabled()
    assert not w.run_progress.isHidden()
    w.run_button.click()                        # a second click while busy is ignored
    backend.release.set()
    _wait_for_run(qapp, w)
    assert len(backend.thread_ids) == 1
    assert backend.thread_ids[0] != threading.get_ident()
    assert w.run_button.isEnabled() and w.supports_box.isEnabled()
    assert w.run_progress.isHidden()
    w.close()


@pytest.mark.parametrize("exc", [np.linalg.LinAlgError("Singular matrix"),
                                 RuntimeError("stiffness matrix is singular")])
def test_singular_failure_shows_error_dialog(qapp, exc):
    class Singular(MockBackend):
        def run_study(self, study):
            raise exc

    w = _window_with(qapp, Singular())
    _ready(w)
    w.run_button.click()
    _wait_for_run(qapp, w)
    assert w.results is None and not w.showing_results
    assert len(w.errors) == 1 and "singular" in w.errors[0].lower()
    assert "Traceback" in w.error_details[0]
    assert w.run_button.isEnabled()
    assert "failed" in w.run_status.text().lower()
    w.close()


def test_nan_results_are_reported_as_singular(qapp):
    class NaNs(MockBackend):
        def run_study(self, study):
            res = make_fake_results(study.mesh)
            res.displacement[:] = np.nan
            return res

    w = _window_with(qapp, NaNs())
    _ready(w)
    w.run_button.click()
    _wait_for_run(qapp, w)
    assert w.results is None and "singular" in w.errors[0].lower()
    w.close()


def test_unfinished_pipeline_is_explained(qapp):
    class Unfinished(MockBackend):
        run_study = RealBackend.run_study       # real pipeline: modules may be stubs

    w = _window_with(qapp, Unfinished())
    _ready(w)
    w.run_button.click()
    _wait_for_run(qapp, w)
    # either the teammates' modules have landed (results) or the dialog says what is missing
    assert w.results is not None or (len(w.errors) == 1 and "not finished" in w.errors[0].lower())
    w.close()


def test_changing_setup_after_run_returns_to_model(qapp, window):
    _ready(window)
    window.run_button.click()
    _wait_for_run(qapp, window)
    assert "mesh" not in window.plotter.renderer.actors
    window.add_condition(GravityLoad())
    assert not window.showing_results and window.results is None
    assert "mesh" in window.plotter.renderer.actors
    assert "glyphs-supports" in window.plotter.renderer.actors


def test_show_model_button(qapp, window):
    _ready(window)
    assert not window.show_model_button.isEnabled()
    window.run_button.click()
    _wait_for_run(qapp, window)
    assert window.show_model_button.isEnabled()
    window.show_model_button.click()
    assert not window.showing_results
    assert window.results is not None              # results kept, only the view changed
    assert "mesh" in window.plotter.renderer.actors


def test_close_while_running_waits_for_worker(qapp):
    backend = _Blocking()
    w = _window_with(qapp, backend)
    _ready(w)
    w.run_button.click()
    threading.Timer(0.2, backend.release.set).start()
    w.close()                                   # must not crash or leave a running QThread
    assert not w.is_running()
    assert w.results is None                    # a result arriving after close is dropped
    for _ in range(20):
        qapp.processEvents()                    # late queued signals must not touch the plotter
        time.sleep(0.01)


# ----------------------------------------------------------------------------- results panel (S6)
from fesolver.viz import auto_deform_scale  # noqa: E402

VM = "Von Mises stress [Pa]"


def _solved(qapp, window):
    _ready(window)
    window.run_button.click()
    _wait_for_run(qapp, window)
    assert window.showing_results


def _results_grid(window):
    """The dataset the contour actor draws (its pipeline run, so never a stale copy)."""
    mapper = window.plotter.renderer.actors["results"].GetMapper()
    mapper.GetInputAlgorithm().Update()
    return pv.wrap(mapper.GetInput())


def test_results_panel_disabled_until_solved(qapp, window):
    assert not window.results_box.isEnabled()
    _solved(qapp, window)
    assert window.results_box.isEnabled()
    window.add_condition(GravityLoad())             # setup changed: results are stale
    assert not window.results_box.isEnabled()


def test_field_dropdown_lists_scalar_fields(qapp, window):
    _solved(qapp, window)
    items = [window.field_combo.itemText(i) for i in range(window.field_combo.count())]
    assert items == list(window.results.scalar_fields())
    assert window.field_combo.currentText() == VM


def test_choosing_field_redraws_contour(qapp, window):
    _solved(qapp, window)
    field = "Displacement Z [m]"
    window.field_combo.setCurrentText(field)
    np.testing.assert_allclose(_results_grid(window).point_data[field],
                               window.results.scalar_fields()[field])
    assert list(window.plotter.scalar_bars.keys()) == [field]
    assert "[m]" in window.legend_unit.text()


def test_deform_scale_defaults_to_auto_and_slider_changes_it(qapp, window):
    _solved(qapp, window)
    auto = auto_deform_scale(window.mesh, window.results)
    assert window.deform_spin.value() == pytest.approx(auto, rel=1e-3)
    np.testing.assert_allclose(_results_grid(window).points,
                               window.mesh.nodes + window.deform_scale * window.results.displacement,
                               atol=1e-12)
    window.deform_slider.setValue(0)                # slider at 0: the undeformed shape
    assert window.deform_scale == 0.0
    np.testing.assert_allclose(_results_grid(window).points, window.mesh.nodes, atol=1e-15)
    window.deform_slider.setValue(window.deform_slider.maximum())
    assert window.deform_scale == pytest.approx(2 * auto, rel=1e-3)


def test_deform_spin_sets_exact_scale(qapp, window):
    _solved(qapp, window)
    window.deform_spin.setValue(1.0)                # true scale
    assert window.deform_scale == 1.0
    np.testing.assert_allclose(_results_grid(window).points,
                               window.mesh.nodes + window.results.displacement, atol=1e-15)
    window.auto_scale_button.click()
    assert window.deform_scale == pytest.approx(auto_deform_scale(window.mesh, window.results),
                                                rel=1e-3)


def test_legend_auto_then_manual_range(qapp, window):
    _solved(qapp, window)
    vm = window.results.von_mises_nodal
    assert window.legend_auto.isChecked()
    assert not window.legend_min.isEnabled()
    assert float(window.legend_min.text()) == pytest.approx(vm.min(), rel=1e-3)
    assert float(window.legend_max.text()) == pytest.approx(vm.max(), rel=1e-3)
    window.legend_auto.setChecked(False)
    assert window.legend_min.isEnabled()
    window.set_legend_range("0", "100e6")
    rng = window.plotter.renderer.actors["results"].mapper.scalar_range
    assert rng == pytest.approx((0.0, 100e6))
    window.legend_auto.setChecked(True)            # back to the field's own range
    rng = window.plotter.renderer.actors["results"].mapper.scalar_range
    assert rng == pytest.approx((vm.min(), vm.max()))


@pytest.mark.parametrize("lo, hi", [("abc", "1"), ("5", "5"), ("10", "1")])
def test_bad_legend_range_reports_error(qapp, window, lo, hi):
    _solved(qapp, window)
    window.legend_auto.setChecked(False)
    before = window.plotter.renderer.actors["results"].mapper.scalar_range
    window.set_legend_range(lo, hi)
    assert window.errors
    assert window.plotter.renderer.actors["results"].mapper.scalar_range == pytest.approx(before)


def test_changing_field_resets_legend_to_auto(qapp, window):
    _solved(qapp, window)
    window.legend_auto.setChecked(False)
    window.set_legend_range("0", "1")
    window.field_combo.setCurrentText("Displacement magnitude [m]")
    assert window.legend_auto.isChecked()


def test_probe_node_shows_value_and_marker(qapp, window):
    _solved(qapp, window)
    node = int(np.argmax(window.results.von_mises_nodal))
    window.probe(node)
    value = window.results.von_mises_nodal[node]
    assert f"{value:.4g}" in window.probe_info.text() and "Pa" in window.probe_info.text()
    assert f"Node {node}" in window.probe_info.text()
    assert "probe-labels" in window.plotter.renderer.actors
    window.field_combo.setCurrentText("Displacement Z [m]")    # probe follows the new field
    uz = window.results.displacement[node, 2]
    assert f"{uz:.4g}" in window.probe_info.text() and "[m]" not in window.probe_info.text()
    assert "probe-labels" in window.plotter.renderer.actors


def test_click_on_results_probes_instead_of_picking(qapp, window):
    _solved(qapp, window)
    window.plotter.window_size = (400, 300)
    window.plotter.view_xy()
    window.plotter.render()
    w, h = window.plotter.window_size
    selected = window.selection().tri_ids.copy()
    window.click_at(w // 2, h // 2)
    assert window.probe_node_id is not None
    assert "Node" in window.probe_info.text()
    np.testing.assert_array_equal(window.selection().tri_ids, selected)   # no face picking
    window.click_at(1, 1)                           # background clears the probe
    assert window.probe_node_id is None
    np.testing.assert_array_equal(window.selection().tri_ids, selected)
    assert "probe-labels" not in window.plotter.renderer.actors


def test_show_results_button_returns_from_model_view(qapp, window):
    _solved(qapp, window)
    window.field_combo.setCurrentText("Displacement X [m]")
    window.show_model_button.click()
    assert not window.showing_results and window.show_results_button.isEnabled()
    window.show_results_button.click()
    assert window.showing_results
    assert list(window.plotter.scalar_bars.keys()) == ["Displacement X [m]"]
    assert not window.show_results_button.isEnabled()


def test_results_panel_locked_while_running(qapp):
    backend = _Blocking()
    w = _window_with(qapp, backend)
    _ready(w)
    backend.release.set()
    w.run_button.click()
    _wait_for_run(qapp, w)
    backend.release.clear()
    w.run_button.click()
    assert not w.results_box.isEnabled()
    backend.release.set()
    _wait_for_run(qapp, w)
    assert w.results_box.isEnabled()
    w.close()


def test_rerun_resets_legend_and_keeps_field(qapp, window):
    _solved(qapp, window)
    window.field_combo.setCurrentText("Displacement Y [m]")
    window.legend_auto.setChecked(False)
    window.set_legend_range("0", "1")
    window.run_button.click()
    _wait_for_run(qapp, window)
    assert window.field_combo.currentText() == "Displacement Y [m]"
    assert window.legend_auto.isChecked() and window.legend_range is None


def test_side_panel_scrolls_so_window_fits_a_laptop_screen(window):
    from PySide6.QtWidgets import QScrollArea

    assert isinstance(window.centralWidget().widget(0), QScrollArea)
    assert window.minimumSizeHint().height() < 700
