"""Qt main window. Owner: Shanko.  Spec: spec/SPEC-gui.md

Rule: the GUI never does numerics. It builds a `Study`, calls `fesolver.pipeline.run_study`
(in a worker thread), and hands the `Results` to `fesolver.viz.show_results`.

S2: the shell. Open a mesh with a unit dropdown, pick a material, see the mesh in a central
`QtInteractor`.
S3: click a face to select it (shift-click adds/removes, click empty space or Esc clears).
S4: Supports and Loads panels (add/edit/delete on the current selection) with glyphs in the view.
S5: Run solves in a `QThread` (`gui/worker.py`) with the setup panels locked meanwhile, then
shows the von Mises contour; failures (singular matrix, unfinished module, ...) open an error
dialog with the traceback under "Show Details". Any setup change returns to the model view.
S6: Results panel. Field dropdown (`Results.scalar_fields()`), deformation scale (slider from 0
to 2x the automatic scale, or an exact value), legend range (auto or min/max), and a probe:
clicking the contour shows the value at the nearest node.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt, QThread
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor

from fesolver.core.types import Material, Mesh, Results, Selection, Study
from fesolver.gui.backend import UNIT_SCALES, Backend, MockBackend, RealBackend
from fesolver.gui.conditions import Condition, Kind, StudySetup, describe, kind_of
from fesolver.gui.dialogs import LoadDialog, SupportDialog
from fesolver.gui.picking import FaceSelection
from fesolver.gui.runner import preflight
from fesolver.gui.worker import SolveWorker
from fesolver.viz import (
    add_force_arrows,
    add_support_glyphs,
    auto_deform_scale,
    highlight_tris,
    mark_probe,
    pick_tri,
    probe_node,
    show_mesh,
    show_results,
)

MESH_FILTER = "Volume meshes (*.msh *.vtk *.vtu *.inp *.med *.xdmf);;All files (*)"
CLICK_TOLERANCE_PX = 4      # a press/release closer than this is a click, farther is a rotate
SLIDER_STEPS = 100          # deformation slider: 0 .. SLIDER_STEPS maps to 0 .. 2x automatic


def field_unit(label: str) -> str:
    """"Von Mises stress [Pa]" -> "Pa"; "" when the label has no [unit]."""
    head, sep, tail = label.rpartition("[")
    return tail.rstrip("]").strip() if sep and tail.endswith("]") else ""


class MainWindow(QMainWindow):
    def __init__(self, backend: Backend | None = None, off_screen: bool = False) -> None:
        super().__init__()
        self.backend: Backend = backend or RealBackend()
        self.mesh: Mesh | None = None
        self.mesh_path: Path | None = None
        self.material: Material | None = None
        self.faces: FaceSelection | None = None
        self.setup = StudySetup()
        self._press_pos: tuple[int, int] | None = None
        self.results: Results | None = None     # last successful run for the current setup
        self.showing_results = False            # the view shows a contour, not the model
        self._thread: QThread | None = None
        self._worker: SolveWorker | None = None
        self._running = False
        self._closed = False                    # results arriving after close are dropped
        self.deform_scale = 1.0                 # results view: displacement magnification
        self.auto_scale = 1.0                   # `auto_deform_scale` of the current results
        self.legend_range: tuple[float, float] | None = None    # None = the field's own range
        self.probe_node_id: int | None = None   # node the probe marks, kept across redraws

        self.setWindowTitle("fesolver - linear static FEA")
        self.resize(1280, 800)

        self.plotter = QtInteractor(self, off_screen=off_screen)
        self.plotter.set_background("white")
        self.plotter.add_axes()
        if self.plotter.iren is not None:       # None when off_screen (tests): no mouse there
            self.plotter.iren.add_observer("LeftButtonPressEvent", self._on_left_press)
            self.plotter.iren.add_observer("LeftButtonReleaseEvent", self._on_left_release)

        splitter = QSplitter(self)
        side = QScrollArea(self)                # the panels are taller than a laptop screen
        side.setWidget(self._build_side_panel())
        side.setWidgetResizable(True)
        side.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side.setMinimumWidth(side.widget().sizeHint().width() + 20)   # room for the v-scrollbar
        splitter.addWidget(side)
        splitter.addWidget(self.plotter.interactor)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([340, 940])
        self.setCentralWidget(splitter)
        self._build_menu()
        self.statusBar().showMessage("Open a volume mesh to start (File > Open mesh)")

        self._fill_materials()

    # ------------------------------------------------------------------------- layout
    def _build_side_panel(self) -> QWidget:
        panel = QWidget(self)
        lay = QVBoxLayout(panel)

        model = self.model_box = QGroupBox("Model", panel)
        form = QFormLayout(model)
        self.open_button = QPushButton("Open mesh...", model)
        self.open_button.clicked.connect(lambda: self.open_mesh())
        self.unit_combo = QComboBox(model)
        self.unit_combo.addItems(list(UNIT_SCALES))
        self.unit_combo.setToolTip("Length unit of the mesh file (converted to metres)")
        self.unit_combo.currentTextChanged.connect(self._on_unit_changed)
        self.mesh_info = QLabel("No mesh loaded", model)
        self.mesh_info.setWordWrap(True)
        form.addRow(self.open_button)
        form.addRow("File units:", self.unit_combo)
        form.addRow(self.mesh_info)
        lay.addWidget(model)

        mat = self.material_box = QGroupBox("Material", panel)
        form = QFormLayout(mat)
        self.material_combo = QComboBox(mat)
        self.material_combo.currentTextChanged.connect(self._on_material_changed)
        self.material_info = QLabel("", mat)
        self.material_info.setWordWrap(True)
        form.addRow(self.material_combo)
        form.addRow(self.material_info)
        lay.addWidget(mat)

        sel = self.selection_box = QGroupBox("Selection", panel)
        form = QFormLayout(sel)
        self.selection_info = QLabel("Nothing selected", sel)
        self.selection_info.setWordWrap(True)
        self.selection_info.setToolTip("Click a face to select it. Shift-click adds or removes "
                                       "a face. Click empty space or press Esc to clear.")
        self.clear_button = QPushButton("Clear selection", sel)
        self.clear_button.clicked.connect(self.clear_selection)
        form.addRow(self.selection_info)
        form.addRow(self.clear_button)
        lay.addWidget(sel)

        self.supports_box, self.support_list, sb = self._condition_panel(panel, "Supports",
                                                                         "support")
        (self.add_support_button, self.edit_support_button, self.delete_support_button) = sb
        self.loads_box, self.load_list, lb = self._condition_panel(panel, "Loads", "load")
        (self.add_load_button, self.edit_load_button, self.delete_load_button) = lb
        lay.addWidget(self.supports_box)
        lay.addWidget(self.loads_box)

        lay.addWidget(self._build_run_panel(panel))

        lay.addWidget(self._build_results_panel(panel))
        lay.addStretch(1)
        return panel

    def _build_results_panel(self, parent: QWidget) -> QGroupBox:
        box = self.results_box = QGroupBox("Results", parent)
        form = QFormLayout(box)
        self.field_combo = QComboBox(box)
        self.field_combo.setToolTip("Result quantity to contour")
        self.field_combo.currentTextChanged.connect(self._on_field_changed)
        form.addRow("Field:", self.field_combo)

        self.deform_slider = QSlider(Qt.Orientation.Horizontal, box)
        self.deform_slider.setRange(0, SLIDER_STEPS)
        self.deform_slider.setValue(SLIDER_STEPS // 2)
        self.deform_slider.setToolTip("Deformation scale: 0 (undeformed) to twice the automatic "
                                      "scale (middle)")
        self.deform_slider.valueChanged.connect(self._on_slider_moved)
        self.deform_spin = QDoubleSpinBox(box)
        self.deform_spin.setRange(0.0, 1e12)
        self.deform_spin.setDecimals(3)
        self.deform_spin.setKeyboardTracking(False)     # apply on Enter / focus out, not per key
        self.deform_spin.setToolTip("Exact deformation scale (1 = true scale)")
        self.deform_spin.valueChanged.connect(self._on_deform_spin)
        self.auto_scale_button = QPushButton("Auto", box)
        self.auto_scale_button.setToolTip("Largest displacement drawn at 10 % of the model size")
        self.auto_scale_button.clicked.connect(lambda: self.set_deform_scale(self.auto_scale))
        row = QHBoxLayout()
        row.addWidget(self.deform_spin, 1)
        row.addWidget(self.auto_scale_button)
        form.addRow("Deformation:", self.deform_slider)
        form.addRow("Scale:", row)

        self.legend_auto = QCheckBox("Auto range", box)
        self.legend_auto.setChecked(True)
        self.legend_auto.toggled.connect(self._on_legend_auto)
        self.legend_unit = QLabel("", box)
        self.legend_min, self.legend_max = QLineEdit(box), QLineEdit(box)
        for edit in (self.legend_min, self.legend_max):
            edit.setEnabled(False)
            edit.editingFinished.connect(
                lambda: self.set_legend_range(self.legend_min.text(), self.legend_max.text()))
        row = QHBoxLayout()
        row.addWidget(self.legend_auto)
        row.addWidget(self.legend_unit, 1)
        form.addRow("Legend:", row)
        form.addRow("Min:", self.legend_min)
        form.addRow("Max:", self.legend_max)

        self.probe_info = QLabel("Click the contour to probe a value.", box)
        self.probe_info.setWordWrap(True)
        form.addRow(self.probe_info)
        self.show_results_button = QPushButton("Show results", box)
        self.show_results_button.setToolTip("Back to the contour plot")
        self.show_results_button.clicked.connect(self.show_results_view)
        self.show_results_button.setEnabled(False)
        form.addRow(self.show_results_button)
        box.setEnabled(False)                   # until a run succeeds
        return box

    def _build_run_panel(self, parent: QWidget) -> QGroupBox:
        box = QGroupBox("Run", parent)
        lay = QVBoxLayout(box)
        self.run_button = QPushButton("Run", box)
        self.run_button.setToolTip("Solve the linear static study (runs in the background)")
        self.run_button.clicked.connect(self.run_analysis)
        self.run_button.setEnabled(False)       # until a mesh is loaded
        self.run_progress = QProgressBar(box)
        self.run_progress.setRange(0, 0)        # indeterminate: the solver reports no progress
        self.run_progress.setTextVisible(False)
        self.run_progress.hide()
        self.run_status = QLabel("", box)
        self.run_status.setWordWrap(True)
        self.show_model_button = QPushButton("Show model", box)
        self.show_model_button.setToolTip("Back to the mesh with supports and loads "
                                          "(the results are kept)")
        self.show_model_button.clicked.connect(self.show_model)
        self.show_model_button.setEnabled(False)
        for w in (self.run_button, self.run_progress, self.run_status, self.show_model_button):
            lay.addWidget(w)
        return box

    def _condition_panel(self, parent: QWidget, title: str, kind: Kind):
        box = QGroupBox(title, parent)
        lay = QVBoxLayout(box)
        lst = QListWidget(box)
        lst.setMaximumHeight(110)
        lst.itemDoubleClicked.connect(lambda _item: self.open_condition_dialog(kind, edit=True))
        lay.addWidget(lst)
        row = QHBoxLayout()
        add, edit, delete = (QPushButton(t, box) for t in ("Add...", "Edit...", "Delete"))
        add.setToolTip(f"Add a {kind} on the selected faces")
        add.clicked.connect(lambda: self.open_condition_dialog(kind))
        edit.clicked.connect(lambda: self.open_condition_dialog(kind, edit=True))
        delete.clicked.connect(lambda: self.delete_condition(kind, lst.currentRow()))
        for b in (add, edit, delete):
            row.addWidget(b)
        lay.addLayout(row)
        lst.currentRowChanged.connect(lambda r: (edit.setEnabled(r >= 0), delete.setEnabled(r >= 0)))
        edit.setEnabled(False)
        delete.setEnabled(False)
        box.setEnabled(False)               # until a mesh is loaded
        return box, lst, (add, edit, delete)

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        open_act = QAction("&Open mesh...", self)
        open_act.setShortcut(QKeySequence.StandardKey.Open)
        open_act.triggered.connect(lambda: self.open_mesh())
        file_menu.addAction(open_act)
        file_menu.addSeparator()
        quit_act = QAction("&Quit", self)
        quit_act.setShortcut(QKeySequence.StandardKey.Quit)
        quit_act.triggered.connect(self.close)
        file_menu.addAction(quit_act)

        edit_menu = self.menuBar().addMenu("&Edit")
        clear_act = QAction("&Clear selection", self)
        clear_act.setShortcut(QKeySequence(Qt.Key.Key_Escape))
        clear_act.triggered.connect(self.clear_selection)
        edit_menu.addAction(clear_act)

    # ------------------------------------------------------------------------- state
    @property
    def unit_scale(self) -> float:
        return UNIT_SCALES[self.unit_combo.currentText()]

    def report_error(self, message: str, details: str = "") -> None:
        """Show an error to the user; `details` (e.g. a traceback) goes under "Show Details".

        Tests replace this to avoid modal dialogs.
        """
        box = QMessageBox(QMessageBox.Icon.Critical, "fesolver", message,
                          QMessageBox.StandardButton.Ok, self)
        if details:
            box.setDetailedText(details)
        box.exec()

    def open_mesh(self, path: str | Path | None = None) -> None:
        """Load a mesh (asks with a file dialog when `path` is None) and draw it."""
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Open volume mesh", "", MESH_FILTER)
            if not path:
                return
        self._load(Path(path))

    def _load(self, path: Path) -> None:
        try:
            mesh = self.backend.load_mesh(path, self.unit_scale)
        except Exception as exc:  # loader errors are user-facing messages
            self.report_error(f"Could not load {path.name}:\n{exc}")
            return
        same_model = (path == self.mesh_path and self.mesh is not None
                      and len(mesh.surface_tris) == len(self.mesh.surface_tris))
        if not same_model:                  # tri ids of the old model mean nothing here
            self.setup.clear()
        self.mesh, self.mesh_path = mesh, path
        n_faces = 0 if mesh.surface_groups is None else len(set(mesh.surface_groups.tolist()))
        self.mesh_info.setText(
            f"{path.name}\n{mesh.n_nodes} nodes, {mesh.n_elements} tets, {n_faces} faces")
        self.faces = FaceSelection(mesh)
        self.results = None
        self._update_results_panel()
        self._draw_model()
        self.supports_box.setEnabled(True)
        self.loads_box.setEnabled(True)
        self.run_button.setEnabled(True)
        self._refresh_conditions()
        self.plotter.reset_camera()
        self.statusBar().showMessage(f"Loaded {path} ({self.unit_combo.currentText()})")

    # ------------------------------------------------------------------------- picking
    def selection(self) -> Selection:
        """The faces picked so far, as `Selection.tri_ids` (empty before a mesh is loaded)."""
        return Selection() if self.faces is None else self.faces.to_selection()

    def pick_tri(self, tri_id: int | None, additive: bool = False) -> None:
        """Apply one click on surface triangle `tri_id` (None = empty space)."""
        if self.faces is None or self.showing_results:  # results view: nothing to pick
            return
        self.faces.pick(tri_id, additive)
        self._update_selection_view()

    def click_at(self, x: int, y: int, additive: bool = False) -> None:
        """A click at VTK display pixel (x, y), measured from the bottom-left.

        Model view: picks a face. Results view: probes the value at the nearest node.
        """
        if self.mesh is None or self._running:
            return
        if self.showing_results:
            self.probe(probe_node(self.plotter, x, y))
        else:
            self.pick_tri(pick_tri(self.plotter, x, y), additive)

    def clear_selection(self) -> None:
        if self.faces is not None:
            self.faces.clear()
            self._update_selection_view()

    def _update_selection_view(self) -> None:
        assert self.faces is not None and self.mesh is not None
        highlight_tris(self.plotter, self.mesh, self.faces.tri_ids)
        self.selection_info.setText(self.faces.summary())
        self.plotter.render()

    # pyvista hangs mouse-button observers on the interactor STYLE, so the first callback
    # argument is the style; event position and modifiers come from the vtk interactor itself.
    def _on_left_press(self, _style, _event) -> None:
        self._press_pos = self.plotter.iren.interactor.GetEventPosition()

    def _on_left_release(self, _style, _event) -> None:
        start, self._press_pos = self._press_pos, None
        if start is None:
            return
        iren = self.plotter.iren.interactor
        x, y = iren.GetEventPosition()
        if abs(x - start[0]) + abs(y - start[1]) > CLICK_TOLERANCE_PX:
            return                              # it was a drag (camera rotate/pan), not a click
        self.click_at(x, y, additive=bool(iren.GetShiftKey()))

    # ------------------------------------------------------------------------- supports/loads
    def _exec_dialog(self, dialog: QDialog) -> bool:
        """Run a dialog modally; True if accepted (tests replace this to fill it in)."""
        return dialog.exec() == QDialog.DialogCode.Accepted

    def _list_widget(self, kind: Kind) -> QListWidget:
        return self.support_list if kind == "support" else self.load_list

    def _items(self, kind: Kind) -> list:
        return self.setup.supports if kind == "support" else self.setup.loads

    def open_condition_dialog(self, kind: Kind, edit: bool = False) -> None:
        """Add a support/load on the current selection, or edit the highlighted row."""
        if self.mesh is None:
            return
        row = self._list_widget(kind).currentRow() if edit else -1
        if edit and row < 0:
            return
        old = self._items(kind)[row] if edit else None
        if kind == "support":
            dialog = SupportDialog(self, self.setup.next_name("Fixed"), old)
        else:
            dialog = LoadDialog(self, self.setup.next_name, old)
        if not self._exec_dialog(dialog):
            return
        keep_old = old is not None and not dialog.reselect_check.isChecked()
        selection = old.selection if keep_old and hasattr(old, "selection") else self.selection()
        try:
            cond = dialog.condition(selection)
        except ValueError as exc:
            self.report_error(str(exc))
            return
        if old is None:
            self.add_condition(cond)
        else:
            self.replace_condition(kind, row, cond)

    def add_condition(self, cond: Condition) -> bool:
        try:
            self.setup.add(cond)
        except ValueError as exc:
            self.report_error(str(exc))
            return False
        self._refresh_conditions(kind_of(cond), len(self._items(kind_of(cond))) - 1)
        return True

    def replace_condition(self, kind: Kind, row: int, cond: Condition) -> bool:
        try:
            self.setup.replace(kind, row, cond)
        except ValueError as exc:
            self.report_error(str(exc))
            return False
        self._refresh_conditions(kind, row)
        return True

    def delete_condition(self, kind: Kind, row: int) -> None:
        if 0 <= row < len(self._items(kind)):
            self.setup.remove(kind, row)
            self._refresh_conditions(kind, min(row, len(self._items(kind)) - 1))

    def _refresh_conditions(self, kind: Kind | None = None, row: int = -1) -> None:
        """Rebuild both lists from `self.setup` and redraw the glyphs."""
        for k in ("support", "load"):
            lst = self._list_widget(k)
            lst.clear()
            lst.addItems([describe(c) for c in self._items(k)])
            lst.setCurrentRow(row if k == kind else -1)
        self._setup_changed()

    def _setup_changed(self) -> None:
        """The study changed: old results no longer apply; show the model with its glyphs."""
        self.results = None
        self.run_status.setText("")
        self._update_results_panel()
        if self.mesh is not None:
            self._draw_model()

    def _draw_model(self) -> None:
        """The model view: mesh, selection highlight, support/load glyphs."""
        assert self.mesh is not None
        if self.showing_results or "mesh" not in self.plotter.renderer.actors:
            self.plotter.clear()
            self.plotter.add_axes()
            show_mesh(self.plotter, self.mesh)
        self.showing_results = False
        self.show_model_button.setEnabled(False)
        self._update_results_panel()
        add_support_glyphs(self.plotter, self.mesh, self.setup.supports)
        add_force_arrows(self.plotter, self.mesh, self.setup.loads)
        self._update_selection_view()           # highlight + label + render

    def _on_unit_changed(self, _unit: str) -> None:
        if self.mesh_path is not None:          # re-read so the geometry is in the new unit
            self._load(self.mesh_path)

    def _fill_materials(self) -> None:
        try:
            names = self.backend.list_materials()
        except Exception as exc:
            self.report_error(f"Could not load the material library:\n{exc}")
            return
        self.material_combo.addItems(names)

    def _on_material_changed(self, name: str) -> None:
        if not name:
            return
        m = self.backend.get_material(name)
        self.material = m
        if self.results is not None or self.showing_results:
            self._setup_changed()
        lines = [f"E = {m.youngs_modulus / 1e9:g} GPa", f"nu = {m.poissons_ratio:g}",
                 f"rho = {m.density:g} kg/m^3"]
        if m.yield_strength is not None:
            lines.append(f"Yield = {m.yield_strength / 1e6:g} MPa")
        self.material_info.setText("\n".join(lines))

    def build_study(self) -> Study | None:
        """The GUI's output: a `Study` with the panels' supports and loads. None if incomplete."""
        if self.mesh is None or self.material is None:
            self.report_error("Load a mesh and choose a material first.")
            return None
        return Study(self.mesh, self.material, self.setup.supports, self.setup.loads)

    # ------------------------------------------------------------------------- run
    def is_running(self) -> bool:
        return self._running

    def run_analysis(self) -> None:
        """Check the setup, then solve it in a worker thread (returns immediately)."""
        if self._running:
            return
        study = self.build_study()
        if study is None:
            return
        problems = preflight(study)
        if problems:
            self.report_error("Cannot run yet:\n\n" + "\n\n".join(problems))
            return
        self._set_busy(True)
        self.run_status.setText(f"Solving {study.mesh.n_nodes * 3} DOFs...")
        self.statusBar().showMessage("Solving...")
        thread, worker = QThread(), SolveWorker(self.backend, study)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.succeeded.connect(self._on_run_succeeded)
        worker.failed.connect(self._on_run_failed)
        worker.succeeded.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(self._on_thread_finished)
        self._thread, self._worker = thread, worker     # keep both alive while running
        thread.start()

    def _set_busy(self, busy: bool) -> None:
        if busy != self._running:               # push/pop the cursor exactly once each
            if busy:
                QApplication.setOverrideCursor(Qt.CursorShape.BusyCursor)
            else:
                QApplication.restoreOverrideCursor()
        self._running = busy
        for w in (self.model_box, self.material_box, self.selection_box, self.supports_box,
                  self.loads_box, self.run_button):
            w.setEnabled(not busy)
        self.show_model_button.setEnabled(not busy and self.showing_results)
        self._update_results_panel()
        self.run_progress.setVisible(busy)
        self.menuBar().setEnabled(not busy)

    def _on_run_succeeded(self, results: Results, seconds: float) -> None:
        if self._closed:
            return
        self.results = results
        self.auto_scale = auto_deform_scale(self.mesh, results)
        self.probe_node_id = None
        self._reset_legend()
        old = self.field_combo.currentText()
        self.field_combo.blockSignals(True)     # one draw below, not one per item
        self.field_combo.clear()
        self.field_combo.addItems(list(results.scalar_fields()))
        if old and self.field_combo.findText(old) >= 0:
            self.field_combo.setCurrentText(old)    # re-run: keep the field being looked at
        self.field_combo.blockSignals(False)
        self._set_scale_widgets(self.auto_scale)
        self.showing_results = True
        self._draw_results(reset_camera=True)
        self.run_status.setText(f"Solved in {seconds:.2f} s.")
        self.statusBar().showMessage(f"Solved in {seconds:.2f} s")

    def _on_run_failed(self, message: str, details: str) -> None:
        if self._closed:
            return
        self.results = None
        self.run_status.setText("Run failed (see the error message).")
        self.statusBar().showMessage("Run failed")
        self.report_error(message, details)

    def _on_thread_finished(self) -> None:
        if self._closed:
            return
        if self._thread is not None:
            self._thread.wait()                 # finished is emitted just before it stops
        self._set_busy(False)

    def show_model(self) -> None:
        """Back from the results contour to the mesh with supports and loads."""
        if self.mesh is not None and not self._running:
            self._draw_model()
            self.show_model_button.setEnabled(False)

    # ------------------------------------------------------------------------- results (S6)
    def show_results_view(self) -> None:
        """Back from the model view to the contour of the kept results."""
        if self.results is not None and not self._running:
            self.showing_results = True
            self._draw_results()

    def _update_results_panel(self) -> None:
        has = self.results is not None and not self._running
        self.results_box.setEnabled(has)
        self.show_results_button.setEnabled(has and not self.showing_results)
        if self.results is None:
            self.probe_node_id = None
            self.probe_info.setText("Click the contour to probe a value.")

    def _draw_results(self, reset_camera: bool = False) -> None:
        """The results view, drawn from the panel's current field, scale and legend range."""
        assert self.mesh is not None and self.results is not None
        field = self.field_combo.currentText()
        if "results" not in self.plotter.renderer.actors:   # coming from the model view
            self.plotter.clear()
            self.plotter.add_axes()
        show_results(self.plotter, self.mesh, self.results, field,
                     deform_scale=self.deform_scale, clim=self.legend_range)
        self.legend_unit.setText(f"[{field_unit(field)}]" if field_unit(field) else "")
        if self.legend_range is None:           # show the range in use
            lo, hi = self.plotter.renderer.actors["results"].GetMapper().GetScalarRange()
            self.legend_min.setText(f"{lo:.6g}")
            self.legend_max.setText(f"{hi:.6g}")
        self._show_probe()
        self.show_model_button.setEnabled(not self._running)
        self._update_results_panel()
        if reset_camera:
            self.plotter.reset_camera()
        self.plotter.render()

    def _on_field_changed(self, field: str) -> None:
        if not field or self.results is None:
            return
        self._reset_legend()                    # units differ between fields: back to auto
        self.showing_results = True
        self._draw_results()

    # deformation scale: the slider is coarse (0..2x auto), the spin box exact; both feed this
    def set_deform_scale(self, scale: float) -> None:
        self._set_scale_widgets(scale)
        if self.showing_results and self.results is not None:
            self._draw_results()

    def _set_scale_widgets(self, scale: float) -> None:
        self.deform_scale = max(0.0, float(scale))
        pos = round(SLIDER_STEPS / 2 * self.deform_scale / self.auto_scale) if self.auto_scale else 0
        for w, v in ((self.deform_slider, min(max(pos, 0), SLIDER_STEPS)),
                     (self.deform_spin, self.deform_scale)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)

    def _on_slider_moved(self, pos: int) -> None:
        self.set_deform_scale(self.auto_scale * pos / (SLIDER_STEPS / 2))

    def _on_deform_spin(self, value: float) -> None:
        self.set_deform_scale(value)

    # legend range
    def _reset_legend(self) -> None:
        self.legend_range = None
        self.legend_auto.blockSignals(True)
        self.legend_auto.setChecked(True)
        self.legend_auto.blockSignals(False)
        self._legend_edits_enabled(False)

    def _legend_edits_enabled(self, enabled: bool) -> None:
        self.legend_min.setEnabled(enabled)
        self.legend_max.setEnabled(enabled)

    def _on_legend_auto(self, auto: bool) -> None:
        self._legend_edits_enabled(not auto)
        if auto:
            self.legend_range = None
            if self.showing_results and self.results is not None:
                self._draw_results()

    def set_legend_range(self, lo: str, hi: str) -> None:
        """Fix the colour range to [lo, hi] (text, in the field's units). Ignored on Auto."""
        if self.legend_auto.isChecked() or self.results is None:
            return
        try:
            lo_v, hi_v = float(lo), float(hi)
        except ValueError:
            self.report_error(f"Legend range must be two numbers, got {lo!r} and {hi!r}.")
            return
        if not lo_v < hi_v:
            self.report_error(f"Legend minimum ({lo_v:g}) must be below the maximum ({hi_v:g}).")
            return
        if self.legend_range == (lo_v, hi_v):
            return                              # editingFinished fires for both edits
        self.legend_range = (lo_v, hi_v)
        if self.showing_results:
            self._draw_results()

    # probe
    def probe(self, node: int | None) -> None:
        """Mark mesh node `node` and show the current field's value there (None clears)."""
        self.probe_node_id = node
        self._show_probe()
        self.plotter.render()

    def _show_probe(self) -> None:
        node, results = self.probe_node_id, self.results
        if node is None or results is None or not self.showing_results:
            mark_probe(self.plotter, None)
            self.probe_info.setText("Click the contour to probe a value.")
            return
        field = self.field_combo.currentText()
        value = float(results.scalar_fields()[field][node])
        unit = field_unit(field)
        name = field.rpartition("[")[0].strip() if unit else field
        text = f"{value:.4g} {unit}".strip()
        mark_probe(self.plotter, node, text)
        x, y, z = self.mesh.nodes[node]
        self.probe_info.setText(f"Node {node} at ({x:.4g}, {y:.4g}, {z:.4g}) m\n{name}: {text}")

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        self._closed = True
        if self._thread is not None and self._thread.isRunning():
            # A solve cannot be interrupted: ask the thread to stop once `run` returns and wait.
            # (quit() here, not via the queued signal, which this blocked thread can't receive.)
            self._thread.quit()
            self._thread.wait()
        if self._running:
            self._set_busy(False)
        self.plotter.close()
        super().closeEvent(event)


def main(argv: list[str] | None = None) -> None:
    """Start the GUI. `--mock` uses the fixture box mesh and fake results."""
    argv = sys.argv if argv is None else argv
    app = QApplication.instance() or QApplication(argv)
    backend = MockBackend() if "--mock" in argv else RealBackend()
    window = MainWindow(backend=backend)
    window.show()
    app.exec()


if __name__ == "__main__":
    main()
