"""Qt main window. Owner: Shanko.  Spec: spec/SPEC-gui.md

Rule: the GUI never does numerics. It builds a `Study`, calls `fesolver.pipeline.run_study`
(in a worker thread), and hands the `Results` to `fesolver.viz.show_results`.

S2: the shell. Open a mesh with a unit dropdown, pick a material, see the mesh in a central
`QtInteractor`.
S3: click a face to select it (shift-click adds/removes, click empty space or Esc clears).
S4: Supports and Loads panels (add/edit/delete on the current selection) with glyphs in the view.
Run/Results panels are placeholders for S5-S6.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor

from fesolver.core.types import Material, Mesh, Selection, Study
from fesolver.gui.backend import UNIT_SCALES, Backend, MockBackend, RealBackend
from fesolver.gui.conditions import Condition, Kind, StudySetup, describe, kind_of
from fesolver.gui.dialogs import LoadDialog, SupportDialog
from fesolver.gui.picking import FaceSelection
from fesolver.viz import add_force_arrows, add_support_glyphs, highlight_tris, pick_tri, show_mesh

MESH_FILTER = "Volume meshes (*.msh *.vtk *.vtu *.inp *.med *.xdmf);;All files (*)"
CLICK_TOLERANCE_PX = 4      # a press/release closer than this is a click, farther is a rotate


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

        self.setWindowTitle("fesolver - linear static FEA")
        self.resize(1280, 800)

        self.plotter = QtInteractor(self, off_screen=off_screen)
        self.plotter.set_background("white")
        self.plotter.add_axes()
        if self.plotter.iren is not None:       # None when off_screen (tests): no mouse there
            self.plotter.iren.add_observer("LeftButtonPressEvent", self._on_left_press)
            self.plotter.iren.add_observer("LeftButtonReleaseEvent", self._on_left_release)

        splitter = QSplitter(self)
        splitter.addWidget(self._build_side_panel())
        splitter.addWidget(self.plotter.interactor)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([300, 980])
        self.setCentralWidget(splitter)
        self._build_menu()
        self.statusBar().showMessage("Open a volume mesh to start (File > Open mesh)")

        self._fill_materials()

    # ------------------------------------------------------------------------- layout
    def _build_side_panel(self) -> QWidget:
        panel = QWidget(self)
        lay = QVBoxLayout(panel)

        model = QGroupBox("Model", panel)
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

        mat = QGroupBox("Material", panel)
        form = QFormLayout(mat)
        self.material_combo = QComboBox(mat)
        self.material_combo.currentTextChanged.connect(self._on_material_changed)
        self.material_info = QLabel("", mat)
        self.material_info.setWordWrap(True)
        form.addRow(self.material_combo)
        form.addRow(self.material_info)
        lay.addWidget(mat)

        sel = QGroupBox("Selection", panel)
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

        # placeholders so the workflow order is visible; filled in by S5-S6
        for title in ("Run", "Results"):
            box = QGroupBox(title, panel)
            QVBoxLayout(box).addWidget(QLabel("Coming soon", box))
            box.setEnabled(False)
            lay.addWidget(box)
        lay.addStretch(1)
        return panel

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

    def report_error(self, message: str) -> None:
        """Show an error to the user (tests replace this to avoid modal dialogs)."""
        QMessageBox.critical(self, "fesolver", message)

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
        self.plotter.clear()
        self.plotter.add_axes()
        show_mesh(self.plotter, mesh)
        self.faces = FaceSelection(mesh)
        self._update_selection_view()
        self.supports_box.setEnabled(True)
        self.loads_box.setEnabled(True)
        self._refresh_conditions()
        self.plotter.reset_camera()
        self.statusBar().showMessage(f"Loaded {path} ({self.unit_combo.currentText()})")

    # ------------------------------------------------------------------------- picking
    def selection(self) -> Selection:
        """The faces picked so far, as `Selection.tri_ids` (empty before a mesh is loaded)."""
        return Selection() if self.faces is None else self.faces.to_selection()

    def pick_tri(self, tri_id: int | None, additive: bool = False) -> None:
        """Apply one click on surface triangle `tri_id` (None = empty space)."""
        if self.faces is None:
            return
        self.faces.pick(tri_id, additive)
        self._update_selection_view()

    def click_at(self, x: int, y: int, additive: bool = False) -> None:
        """A click at VTK display pixel (x, y), measured from the bottom-left."""
        if self.mesh is None:
            return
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
        if self.mesh is not None:
            add_support_glyphs(self.plotter, self.mesh, self.setup.supports)
            add_force_arrows(self.plotter, self.mesh, self.setup.loads)
            self.plotter.render()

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

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt override)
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
