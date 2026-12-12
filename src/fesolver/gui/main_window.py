"""Qt main window. Owner: Shanko.  Spec: spec/SPEC-gui.md

Rule: the GUI never does numerics. It builds a `Study`, calls `fesolver.pipeline.run_study`
(in a worker thread), and hands the `Results` to `fesolver.viz.show_results`.

S2 (this file): the shell. Open a mesh with a unit dropdown, pick a material, see the mesh in
a central `QtInteractor`. Supports/Loads/Run/Results panels are placeholders for S3-S6.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor

from fesolver.core.types import Material, Mesh, Study
from fesolver.gui.backend import UNIT_SCALES, Backend, MockBackend, RealBackend
from fesolver.viz import show_mesh

MESH_FILTER = "Volume meshes (*.msh *.vtk *.vtu *.inp *.med *.xdmf);;All files (*)"


class MainWindow(QMainWindow):
    def __init__(self, backend: Backend | None = None, off_screen: bool = False) -> None:
        super().__init__()
        self.backend: Backend = backend or RealBackend()
        self.mesh: Mesh | None = None
        self.mesh_path: Path | None = None
        self.material: Material | None = None

        self.setWindowTitle("fesolver - linear static FEA")
        self.resize(1280, 800)

        self.plotter = QtInteractor(self, off_screen=off_screen)
        self.plotter.set_background("white")
        self.plotter.add_axes()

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

        # placeholders so the workflow order is visible; filled in by S3-S6
        for title in ("Supports", "Loads", "Run", "Results"):
            box = QGroupBox(title, panel)
            QVBoxLayout(box).addWidget(QLabel("Coming soon", box))
            box.setEnabled(False)
            lay.addWidget(box)
        lay.addStretch(1)
        return panel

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
        self.mesh, self.mesh_path = mesh, path
        n_faces = 0 if mesh.surface_groups is None else len(set(mesh.surface_groups.tolist()))
        self.mesh_info.setText(
            f"{path.name}\n{mesh.n_nodes} nodes, {mesh.n_elements} tets, {n_faces} faces")
        self.plotter.clear()
        self.plotter.add_axes()
        show_mesh(self.plotter, mesh)
        self.plotter.reset_camera()
        self.statusBar().showMessage(f"Loaded {path} ({self.unit_combo.currentText()})")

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
        """The GUI's output: a `Study` (supports/loads arrive in S4). None if incomplete."""
        if self.mesh is None or self.material is None:
            self.report_error("Load a mesh and choose a material first.")
            return None
        return Study(self.mesh, self.material)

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
