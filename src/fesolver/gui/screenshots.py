"""Offscreen demo run of the GUI and the README screenshots. Owner: Shanko.  Spec: spec/SPEC-gui.md (S7)

Drives `MainWindow` the way a user would (open a mesh, pick a material, click a face -> Fixed,
click the opposite face -> Force, Run) without showing anything on screen, and saves pictures
of the whole window. Used by the smoke test and to refresh the screenshots in the README:

    python -m fesolver.gui.screenshots docs/img            # mock backend (fixture box mesh)
    python -m fesolver.gui.screenshots docs/img --real --mesh examples/data/bracket.msh

No numerics: the window does the work through its backend, this module only clicks and paints.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # before Qt is imported
if os.name == "nt":     # the offscreen platform finds no fonts on Windows (text comes out as boxes)
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"),
                                                         "Fonts"))

import numpy as np  # noqa: E402
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtGui import QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from fesolver.core.types import FixedSupport, ForceLoad  # noqa: E402
from fesolver.gui.backend import Backend, MockBackend, RealBackend  # noqa: E402
from fesolver.gui.main_window import MainWindow  # noqa: E402

SHOTS = ("setup", "results")            # file stems, in the order they are captured
DEFAULT_SIZE = (1280, 800)
DEFAULT_MATERIAL = "Aluminum 7075-T6"
DEMO_MESH = "examples/data/bracket.msh"     # for --real
MOCK_MESH = "box.msh"                       # the mock ignores the path; this is the label
FORCE_N = (0.0, 0.0, -1000.0)


def _app() -> QApplication:
    return QApplication.instance() or QApplication(sys.argv[:1])


def _settle() -> None:
    app = _app()
    for _ in range(3):
        app.processEvents()


def _pick_face(window: MainWindow, face: int) -> None:
    tris = np.flatnonzero(window.mesh.surface_groups == face)
    window.pick_tri(int(tris[0]))


def demo_window(backend: Backend | None = None, mesh_path: str | Path = MOCK_MESH,
                size: tuple[int, int] = DEFAULT_SIZE, material: str = DEFAULT_MATERIAL,
                fixed_face: int = 0, load_face: int = 5) -> MainWindow:
    """An offscreen window with the manual acceptance setup done, ready to Run.

    Fixed support on surface group `fixed_face`, a 1 kN -Z force on `load_face`, which stays
    selected so the setup screenshot shows the highlight.
    """
    _app()
    window = MainWindow(backend=backend or MockBackend(), off_screen=True)
    window.report_error = _raise                # no modal dialogs in a headless run
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(*size)
    window.show()                               # lays the widgets out; nothing reaches the screen
    _settle()
    window.open_mesh(mesh_path)
    if window.mesh is None:
        raise RuntimeError(f"could not load {mesh_path}")
    if window.material_combo.findText(material) >= 0:
        window.material_combo.setCurrentText(material)
    _pick_face(window, fixed_face)
    window.add_condition(FixedSupport("Fixed", window.selection()))
    _pick_face(window, load_face)
    window.add_condition(ForceLoad("Force 1 kN", window.selection(), FORCE_N))
    _settle()
    return window


def _raise(message: str, details: str = "") -> None:
    raise RuntimeError(f"{message}\n{details}".strip())


def solve(window: MainWindow, timeout: float = 120.0) -> None:
    """Click Run and wait for the worker thread, processing Qt events meanwhile."""
    app = _app()
    window.run_button.click()
    deadline = time.monotonic() + timeout
    while window.is_running():
        if time.monotonic() > deadline:
            raise TimeoutError("the run did not finish")
        app.processEvents()
        time.sleep(0.01)
    _settle()
    if not window.showing_results:
        raise RuntimeError("the run finished without results")


def grab_window(window: MainWindow) -> QImage:
    """Picture of the whole window, with the 3D view rendered into it.

    `QWidget.grab` cannot see the 3D view, whose offscreen VTK render window has no current GL
    context. So the view's props (meshes, glyphs, scalar bar, text) and camera are copied into a
    throwaway offscreen `pyvista.Plotter` of the widget's size, and its frame is painted over
    the view's place in the grabbed window.
    """
    _settle()
    view = window.plotter.interactor
    w, h = view.width(), view.height()
    scene = _render_scene(window.plotter.renderer, (w, h))
    image = window.grab().toImage().convertToFormat(QImage.Format.Format_RGB888)
    painter = QPainter(image)
    painter.drawImage(view.mapTo(window, QPoint(0, 0)), scene)
    painter.end()
    return image


def _render_scene(renderer, size: tuple[int, int]) -> QImage:
    import pyvista as pv

    plotter = pv.Plotter(off_screen=True, window_size=size)
    try:
        plotter.set_background(renderer.background_color)
        props = renderer.GetViewProps()
        props.InitTraversal()
        for _ in range(props.GetNumberOfItems()):
            plotter.renderer.AddViewProp(props.GetNextProp())
        plotter.add_axes()
        plotter.camera = renderer.camera.copy()
        frame = np.ascontiguousarray(plotter.screenshot(return_img=True)[:, :, :3])
    finally:
        plotter.close()
    fh, fw = frame.shape[:2]
    return QImage(frame.data, fw, fh, 3 * fw, QImage.Format.Format_RGB888).copy()


def capture_readme_screenshots(out_dir: str | Path, backend: Backend | None = None,
                               mesh_path: str | Path = MOCK_MESH,
                               size: tuple[int, int] = DEFAULT_SIZE) -> list[Path]:
    """Save `setup.png` (supports and loads on the model) and `results.png` (von Mises contour
    with a probe on the most stressed node) to `out_dir`; returns their paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    window = demo_window(backend, mesh_path, size)
    try:
        paths = []
        shot = out / f"{SHOTS[0]}.png"
        if not grab_window(window).save(str(shot)):
            raise OSError(f"could not write {shot}")
        paths.append(shot)

        solve(window)
        window.centralWidget().widget(0).ensureWidgetVisible(window.results_box)
        window.probe(int(np.argmax(window.results.von_mises_nodal)))
        shot = out / f"{SHOTS[1]}.png"
        if not grab_window(window).save(str(shot)):
            raise OSError(f"could not write {shot}")
        paths.append(shot)
        return paths
    finally:
        window.close()


def _size(text: str) -> tuple[int, int]:
    w, _, h = text.lower().partition("x")
    return int(w), int(h)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Save README screenshots of the fesolver GUI.")
    parser.add_argument("out_dir", nargs="?", default="docs/img")
    parser.add_argument("--real", action="store_true",
                        help="use the real modules instead of the mock backend")
    parser.add_argument("--mesh", default=None,
                        help=f"mesh file for --real (default {DEMO_MESH}); the mock ignores it")
    parser.add_argument("--size", type=_size, default=DEFAULT_SIZE, help="WIDTHxHEIGHT")
    args = parser.parse_args(argv)
    backend = RealBackend() if args.real else MockBackend()
    mesh = args.mesh or (DEMO_MESH if args.real else MOCK_MESH)
    for path in capture_readme_screenshots(args.out_dir, backend, mesh, args.size):
        print(path)


if __name__ == "__main__":
    main()
