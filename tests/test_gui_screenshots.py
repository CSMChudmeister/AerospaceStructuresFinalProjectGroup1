"""S7: offscreen smoke test of the whole GUI flow and the README screenshots. Marked `gui`.

Run locally with:  pytest -q -m gui
"""
import os

import numpy as np
import pytest

pytestmark = pytest.mark.gui

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pyvistaqt")
pytest.importorskip("pyvista")

from fesolver.gui.backend import MockBackend  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def _pixels(path):
    from PySide6.QtGui import QImage

    img = QImage(str(path)).convertToFormat(QImage.Format.Format_RGB888)
    assert not img.isNull(), f"{path} is not a readable image"
    w, h, stride = img.width(), img.height(), img.bytesPerLine()
    raw = np.frombuffer(img.constBits(), np.uint8, count=stride * h).reshape(h, stride)
    return raw[:, : 3 * w].reshape(h, w, 3).copy()   # own the pixels: `img` is freed on return


def _n_colours(rgb):
    return len(np.unique(rgb.reshape(-1, 3), axis=0))


def test_demo_flow_reaches_results_offscreen(qapp):
    from fesolver.gui.screenshots import demo_window, solve

    w = demo_window(MockBackend())
    try:
        assert w.mesh is not None and w.material is not None
        assert len(w.setup.supports) == 1 and len(w.setup.loads) == 1
        assert not w.showing_results
        solve(w)
        assert w.showing_results and w.results is not None
        assert w.results_box.isEnabled()
        assert list(w.plotter.scalar_bars.keys()) == ["Von Mises stress [Pa]"]
    finally:
        w.close()


def test_grab_window_includes_rendered_3d_view(qapp, tmp_path):
    from fesolver.gui.screenshots import demo_window, grab_window, solve

    w = demo_window(MockBackend(), size=(1000, 640))
    try:
        solve(w)
        img = grab_window(w)
        assert (img.width(), img.height()) == (1000, 640)
        path = tmp_path / "w.png"
        assert img.save(str(path))
        rgb = _pixels(path)
        view = w.plotter.interactor
        top_left = view.mapTo(w, view.rect().topLeft())
        x0, y0 = top_left.x(), top_left.y()
        region = rgb[y0:y0 + view.height(), x0:x0 + view.width()]
        assert _n_colours(region) > 100         # a contour, not a blank/black widget
        assert region.mean() > 40               # not the black frame offscreen GL leaves
    finally:
        w.close()


def test_capture_readme_screenshots(qapp, tmp_path):
    from fesolver.gui.screenshots import SHOTS, capture_readme_screenshots

    paths = capture_readme_screenshots(tmp_path, MockBackend(), size=(900, 600))
    assert [p.name for p in paths] == [f"{name}.png" for name in SHOTS]
    images = [_pixels(p) for p in paths]
    for rgb in images:
        assert rgb.shape == (600, 900, 3)
        assert _n_colours(rgb) > 100
    assert not np.array_equal(images[0], images[1])   # setup view differs from results view


def test_screenshots_cli_writes_files(qapp, tmp_path):
    from fesolver.gui.screenshots import SHOTS, main

    main([str(tmp_path), "--size", "800x500"])
    for name in SHOTS:
        assert (tmp_path / f"{name}.png").stat().st_size > 10_000
