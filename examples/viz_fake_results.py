"""Eyeball check for S1: contour plot of fake results on a box mesh.

Run from the repo root:  python examples/viz_fake_results.py
"""
import pyvista as pv

from fesolver.testing import make_box_mesh, make_fake_results
from fesolver.viz import show_results


def main() -> None:
    mesh = make_box_mesh(nx=20, ny=4, nz=4)
    results = make_fake_results(mesh)
    pl = pv.Plotter(window_size=(1100, 600))
    show_results(pl, mesh, results, "Von Mises stress [Pa]", deform_scale=100, show_edges=True)
    pl.view_isometric()
    pl.show()


if __name__ == "__main__":
    main()
