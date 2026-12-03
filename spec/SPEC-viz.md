# SPEC viz — owner Shanko — depends on: core
Goal: SolidWorks-like contour plots on any PyVista plotter.
- `build_grid(mesh)`: UnstructuredGrid from tets (cell type TETRA).
- `show_results(plotter, mesh, results, field, deform_scale, show_edges, clim)`: warped by displacement * scale, nodal scalar contour, jet/rainbow colormap, scalar bar with units, min/max annotation.
- Also helpers the GUI needs: `show_mesh`, `highlight_tris(plotter, mesh, tri_ids, color)`, `add_support_glyphs`, `add_force_arrows`.
Acceptance: develop only against `make_box_mesh` + `make_fake_results`; screenshot test off-screen (`pyvista.OFF_SCREEN`) shows scalar bar; deform_scale=0 reproduces undeformed shape.
