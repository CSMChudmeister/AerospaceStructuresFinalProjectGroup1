# SPEC mesh-io — owner Kaden — depends on: core
Goal: any free-mesher output becomes a valid `Mesh` in metres.
- `load_mesh(path, unit_scale, segment_angle_deg)`: meshio read (.msh v2/v4, .vtk/.vtu, .inp, .med); keep only tet4 cells (warn on others, error if none); scale to metres; `Mesh.from_tets`; fill `surface_groups` via `segment_surface` (or Gmsh surface tags if present).
- `load_stl_surface`: display reference only.
- `mesh_quality_report`: counts, volume min/max, worst aspect ratio, inverted/orphan nodes.
Acceptance: box.msh + one curved part load; mm file with `unit_scale=1e-3` gives metre coordinates; an STL passed to `load_mesh` raises a helpful error ("surface-only, needs a volume mesh — see docs/MESHING.md"); duplicate/orphan nodes handled.
Tests: `tests/test_mesh_io.py` using small .msh files in `examples/data/`.
