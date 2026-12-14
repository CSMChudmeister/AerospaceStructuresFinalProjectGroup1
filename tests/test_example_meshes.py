"""The report's beam meshes in examples/data: right size, clean elements, pickable faces."""
from pathlib import Path

import numpy as np
import pytest

from fesolver.core.mesh_utils import tet_volumes
from fesolver.mesh_io import load_mesh, load_stl_surface, mesh_quality_report

DATA = Path(__file__).parents[1] / "examples" / "data"


# Simple: 6 flat faces. Modified: bottom, top, root, tip, straight edge, curved edge, 4 holes.
@pytest.mark.parametrize(("name", "n_faces"), [("Simple_Beam", 6), ("Modified_Beam", 10)])
def test_beam_mesh_matches_its_stl(name, n_faces):
    mesh = load_mesh(DATA / f"{name}.msh", 1e-3)                        # files are in mm
    np.testing.assert_allclose(np.ptp(mesh.nodes, axis=0), [10.0, 1.0, 0.15], rtol=1e-9)
    v, t = load_stl_surface(DATA / f"{name}.STL", 1e-3)
    a, b, c = v[t].transpose(1, 0, 2)
    stl_volume = np.einsum("ij,ij->", a, np.cross(b, c)) / 6            # divergence theorem
    assert tet_volumes(mesh.nodes, mesh.elements).sum() == pytest.approx(stl_volume, rel=1e-5)
    assert mesh_quality_report(mesh)["n_inverted"] == 0
    assert len(np.unique(mesh.surface_groups)) == n_faces
    # bending in z needs many layers through the 0.15 m thickness (tet4 is too stiff otherwise)
    assert len(np.unique(mesh.nodes[mesh.nodes[:, 0] < 1e-9, 2].round(6))) >= 11
