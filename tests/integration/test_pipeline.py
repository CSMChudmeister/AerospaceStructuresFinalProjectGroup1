"""End-to-end check of the whole chain. xfails (not fails) until every module is implemented;
Kaden removes the xfail marker at the Integration checkpoint."""
import numpy as np
import pytest

from fesolver.conditions import select_tris_on_plane
from fesolver.core.types import FixedSupport, ForceLoad, Study
from fesolver.materials import get_material
from fesolver.pipeline import run_study
from fesolver.testing import make_box_mesh

pytestmark = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                               reason="modules not implemented yet")


def test_axial_bar_matches_hand_calc():
    L, w = 1.0, 0.1
    mesh = make_box_mesh(10, 2, 2, L, w, w)
    steel = get_material("Steel AISI 1020 (as rolled)")
    wall = select_tris_on_plane(mesh, np.array([0, 0, 0.0]), np.array([1, 0, 0.0]), 1e-9)
    tip = select_tris_on_plane(mesh, np.array([L, 0, 0.0]), np.array([1, 0, 0.0]), 1e-9)
    P = 1e4
    study = Study(mesh, steel, [FixedSupport("wall", wall)], [ForceLoad("pull", tip, (P, 0, 0))])
    res = run_study(study)

    area = w * w
    expected_stress = P / area
    expected_tip_u = P * L / (area * steel.youngs_modulus)
    assert res.displacement[np.isclose(mesh.nodes[:, 0], L), 0].mean() == pytest.approx(
        expected_tip_u, rel=0.15)   # fixed wall adds local stiffening, so loose tolerance
    mid = np.isclose(mesh.nodes[:, 0], L / 2)
    assert res.von_mises_nodal[mid].mean() == pytest.approx(expected_stress, rel=0.15)
    assert res.reactions[np.isclose(mesh.nodes[:, 0], 0), 0].sum() == pytest.approx(-P, rel=1e-6)
