"""End-to-end check of the whole chain: Study -> conditions -> solver -> post."""
import numpy as np
import pytest

from fesolver.conditions import select_tris_on_plane
from fesolver.core.types import FixedSupport, ForceLoad, Study
from fesolver.materials import get_material
from fesolver.pipeline import run_study
from fesolver.testing import make_box_mesh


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


def test_cantilever_matches_beam_theory():
    """Euler-Bernoulli, L/h = 10. Measured on this mesh: deflection -11.6 %, stress -8.7 % (tet4
    is too stiff in bending, docs/CONVERGENCE.md), hence the one-sided 15 % limits."""
    L, w, P = 1.0, 0.1, 1000.0
    mesh = make_box_mesh(60, 6, 6, L, w, w)
    mat = get_material("Aluminum 6061-T6")
    wall = select_tris_on_plane(mesh, np.array([0, 0, 0.0]), np.array([1, 0, 0.0]), 1e-9)
    tip = select_tris_on_plane(mesh, np.array([L, 0, 0.0]), np.array([1, 0, 0.0]), 1e-9)
    res = run_study(Study(mesh, mat, [FixedSupport("wall", wall)],
                          [ForceLoad("tip", tip, (0, 0, -P))]))
    inertia = w**4 / 12

    deflection = -res.displacement[np.isclose(mesh.nodes[:, 0], L), 2].mean()
    assert 0.85 < deflection / (P * L**3 / (3 * mat.youngs_modulus * inertia)) < 1.0

    # sigma_xx = M z / I, fitted over the middle of the span; the sign is checked too:
    # a downward tip load puts the top (+z) in tension
    x, _, z = mesh.nodes[mesh.elements].mean(axis=1).T
    middle = (x > 0.4 * L) & (x < 0.6 * L)
    theory = P * (L - x[middle]) * (z[middle] - w / 2) / inertia
    assert 0.85 < (res.stress_elem[middle, 0] @ theory) / (theory @ theory) < 1.0

    # statics is exact on any mesh: wall reaction P upwards, wall moment of magnitude P L about y
    np.testing.assert_allclose(res.reactions.sum(axis=0), [0, 0, P], atol=1e-6 * P)
    moment = (mesh.nodes[:, 2] * res.reactions[:, 0] - mesh.nodes[:, 0] * res.reactions[:, 2]).sum()
    assert moment == pytest.approx(-P * L, rel=1e-6)
