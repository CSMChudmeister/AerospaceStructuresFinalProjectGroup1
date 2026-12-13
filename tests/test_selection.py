import numpy as np

from fesolver.conditions.selection import (
    select_tris_by_group,
    select_tris_in_box,
    select_tris_on_plane,
)
from fesolver.core.types import Mesh
from fesolver.testing import make_box_mesh


def test_select_tris_on_plane():
    mesh = make_box_mesh(1, 1, 1, 1., 1., 1.)

    selection = select_tris_on_plane(
        mesh,
        np.array([0., 0., 0.]),
        np.array([1., 0., 0.]),
        1e-9,
    )

    assert len(selection.tri_ids) == 2
    nodes = mesh.surface_tris[selection.tri_ids]
    assert np.allclose(mesh.nodes[nodes, 0], 0.)


def test_select_tris_in_box():
    mesh = make_box_mesh(1, 1, 1, 1., 1., 1.)

    selection = select_tris_in_box(
        mesh,
        np.array([0.9, 0., 0.]),
        np.array([1., 1., 1.]),
    )

    assert len(selection.tri_ids) == 2

    centroids = mesh.nodes[
        mesh.surface_tris[selection.tri_ids]
    ].mean(axis=1)

    assert np.allclose(centroids[:, 0], 1.)


def test_select_tris_by_group():
    mesh = make_box_mesh(1, 1, 1, 1., 1., 1.)

    groups = np.zeros(len(mesh.surface_tris), dtype=np.int64)
    groups[:2] = 1

    mesh = Mesh(
        mesh.nodes,
        mesh.elements,
        mesh.surface_tris,
        groups,
    )

    selection = select_tris_by_group(
        mesh, np.array([1])
    )

    assert np.array_equal(
        selection.tri_ids, np.array([0, 1])
    )