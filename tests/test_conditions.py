
"""Tests for boundary conditions."""
import numpy as np
import pytest

from fesolver.conditions.apply import build_boundary_conditions
from fesolver.conditions.selection import select_tris_on_plane
from fesolver.core.types import (
    FixedSupport,
    ForceLoad,
    GravityLoad,
    Material,
    PressureLoad,
    Selection,
    Study,
)
from fesolver.testing import make_box_mesh

## Fixed Support

def test_fixed_support():
    m = make_box_mesh(1, 1, 1, 1.0, 1.0, 1.0)
    material = Material("Steel", 200e9, 0.3, 7850)

    selection = select_tris_on_plane(
        m,
        point=np.array([0.0, 0.0, 0.0]),
        normal=np.array([1.0, 0.0, 0.0]),
        tol=1e-9,
    )

    support = FixedSupport("fixed", selection)
    study = Study(m, material, supports=[support])

    bc = build_boundary_conditions(study)

    assert bc.fixed_dofs.tolist() == list(range(12))
    assert np.allclose(bc.fixed_values, 0.0)
    assert bc.force.shape == (3 * m.n_nodes,)
    assert np.allclose(bc.force, 0.0)


## Rollers

def test_roller_support():
    m = make_box_mesh()
    material = Material("Steel", 200e9, 0.3, 7850)

    selection = Selection(node_ids=np.array([0, 1]))

    support = FixedSupport(
        "roller",
        selection,
        fixed=(True, False, False),
    )

    study = Study(m, material, supports=[support])
    bc = build_boundary_conditions(study)

    assert bc.fixed_dofs.tolist() == [0, 3]
    assert np.allclose(bc.fixed_values, 0.0)


## Displacement

def test_prescribed_displacement():
    m = make_box_mesh()
    material = Material("Steel", 200e9, 0.3, 7850)

    selection = Selection(node_ids=np.array([0]))

    support = FixedSupport(
        "displacement",
        selection,
        fixed=(True, False, False),
        values=(0.001, 0.0, 0.0),
    )

    study = Study(m, material, supports=[support])
    bc = build_boundary_conditions(study)

    assert bc.fixed_dofs.tolist() == [0]
    assert np.allclose(bc.fixed_values, [0.001])


## Overlap

def test_overlapping_supports():
    m = make_box_mesh()
    material = Material("Steel", 200e9, 0.3, 7850)

    selection = Selection(node_ids=np.array([0]))

    support1 = FixedSupport(
        "support1", selection, fixed=(True, True, False)
    )

    support2 = FixedSupport(
        "support2", selection, fixed=(True, False, True)
    )

    study = Study(m, material, supports=[support1, support2])
    bc = build_boundary_conditions(study)

    assert bc.fixed_dofs.tolist() == [0, 1, 2]
    assert np.allclose(bc.fixed_values, 0.0)

## Conflicting Supports

def test_conflicting_supports():
    m = make_box_mesh()
    material = Material("Steel", 200e9, 0.3, 7850)

    selection = Selection(node_ids=np.array([0]))

    support1 = FixedSupport(
        "support1",
        selection,
        fixed=(True, False, False),
        values=(0.0, 0.0, 0.0),
    )

    support2 = FixedSupport(
        "support2",
        selection,
        fixed=(True, False, False),
        values=(0.001, 0.0, 0.0),
    )

    study = Study(m, material, supports=[support1, support2])

    with pytest.warns(UserWarning, match="Conflicting"):
        bc = build_boundary_conditions(study)

    assert bc.fixed_dofs.tolist() == [0]
    assert np.allclose(bc.fixed_values, [0.001])


## Surface Force

def test_surface_force():
    m = make_box_mesh(1, 1, 1, 1.0, 1.0, 1.0)
    material = Material("Steel", 200e9, 0.3, 7850)

    selection = select_tris_on_plane(
        m,
        point=np.array([1.0, 0.0, 0.0]),
        normal=np.array([1.0, 0.0, 0.0]),
        tol=1e-9,
    )

    load = ForceLoad("force", selection, (100.0, 0.0, 0.0))
    study = Study(m, material, loads=[load])

    bc = build_boundary_conditions(study)

    total_force = bc.force.reshape(-1, 3).sum(axis=0)

    assert total_force == pytest.approx(
        [100.0, 0.0, 0.0], rel=1e-9
    )


## Nodal Force

def test_nodal_force():
    m = make_box_mesh()
    material = Material("Steel", 200e9, 0.3, 7850)

    selection = Selection(node_ids=np.array([0, 1]))

    load = ForceLoad("force", selection, (100.0, 0.0, 0.0))
    study = Study(m, material, loads=[load])

    bc = build_boundary_conditions(study)

    assert bc.force[0] == pytest.approx(50.0)
    assert bc.force[3] == pytest.approx(50.0)

    total_force = bc.force.reshape(-1, 3).sum(axis=0)

    assert total_force == pytest.approx(
        [100.0, 0.0, 0.0], rel=1e-9
    )

## Pressure Load

def test_pressure_load():
    m = make_box_mesh(1, 1, 1, 1.0, 1.0, 1.0)
    material = Material("Steel", 200e9, 0.3, 7850)

    selection = select_tris_on_plane(
        m,
        point=np.array([1.0, 0.0, 0.0]),
        normal=np.array([1.0, 0.0, 0.0]),
        tol=1e-9,
    )

    load = PressureLoad("pressure", selection, 100.0)
    study = Study(m, material, loads=[load])

    bc = build_boundary_conditions(study)

    total_force = bc.force.reshape(-1, 3).sum(axis=0)

    assert total_force == pytest.approx(
        [-100.0, 0.0, 0.0], rel=1e-9
    )


## Unequal Triangle Areas

def test_unequal_triangle_areas():
    m = make_box_mesh(1, 1, 1, 2.0, 1.0, 1.0)
    material = Material("Steel", 200e9, 0.3, 7850)

    from fesolver.core.mesh_utils import tri_areas_normals

    areas, _ = tri_areas_normals(m.nodes, m.surface_tris)

    tri1 = np.argmin(areas)
    tri2 = np.argmax(areas)

    selection = Selection(tri_ids=np.array([tri1, tri2]))

    load = ForceLoad("force", selection, (300.0, 0.0, 0.0))
    study = Study(m, material, loads=[load])

    bc = build_boundary_conditions(study)

    expected = np.zeros((m.n_nodes, 3))

    for node in m.surface_tris[tri1]:
        expected[node, 0] += 100.0 / 3

    for node in m.surface_tris[tri2]:
        expected[node, 0] += 200.0 / 3

    assert np.allclose(bc.force.reshape(-1, 3), expected)



## Gravity Load

def test_gravity_load():
    m = make_box_mesh(1, 1, 1, 1.0, 1.0, 1.0)
    material = Material("Steel", 200e9, 0.3, 7850)

    load = GravityLoad()
    study = Study(m, material, loads=[load])

    bc = build_boundary_conditions(study)

    total_force = bc.force.reshape(-1, 3).sum(axis=0)

    expected_force = 7850 * 1.0 * -9.81

    assert total_force == pytest.approx(
        [0.0, 0.0, expected_force], rel=1e-9
    )
