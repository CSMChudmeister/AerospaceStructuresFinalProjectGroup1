
"""Tests for stress and strain recovery."""

import numpy as np
import pytest

from fesolver.core.types import Material, Mesh, Solution
from fesolver.post.stress import (
    compute_results,
    principal_stresses,
    von_mises,
)
from fesolver.testing import make_box_mesh

## Uniaxial Stress

def test_von_mises_uniaxial():
    stress = np.array([100.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    assert von_mises(stress) == pytest.approx(100.0)


## Pure Shear

def test_von_mises_pure_shear():
    stress = np.array([0.0, 0.0, 0.0, 100.0, 0.0, 0.0])

    assert von_mises(stress) == pytest.approx(np.sqrt(3) * 100.0)


## Hydrostatic Stress

def test_von_mises_hydrostatic():
    stress = np.array([100.0, 100.0, 100.0, 0.0, 0.0, 0.0])

    assert von_mises(stress) == pytest.approx(0.0)


## Uniform Strain

def test_uniform_strain():
    m = make_box_mesh(1, 1, 1, 1.0, 1.0, 1.0)
    material = Material("Steel", 200e9, 0.3, 7850)

    displacement = np.zeros_like(m.nodes)
    displacement[:, 0] = 0.001 * m.nodes[:, 0]

    solution = Solution(
        displacement=displacement,
        reactions=np.zeros_like(m.nodes),
    )

    results = compute_results(m, material, solution)

    expected_strain = np.array([
        0.001, 0.0, 0.0, 0.0, 0.0, 0.0
    ])

    expected_stress = material.D @ expected_strain

    assert np.allclose(results.strain_elem, expected_strain)
    assert np.allclose(results.stress_elem, expected_stress)


## Principal Stresses

def test_principal_stresses():
    stress = np.array([100.0, 50.0, 25.0, 0.0, 0.0, 0.0])

    principal = principal_stresses(stress)

    assert np.allclose(principal, [100.0, 50.0, 25.0])


## Principal Stresses in Pure Shear

def test_principal_pure_shear():
    stress = np.array([0.0, 0.0, 0.0, 100.0, 0.0, 0.0])

    principal = principal_stresses(stress)

    assert np.allclose(principal, [100.0, 0.0, -100.0])


## Nodal Averaging

def test_nodal_averaging():
    m = make_box_mesh(1, 1, 1, 1.0, 1.0, 1.0)
    material = Material("Steel", 200e9, 0.3, 7850)

    displacement = np.zeros_like(m.nodes)
    displacement[:, 0] = 0.001 * m.nodes[:, 0]

    solution = Solution(
        displacement=displacement,
        reactions=np.zeros_like(m.nodes),
    )

    results = compute_results(m, material, solution)

    expected_strain = np.array([
        0.001, 0.0, 0.0, 0.0, 0.0, 0.0
    ])

    expected_stress = material.D @ expected_strain

    assert np.allclose(results.strain_nodal, expected_strain)
    assert np.allclose(results.stress_nodal, expected_stress)


## Unequal Element Volumes

def test_unequal_volume_averaging():
    nodes = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -2.0],
    ])

    elements = np.array([
        [0, 1, 2, 3],
        [0, 2, 1, 4],
    ])

    m = Mesh.from_tets(nodes, elements)
    material = Material("Steel", 200e9, 0.3, 7850)

    displacement = np.zeros_like(m.nodes)
    displacement[3, 2] = 0.001
    displacement[4, 2] = -0.004

    solution = Solution(
        displacement=displacement,
        reactions=np.zeros_like(m.nodes),
    )

    results = compute_results(m, material, solution)

    expected_strain = np.array([
        0.0, 0.0, (0.001 + 2 * 0.002) / 3,
        0.0, 0.0, 0.0
    ])

    expected_stress = material.D @ expected_strain

    assert np.allclose(results.strain_nodal[:3], expected_strain)
    assert np.allclose(results.stress_nodal[:3], expected_stress)


## Safety Factor

def test_safety_factor():
    m = make_box_mesh()
    material = Material(
        "Steel", 200e9, 0.3, 7850,
        yield_strength=250e6,
    )

    displacement = np.zeros_like(m.nodes)
    displacement[:, 0] = 0.001 * m.nodes[:, 0]

    solution = Solution(
        displacement=displacement,
        reactions=np.zeros_like(m.nodes),
    )

    results = compute_results(m, material, solution)

    safety_factor = results.extra_nodal_scalars[
        "Safety factor (yield)"
    ]

    expected = 250e6 / results.von_mises_nodal

    assert np.allclose(safety_factor, expected)


## Safety Factor Cap

def test_safety_factor_cap():
    m = make_box_mesh()
    material = Material(
        "Steel", 200e9, 0.3, 7850,
        yield_strength=250e6,
    )

    solution = Solution(
        displacement=np.zeros_like(m.nodes),
        reactions=np.zeros_like(m.nodes),
    )

    results = compute_results(m, material, solution)

    safety_factor = results.extra_nodal_scalars[
        "Safety factor (yield)"
    ]

    assert np.allclose(safety_factor, 15.0)


## Material Without Yield Strength

def test_no_yield_strength():
    m = make_box_mesh()
    material = Material("Steel", 200e9, 0.3, 7850)

    solution = Solution(
        displacement=np.zeros_like(m.nodes),
        reactions=np.zeros_like(m.nodes),
    )

    results = compute_results(m, material, solution)

    assert "Safety factor (yield)" not in results.extra_nodal_scalars
