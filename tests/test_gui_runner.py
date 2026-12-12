"""Tests for the Qt-free run helpers (S5): pre-run checks, result checks, error messages.

No Qt here, so these run in CI.
"""
import numpy as np
import pytest

from fesolver.core.types import (
    FixedSupport,
    ForceLoad,
    GravityLoad,
    Selection,
    Study,
)
from fesolver.gui.runner import SolveError, check_results, describe_error, preflight
from fesolver.materials import get_material, list_materials
from fesolver.testing import make_box_mesh, make_fake_results


@pytest.fixture
def mesh():
    return make_box_mesh()


@pytest.fixture
def material():
    return get_material(list_materials()[0])


def _sel(mesh, face=0):
    return Selection(tri_ids=np.flatnonzero(mesh.surface_groups == face))


# ----------------------------------------------------------------------------- preflight
def test_preflight_ok(mesh, material):
    study = Study(mesh, material, [FixedSupport("S", _sel(mesh))],
                  [ForceLoad("F", _sel(mesh, 5), (0.0, 0.0, -1.0))])
    assert preflight(study) == []


def test_preflight_needs_a_support(mesh, material):
    problems = preflight(Study(mesh, material, [], [GravityLoad()]))
    assert len(problems) == 1 and "support" in problems[0].lower()


def test_preflight_needs_a_load(mesh, material):
    problems = preflight(Study(mesh, material, [FixedSupport("S", _sel(mesh))], []))
    assert len(problems) == 1 and "load" in problems[0].lower()


def test_prescribed_displacement_counts_as_loading(mesh, material):
    sup = FixedSupport("S", _sel(mesh), (True, True, True), (0.0, 0.0, 1e-3))
    assert preflight(Study(mesh, material, [sup], [])) == []


def test_preflight_lists_every_problem(mesh, material):
    assert len(preflight(Study(mesh, material))) == 2


# ----------------------------------------------------------------------------- check_results
def test_check_results_passes_finite(mesh):
    check_results(make_fake_results(mesh))      # no exception


def test_check_results_rejects_nan_as_singular(mesh):
    res = make_fake_results(mesh)
    res.displacement[3, 1] = np.nan             # what spsolve returns for a singular matrix
    with pytest.raises(SolveError, match="(?i)singular"):
        check_results(res)


# ----------------------------------------------------------------------------- describe_error
@pytest.mark.parametrize("exc", [
    np.linalg.LinAlgError("Singular matrix"),
    RuntimeError("stiffness matrix is singular: 6 rigid-body modes"),
    SolveError("The solution is not finite: the stiffness matrix is singular."),
])
def test_singular_errors_explain_constraints(exc):
    msg = describe_error(exc)
    assert "singular" in msg.lower() and "support" in msg.lower()


def test_unfinished_module_is_named():
    msg = describe_error(NotImplementedError("owner: Xander"))
    assert "not finished" in msg.lower() and "Xander" in msg


def test_memory_error_message():
    assert "memory" in describe_error(MemoryError()).lower()


def test_other_errors_show_type_and_text():
    msg = describe_error(ValueError("selection is empty"))
    assert "ValueError" in msg and "selection is empty" in msg
