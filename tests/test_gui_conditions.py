"""Tests for the GUI's supports/loads list (S4). Pure Python, no Qt: these run in CI."""
import numpy as np
import pytest

from fesolver.core.types import (
    FixedSupport,
    ForceLoad,
    GravityLoad,
    PressureLoad,
    Selection,
)
from fesolver.gui.conditions import StudySetup, describe

FACE = Selection(tri_ids=np.array([0, 1, 2], dtype=np.int64))
EMPTY = Selection()


def test_starts_empty():
    s = StudySetup()
    assert s.supports == [] and s.loads == []


def test_add_support_and_loads_go_to_right_lists():
    s = StudySetup()
    s.add(FixedSupport("Fixed 1", FACE))
    s.add(ForceLoad("Force 1", FACE, (0.0, 0.0, -1000.0)))
    s.add(PressureLoad("Pressure 1", FACE, 1e5))
    s.add(GravityLoad())
    assert [c.name for c in s.supports] == ["Fixed 1"]
    assert [c.name for c in s.loads] == ["Force 1", "Pressure 1", "gravity"]


@pytest.mark.parametrize("cond", [
    FixedSupport("a", EMPTY),
    ForceLoad("b", EMPTY, (1.0, 0.0, 0.0)),
    PressureLoad("c", EMPTY, 1.0),
])
def test_face_conditions_need_a_selection(cond):
    with pytest.raises(ValueError, match="[Ss]elect"):
        StudySetup().add(cond)


def test_node_selection_is_enough():
    s = StudySetup()
    s.add(ForceLoad("f", Selection(node_ids=np.array([3])), (1.0, 0.0, 0.0)))
    assert len(s.loads) == 1


@pytest.mark.parametrize("cond", [
    FixedSupport("free", FACE, fixed=(False, False, False)),
    ForceLoad("zero", FACE, (0.0, 0.0, 0.0)),
    ForceLoad("nan", FACE, (float("nan"), 0.0, 0.0)),
    PressureLoad("zero", FACE, 0.0),
    PressureLoad("inf", FACE, float("inf")),
    GravityLoad(acceleration=(0.0, 0.0, 0.0)),
    FixedSupport("nanval", FACE, values=(float("nan"), 0.0, 0.0)),
])
def test_meaningless_values_rejected(cond):
    with pytest.raises(ValueError):
        StudySetup().add(cond)


def test_duplicate_names_rejected_and_only_one_gravity():
    s = StudySetup()
    s.add(ForceLoad("F", FACE, (1.0, 0.0, 0.0)))
    with pytest.raises(ValueError, match="name"):
        s.add(FixedSupport("F", FACE))          # names unique across supports AND loads
    s.add(GravityLoad())
    with pytest.raises(ValueError, match="[Gg]ravity"):
        s.add(GravityLoad(name="g2"))


def test_replace_keeps_position():
    s = StudySetup()
    s.add(ForceLoad("A", FACE, (1.0, 0.0, 0.0)))
    s.add(ForceLoad("B", FACE, (2.0, 0.0, 0.0)))
    s.replace("load", 0, ForceLoad("A", FACE, (5.0, 0.0, 0.0)))   # same name allowed for itself
    assert [c.name for c in s.loads] == ["A", "B"]
    assert s.loads[0].force == (5.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="name"):
        s.replace("load", 0, ForceLoad("B", FACE, (1.0, 0.0, 0.0)))


def test_replace_gravity_with_gravity_allowed():
    s = StudySetup()
    s.add(GravityLoad())
    s.replace("load", 0, GravityLoad(acceleration=(0.0, -9.81, 0.0)))
    assert s.loads[0].acceleration == (0.0, -9.81, 0.0)


def test_replace_validates_and_kind_must_match():
    s = StudySetup()
    s.add(FixedSupport("S", FACE))
    with pytest.raises(ValueError):
        s.replace("support", 0, FixedSupport("S", EMPTY))
    with pytest.raises(ValueError, match="support"):
        s.replace("support", 0, ForceLoad("S", FACE, (1.0, 0.0, 0.0)))
    assert s.supports[0].selection is FACE        # unchanged after failed edits


def test_remove_and_clear():
    s = StudySetup()
    s.add(FixedSupport("S1", FACE))
    s.add(FixedSupport("S2", FACE))
    s.add(GravityLoad())
    s.remove("support", 0)
    assert [c.name for c in s.supports] == ["S2"]
    with pytest.raises(IndexError):
        s.remove("load", 5)
    s.clear()
    assert s.supports == [] and s.loads == []


def test_next_name_counts_per_prefix():
    s = StudySetup()
    assert s.next_name("Fixed") == "Fixed 1"
    s.add(FixedSupport("Fixed 1", FACE))
    s.add(FixedSupport("Fixed 3", FACE))
    assert s.next_name("Fixed") == "Fixed 2"
    assert s.next_name("Force") == "Force 1"


def test_lists_are_copies():
    s = StudySetup()
    s.supports.append(FixedSupport("x", EMPTY))     # must not sneak past validation
    assert s.supports == []


# ----------------------------------------------------------------------------- describe
def test_describe_fixed_and_roller():
    assert describe(FixedSupport("Fixed 1", FACE)) == "Fixed 1: fixed (3 tris)"
    roller = FixedSupport("R", FACE, fixed=(False, False, True))
    assert describe(roller) == "R: roller, Z fixed (3 tris)"
    moved = FixedSupport("D", FACE, fixed=(True, False, False), values=(0.001, 0.0, 0.0))
    assert describe(moved) == "D: X = 0.001 m (3 tris)"


def test_describe_loads():
    assert describe(ForceLoad("F", FACE, (0.0, 0.0, -1000.0))) == \
        "F: force (0, 0, -1000) N, |F| = 1000 N (3 tris)"
    assert describe(PressureLoad("P", FACE, 2.5e5)) == "P: pressure 2.5e+05 Pa (3 tris)"
    assert describe(GravityLoad()) == "gravity: gravity (0, 0, -9.81) m/s^2"
    nodes = ForceLoad("N", Selection(node_ids=np.array([1, 2])), (1.0, 0.0, 0.0))
    assert describe(nodes).endswith("(2 nodes)")
