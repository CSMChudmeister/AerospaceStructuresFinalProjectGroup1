import pytest

from fesolver.materials import get_material, list_materials
from fesolver.materials.library import _load


def test_library_loads_and_converts_to_si():
    assert "Aluminum 6061-T6" in list_materials()
    al = get_material("Aluminum 6061-T6")
    assert al.youngs_modulus == pytest.approx(68.9e9)
    assert al.yield_strength == pytest.approx(276e6)


def test_unknown_material_message_lists_options():
    with pytest.raises(KeyError, match="Available"):
        get_material("unobtainium")


def test_library_size_and_names_unique():
    names = list_materials()
    assert len(names) >= 15
    assert len(names) == len(set(names))


def test_every_row_has_real_source_and_sane_values():
    for m in _load().values():
        assert m.source and "TODO" not in m.source, m.name
        assert m.category, m.name
        assert 1e9 < m.youngs_modulus < 500e9, m.name
        assert 1e2 < m.density < 2e4, m.name
        assert m.yield_strength is not None and m.ultimate_strength is not None, m.name
        assert m.yield_strength <= m.ultimate_strength, m.name


def test_category_filter():
    al = list_materials("Aluminum")
    assert al and all(get_material(n).category == "Aluminum" for n in al)


def test_steel_4130_matches_checked_datasheet():
    s = get_material("Steel AISI 4130 (normalized 870C)")
    assert (s.youngs_modulus, s.yield_strength, s.ultimate_strength) == (205e9, 435e6, 670e6)
