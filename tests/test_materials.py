import pytest

from fesolver.materials import get_material, list_materials


def test_library_loads_and_converts_to_si():
    assert "Aluminum 6061-T6" in list_materials()
    al = get_material("Aluminum 6061-T6")
    assert al.youngs_modulus == pytest.approx(68.9e9)
    assert al.yield_strength == pytest.approx(276e6)


def test_unknown_material_message_lists_options():
    with pytest.raises(KeyError, match="Available"):
        get_material("unobtainium")
