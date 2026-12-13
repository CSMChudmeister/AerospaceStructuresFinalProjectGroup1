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
    assert len(names) >= 40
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


# Young's modulus range per category, Pa (spec/SPEC-materials.md acceptance)
E_RANGE = {
    "Aluminum": (65e9, 80e9), "Titanium": (95e9, 125e9), "Steel": (180e9, 215e9),
    "Stainless Steel": (185e9, 205e9), "Nickel Alloy": (190e9, 220e9),
    "Magnesium": (40e9, 50e9), "Copper": (90e9, 135e9), "Plastic": (1e9, 10e9),
}


def test_modulus_is_sane_for_its_category():
    for m in _load().values():
        lo, hi = E_RANGE[m.category]          # a new category needs a range here
        assert lo < m.youngs_modulus < hi, m.name


def test_every_category_in_the_spec_is_covered():
    assert {m.category for m in _load().values()} == set(E_RANGE)


KSI, LB_IN3 = 6.894757e6, 27679.905           # to Pa, to kg/m^3


# read by hand from the MIL-HDBK-5J tables: E and G (10^3 ksi), Fty and Ftu (ksi), lb/in^3
@pytest.mark.parametrize(("name", "e", "g", "fty", "ftu", "density", "table"), [
    ("Aluminum 7050-T7451 (plate)", 10.3, 3.9, 64, 74, 0.102, "3.7.4.0(b1)"),
    ("Aluminum 5083-H321", 10.2, 3.85, 28, 44, 0.096, "3.5.2.0(b)"),
    ("Titanium Ti-8Al-1Mo-1V (annealed)", 17.5, 6.7, 135, 145, 0.158, "5.3.2.0(b1)"),
    ("Steel 300M (Q&T, 280 ksi)", 29.0, 11.0, 230, 280, 0.283, "2.3.1.0(f1)"),
    ("Stainless Steel 17-4PH (H900)", 28.5, 11.2, 170, 190, 0.282, "2.6.9.0(e)"),
    ("Inconel 625 (annealed)", 29.8, 11.8, 56, 119, 0.305, "6.3.3.0(b)"),
    ("Magnesium ZK60A-T5 (extrusion)", 6.5, 2.4, 36, 45, 0.0659, "4.2.3.0(c)"),
    ("Copper Beryllium C17200 (TF00)", 18.5, 7.3, 140, 165, 0.298, "7.3.2.0(d)"),
])
def test_rows_match_handbook(name, e, g, fty, ftu, density, table):
    m = get_material(name)
    assert f"MIL-HDBK-5J Table {table}" in m.source
    assert m.youngs_modulus == pytest.approx(e * 1e3 * KSI, rel=2e-3)      # rounding in the JSON
    assert m.yield_strength == pytest.approx(fty * KSI, rel=1e-2)
    assert m.ultimate_strength == pytest.approx(ftu * KSI, rel=1e-2)
    assert m.density == pytest.approx(density * LB_IN3, rel=5e-3)
    # independent check on nu: isotropy needs G = E / (2 (1 + nu)); handbook rounding allows 5 %
    assert m.youngs_modulus / (2 * (1 + m.poissons_ratio)) == pytest.approx(g * 1e3 * KSI, rel=0.05)
