import pytest

from panodamage import pci


def test_rating_scale():
    assert pci.rating(100) == "Good" and pci.rating(86) == "Good"
    assert pci.rating(85.9) == "Satisfactory" and pci.rating(56) == "Fair"
    assert pci.rating(30.9) == "Very Poor" and pci.rating(5) == "Failed"


def test_deduct_values_match_lidar360():
    # deduct values written by LiDAR360 (LiMMP) for section 6_10_1: (distress, severity, density %, DV)
    for dist, sev, d, dv in [("alligator", "low", 3.2813, 20.80), ("alligator", "medium", 0.7795, 19.54),
                             ("alligator", "high", 0.614, 25.29), ("long_trans", "high", 3.5109, 37.05),
                             ("patching", "low", 0.8271, 1.69), ("pothole", "medium", 0.2094, 50.61)]:
        assert pci.deduct_value(dist, sev, d) == pytest.approx(dv, abs=1.5)


def test_one_deduct_value_is_subtracted_directly():
    assert pci.pci_from_deducts([19.54])[0] == pytest.approx(80.46)
    assert pci.pci_from_deducts([])[0] == 100.0


def test_cdv_iteration_reproduces_lidar360_unit():
    # LiMMP unit L2-U4: seven deduct values, PCI 30.86
    p, cdv, its = pci.pci_from_deducts([50.6115, 20.0868, 25.2904, 2.9268, 12.2560, 24.0432, 1.4273])
    assert p == pytest.approx(30.86, abs=1.5)
    assert its[-1][0] == 1 and len(its) >= 4


def test_more_damage_lowers_pci():
    a = pci.compute_pci({("long_trans", "low"): 5.0}, 255.0).pci
    b = pci.compute_pci({("long_trans", "low"): 20.0}, 255.0).pci
    c = pci.compute_pci({("long_trans", "high"): 20.0}, 255.0).pci
    assert 100 > a > b > c


def test_pothole_counts_per_square_foot():
    r = pci.compute_pci({("pothole", "low"): 1.0}, 255.0)
    assert r.deducts[0][3] == pytest.approx(100 / (255 * pci.FT2_PER_M2))


def test_condition_classes():
    assert [pci.condition_class(p) for p in (0, 39.9, 40, 64.9, 65, 79.9, 80, 100)] == [
        "More degraded", "More degraded", "Degraded", "Degraded", "Moderate", "Moderate", "Good", "Good"]
    assert pci.condition_colour(90) == "#1a9641" and pci.condition_colour(10) == "#d7191c"
