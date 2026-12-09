import pytest

from cellsort.grading import grade, soh_to_grade


@pytest.mark.parametrize("soh,expected", [(95, "A"), (80.0, "A"), (79.99, "B"), (70.0, "B"), (69.99, "C"), (30, "C")])
def test_soh_boundaries(soh, expected):
    assert soh_to_grade(soh) == expected


def test_healthy_cell_is_reuse():
    r = grade(88.0)
    assert r.grade == "A" and not r.safety_flag and r.route.startswith("Reuse")


def test_swollen_overrides_good_soh():
    r = grade(95.0, swollen=True)
    assert r.grade == "C" and r.safety_flag


def test_hot_cell_flagged():
    r = grade(90.0, max_temp_c=50.0)
    assert r.safety_flag and "temperature" in r.reasons[0]


def test_low_voltage_flagged():
    r = grade(90.0, min_voltage_v=2.2)
    assert r.safety_flag and "voltage" in r.reasons[0]


def test_safe_values_not_flagged():
    r = grade(75.0, max_temp_c=30.0, min_voltage_v=3.9)
    assert r.grade == "B" and not r.safety_flag


def test_borderline_near_80():
    assert grade(81.0, uncertainty=6.5).borderline
    assert not grade(90.0, uncertainty=6.5).borderline
