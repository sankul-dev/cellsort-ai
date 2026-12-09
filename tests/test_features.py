import numpy as np
import pandas as pd
import pytest

from cellsort.config import FEATURES
from cellsort.features import features_from_readings, quick_features


def synthetic_cycle(r_internal=0.15, current=2.0, v0=4.2, fade=0.0008):
    t = np.arange(0, 600, 2.0)
    on = t >= 20
    i = np.where(on, -current, 0.0)
    v = np.where(on, v0 - r_internal * current - fade * (t - 20), v0)
    temp = np.where(on, 24 + 0.01 * (t - 20), 24.0)
    return pd.DataFrame({"Time": t, "Voltage_measured": v, "Current_measured": i, "Temperature_measured": temp})


def test_quick_features_recovers_resistance():
    f = quick_features(synthetic_cycle(r_internal=0.15))
    # 10 s of fade adds 0.008 V / 2 A = 0.004 ohm on top of the true 0.15 ohm
    assert f["r_dc"] == pytest.approx(0.154, abs=1e-3)
    assert f["load_current"] == pytest.approx(2.0)
    assert f["sag_10_120"] == pytest.approx(0.0008 * 110, abs=1e-6)
    assert f["temp_rise_120"] == pytest.approx(1.2, abs=1e-6)


def test_quick_features_no_load_returns_none():
    c = synthetic_cycle(); c["Current_measured"] = 0.0
    assert quick_features(c) is None


def test_quick_features_short_window_returns_none():
    assert quick_features(synthetic_cycle().iloc[:30]) is None


def test_app_features_match_training_columns():
    f = features_from_readings(ambient_temp=24, load_current=2, v_rest=4.2, v_10=3.9, v_60=3.85, v_120=3.8,
                               temp_start=24, temp_120=25.5, re=0.05, rct=0.08)
    assert set(f) == set(FEATURES)
    assert f["r_dc"] == pytest.approx(0.15)


def test_app_features_reject_zero_current():
    with pytest.raises(ValueError):
        features_from_readings(ambient_temp=24, load_current=0, v_rest=4.2, v_10=3.9, v_60=3.85, v_120=3.8,
                               temp_start=24, temp_120=25.5, re=0.05, rct=0.08)


def test_complex_resistance_strings_are_parsed():
    from cellsort.data import _to_real
    assert _to_real("(0.056+0.001j)") == pytest.approx(0.056)
    assert _to_real("0.07") == pytest.approx(0.07)
    assert np.isnan(_to_real("not a number"))


def test_missing_raw_data_gives_helpful_message(tmp_path):
    from cellsort.build_dataset import check_raw_data
    with pytest.raises(SystemExit) as e:
        check_raw_data(tmp_path)
    assert "download_data.py" in str(e.value)
