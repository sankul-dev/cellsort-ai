"""Quick-test features: what you can measure in the first ~2 minutes of putting a load on a cell."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import LOAD_CURRENT_THRESHOLD_A, QUICK_WINDOW_S


def _value_at(t: np.ndarray, y: np.ndarray, at: float) -> float:
    return float(np.interp(at, t, y))


def quick_features(cycle: pd.DataFrame, window_s: float = QUICK_WINDOW_S) -> dict | None:
    """Features from one discharge test, using only the first `window_s` seconds after the load turns on.

    `cycle` has the NASA columns Voltage_measured, Current_measured, Temperature_measured, Time.
    Returns None if the load never starts or the window is not fully covered.
    """
    t = cycle["Time"].to_numpy(dtype=float)
    v = cycle["Voltage_measured"].to_numpy(dtype=float)
    i = cycle["Current_measured"].to_numpy(dtype=float)
    temp = cycle["Temperature_measured"].to_numpy(dtype=float)

    on = np.flatnonzero(np.abs(i) > LOAD_CURRENT_THRESHOLD_A)
    if on.size == 0:
        return None
    k = on[0]
    t0 = t[k]
    if t[-1] - t0 < window_s:
        return None

    v_rest = float(v[k - 1]) if k > 0 else float(v[0])
    rel = t - t0
    win = (rel >= 0) & (rel <= window_s)
    load_current = float(np.abs(i[win]).mean())

    v_10 = _value_at(rel, v, 10.0)
    v_60 = _value_at(rel, v, 60.0)
    v_120 = _value_at(rel, v, window_s)
    # Instant drop on load / current = a DC resistance estimate (Ohm's law).
    r_dc = (v_rest - v_10) / load_current if load_current > 0 else np.nan

    temp_start = float(temp[k])
    temp_rise = _value_at(rel, temp, window_s) - temp_start

    return {
        "load_current": load_current,
        "v_rest": v_rest,
        "r_dc": float(r_dc),
        "v_10": v_10,
        "v_60": v_60,
        "v_120": v_120,
        "sag_10_120": v_10 - v_120,
        "temp_start": temp_start,
        "temp_rise_120": float(temp_rise),
    }


def features_from_readings(
    *,
    ambient_temp: float,
    load_current: float,
    v_rest: float,
    v_10: float,
    v_60: float,
    v_120: float,
    temp_start: float,
    temp_120: float,
    re: float,
    rct: float,
) -> dict:
    """Same features as training, built from numbers a person types into the app."""
    if load_current <= 0:
        raise ValueError("load_current must be positive (amps drawn by the load)")
    return {
        "ambient_temp": ambient_temp,
        "load_current": load_current,
        "v_rest": v_rest,
        "r_dc": (v_rest - v_10) / load_current,
        "v_10": v_10,
        "v_60": v_60,
        "v_120": v_120,
        "sag_10_120": v_10 - v_120,
        "temp_start": temp_start,
        "temp_rise_120": temp_120 - temp_start,
        "re": re,
        "rct": rct,
    }
