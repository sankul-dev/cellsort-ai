"""Turn an SoH estimate and safety checks into a grade and a route."""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import GRADE_A_MIN, GRADE_B_MIN, MAX_SAFE_TEMP_C, MIN_SAFE_VOLTAGE_V

ROUTES = {"A": "Reuse (second life, e.g. energy storage)",
          "B": "Repurpose (lighter-duty use after checks)",
          "C": "Recycle (metal recovery)"}


def soh_to_grade(soh: float) -> str:
    """Grade from SoH alone: A >= 80, 70 <= B < 80, C < 70."""
    if soh >= GRADE_A_MIN:
        return "A"
    if soh >= GRADE_B_MIN:
        return "B"
    return "C"


@dataclass
class GradeResult:
    grade: str
    route: str
    soh: float
    safety_flag: bool
    reasons: list[str] = field(default_factory=list)
    borderline: bool = False

    def as_dict(self) -> dict:
        return {"grade": self.grade, "route": self.route, "soh": round(self.soh, 1),
                "safety_flag": self.safety_flag, "borderline": self.borderline,
                "reasons": "; ".join(self.reasons)}


def grade(soh: float, *, swollen: bool = False, max_temp_c: float | None = None,
          min_voltage_v: float | None = None, uncertainty: float = 0.0) -> GradeResult:
    """Apply safety rules first, then SoH thresholds.

    uncertainty: the model's typical error (e.g. its MAE). If the SoH is within this
    distance of a grade boundary, the result is marked borderline (re-test advised).
    """
    reasons = []
    if swollen:
        reasons.append("swollen or damaged casing")
    if max_temp_c is not None and max_temp_c > MAX_SAFE_TEMP_C:
        reasons.append(f"temperature {max_temp_c:.1f} °C above {MAX_SAFE_TEMP_C:.0f} °C")
    if min_voltage_v is not None and min_voltage_v < MIN_SAFE_VOLTAGE_V:
        reasons.append(f"voltage {min_voltage_v:.2f} V below {MIN_SAFE_VOLTAGE_V} V")

    if reasons:
        return GradeResult("C", "Hold for expert handling, then recycle", soh, True, reasons)

    g = soh_to_grade(soh)
    borderline = uncertainty > 0 and any(abs(soh - b) < uncertainty for b in (GRADE_A_MIN, GRADE_B_MIN))
    why = [f"estimated SoH {soh:.1f} %"]
    if borderline:
        why.append(f"within ±{uncertainty:.1f} % of a grade boundary: confirm with a full capacity test")
    return GradeResult(g, ROUTES[g], soh, False, why, borderline)
