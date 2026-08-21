import pytest

from utils.prioritization import (
    VictimFactors,
    compute_risk_score,
    priority_level,
    priority_color,
    compute_person_size,
    build_rescue_row,
)


def make(victim=0.5, water=0.5, det=0.5, flood=0.5, size=0.5):
    return VictimFactors(
        victim_probability=victim,
        water_overlap=water,
        detector_confidence=det,
        flood_probability=flood,
        person_size=size,
    )


# ── V2 formula verification ────────────────────────────────────────────────
# New weights: water=0.45, size=0.25, det=0.20, victim_prob=0.10
# is_victim floor: 35.0 pts, bonus: is_victim + water > 0.5 -> +10 pts

class TestComputeRiskScore:
    def test_all_zero(self):
        # All factors zero, not a victim → 0.0
        assert compute_risk_score(make(0, 0, 0, 0, 0)) == 0.0

    def test_all_one(self):
        # All factors maxed, not a victim → 100.0
        assert compute_risk_score(make(1, 1, 1, 1, 1)) == 100.0

    def test_weighted_sum_non_victim(self):
        # 0.45*0.4 + 0.25*0.9 + 0.20*0.8 + 0.10*0.6 = 0.625 → 62.5
        score = compute_risk_score(make(victim=0.6, water=0.4, det=0.8, flood=0.2, size=0.9))
        assert score == 62.5

    def test_rounding(self):
        # 0.10 * 0.33333 = 0.03333 → 3.3
        assert compute_risk_score(make(0.33333, 0, 0, 0, 0)) == 3.3

    def test_interaction_bonus_victim(self):
        # is_victim=True, water=0.6 > 0.5 → bonus fires
        f = make(victim=0.6, water=0.6, det=0.5, flood=0.5, size=0.5)
        # base: 0.45*0.6 + 0.25*0.5 + 0.20*0.5 + 0.10*0.6 = 0.555
        # + bonus 0.10 → 0.655 → 65.5
        assert compute_risk_score(f, is_victim=True) == 65.5

    def test_no_bonus_non_victim(self):
        # Same factors but is_victim=False → no bonus
        f = make(victim=0.6, water=0.6, det=0.5, flood=0.5, size=0.5)
        # base: 0.555 → 55.5 (no bonus)
        assert compute_risk_score(f, is_victim=False) == 55.5

    def test_bonus_water_below_threshold(self):
        # is_victim=True but water=0.4 not > 0.5 → no bonus
        f = make(victim=0.6, water=0.4, det=0.5, flood=0.5, size=0.5)
        # base: 0.45*0.4 + 0.25*0.5 + 0.20*0.5 + 0.10*0.6 = 0.465 → 46.5
        assert compute_risk_score(f, is_victim=True) == 46.5

    def test_victim_floor(self):
        # Confirmed victim with low factors → floor at 35.0
        f = make(victim=0.0, water=0.25, det=0.3, flood=0.5, size=0.01)
        # base: 0.45*0.25 + 0.25*0.01 + 0.20*0.3 + 0.10*0.0 = 0.175
        # floor: max(0.175, 0.35) = 0.35 → 35.0
        assert compute_risk_score(f, is_victim=True) == 35.0

    def test_victim_floor_not_applied_to_non_victim(self):
        # Same low factors but not a victim → no floor
        f = make(victim=0.0, water=0.25, det=0.3, flood=0.5, size=0.01)
        # base: 0.175 → 17.5 (no floor)
        assert compute_risk_score(f, is_victim=False) == 17.5

    def test_victim_floor_already_above(self):
        # Victim with already-high score → floor doesn't increase it
        f = make(victim=0.5, water=0.8, det=0.9, flood=0.5, size=0.3)
        # base: 0.45*0.8 + 0.25*0.3 + 0.20*0.9 + 0.10*0.5 = 0.665
        # bonus: water=0.8 > 0.5 → +0.10 → 0.765
        # floor: max(0.765, 0.35) = 0.765 → 76.5
        assert compute_risk_score(f, is_victim=True) == 76.5

    def test_clamped_at_100(self):
        f = make(victim=1.0, water=1.0, det=1.0, flood=1.0, size=1.0)
        # base: 1.0, bonus: is_victim=True, water=1.0 > 0.5 → +0.10 = 1.10
        # clamped to 1.0 → 100.0
        assert compute_risk_score(f, is_victim=True) == 100.0


# ── Priority level thresholds ───────────────────────────────────────────────

class TestPriorityLevel:
    @pytest.mark.parametrize("score,level", [
        (100, "CRITICAL"), (70, "CRITICAL"), (69.9, "HIGH"),
        (50, "HIGH"), (49.9, "MEDIUM"), (30, "MEDIUM"),
        (29.9, "LOW"), (0, "LOW"),
    ])
    def test_boundaries(self, score, level):
        assert priority_level(score) == level


class TestPriorityColor:
    def test_known_levels(self):
        assert priority_color("CRITICAL") == "#7c0000"
        assert priority_color("LOW") == "#16a34a"

    def test_unknown_falls_back(self):
        assert priority_color("NOPE") == "#6b7280"


class TestComputePersonSize:
    def test_full_image(self):
        assert compute_person_size((0, 0, 100, 100), 100, 100) == 1.0

    def test_half_area(self):
        assert compute_person_size((0, 0, 50, 100), 100, 100) == 0.5

    def test_clamped_over_image(self):
        assert compute_person_size((0, 0, 200, 200), 100, 100) == 1.0

    def test_zero_image_area(self):
        assert compute_person_size((0, 0, 10, 10), 0, 0) == 0.0


class TestBuildRescueRow:
    def test_structure(self):
        row = build_rescue_row(make(), victim_id=7)
        assert row["ID"] == 7
        assert "Risk Score" in row
        assert "Priority" in row
        assert isinstance(row["Risk Score"], float)

    def test_victim_flag_forwarded(self):
        row = build_rescue_row(make(water=0.5, size=0.5), victim_id=1, is_victim=True)
        # With is_victim=True + water=0.5 (not > 0.5) → no bonus, but floor applies
        assert row["Risk Score"] >= 35.0


# ── Required rescue-priority scenario tests ─────────────────────────────────

class TestRescuePriorityScenarios:
    """Five mandatory scenarios from the architectural review."""

    def test_case1_almost_submerged_gets_high(self):
        """Case 1: Almost submerged person — should be HIGH, not LOW."""
        f = make(victim=0.08, water=0.55, det=0.86, size=0.02)
        score = compute_risk_score(f, is_victim=True)
        # base: 0.45*0.55 + 0.25*0.02 + 0.20*0.86 + 0.10*0.08 = 0.4325
        # bonus: is_victim + water=0.55 > 0.5 → +0.10 → 0.5325 → 53.2
        assert score == 53.2
        assert priority_level(score) == "HIGH"

    def test_case2_shallow_water_gets_medium(self):
        """Case 2: Standing in shallow water — should be MEDIUM."""
        f = make(victim=0.10, water=0.25, det=0.80, size=0.05)
        score = compute_risk_score(f, is_victim=True)
        # base: 0.45*0.25 + 0.25*0.05 + 0.20*0.80 + 0.10*0.10 = 0.295
        # no bonus (water=0.25 not > 0.5)
        # floor: max(0.295, 0.35) = 0.35 → 35.0
        assert score == 35.0
        assert priority_level(score) == "MEDIUM"

    def test_case3_outside_water_gets_low(self):
        """Case 3: Person outside water — should be LOW."""
        f = make(victim=0.01, water=0.05, det=0.90, size=0.08)
        score = compute_risk_score(f, is_victim=False)
        # base: 0.45*0.05 + 0.25*0.08 + 0.20*0.90 + 0.10*0.01 = 0.2235
        # no bonus, no floor → 22.4
        assert score == 22.4
        assert priority_level(score) == "LOW"

    def test_case4_low_classifier_high_water_still_high(self):
        """Case 4: Classifier confidence low but water overlap high — still HIGH."""
        f = make(victim=0.05, water=0.70, det=0.85, size=0.03)
        score = compute_risk_score(f, is_victim=True)
        # base: 0.45*0.70 + 0.25*0.03 + 0.20*0.85 + 0.10*0.05 = 0.4975
        # bonus: is_victim + water=0.70 > 0.5 → +0.10 → 0.5975
        assert score == 59.8
        assert priority_level(score) == "HIGH"

    def test_case5_high_classifier_no_water_still_low(self):
        """Case 5: Classifier confidence high but no water — still LOW."""
        f = make(victim=0.95, water=0.02, det=0.90, size=0.05)
        score = compute_risk_score(f, is_victim=False)
        # base: 0.45*0.02 + 0.25*0.05 + 0.20*0.90 + 0.10*0.95 = 0.2965 → 29.6
        # no bonus, no floor
        assert score == 29.6
        assert priority_level(score) == "LOW"
