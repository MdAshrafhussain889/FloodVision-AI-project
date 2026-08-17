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


class TestComputeRiskScore:
    def test_all_zero(self):
        assert compute_risk_score(make(0, 0, 0, 0, 0)) == 0.0

    def test_all_one(self):
        assert compute_risk_score(make(1, 1, 1, 1, 1)) == 100.0

    def test_weighted_sum(self):
        # 0.35*0.6 + 0.30*0.4 + 0.10*0.8 + 0.25*0.9 = 0.635 -> 63.5
        score = compute_risk_score(make(victim=0.6, water=0.4, det=0.8, flood=0.2, size=0.9))
        assert score == 63.5

    def test_rounding(self):
        assert compute_risk_score(make(0.33333, 0, 0, 0, 0)) == 11.7

    def test_interaction_bonus(self):
        # victim > 0.5 AND water > 0.5 -> +10 pts bonus
        f = make(victim=0.6, water=0.6, det=0.5, flood=0.5, size=0.5)
        # base: 0.35*0.6 + 0.30*0.6 + 0.10*0.5 + 0.25*0.5 = 0.565 -> 56.5
        # + bonus 10 -> 66.5
        assert compute_risk_score(f) == 66.5

    def test_no_bonus_below_threshold(self):
        # victim = 0.5 is NOT > 0.5 -> no bonus
        f = make(victim=0.5, water=0.6, det=0.5, flood=0.5, size=0.5)
        # base: 0.35*0.5 + 0.30*0.6 + 0.10*0.5 + 0.25*0.5 = 0.53 -> 53.0
        assert compute_risk_score(f) == 53.0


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
