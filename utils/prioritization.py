"""FloodVision AI — Rescue Risk Scoring Engine.
Single source of truth for victim classification and priority assignment.

Weight rationale (redesigned):
  - victim_probability (0.35): most rescue-relevant — is the person in distress?
  - water_overlap (0.30): directly measures submersion danger
  - person_size (0.25): proxy for proximity — closer people are reached faster
  - detector_confidence (0.10): weak signal, technical meta-score only
  - flood_probability removed: redundant — all detections already passed the
    flood gate (flood_prob >= 0.50), so this factor provides <7 pts of
    discriminating power and wastes 15% of the scoring budget.
"""
from dataclasses import dataclass
from typing import Optional


# Risk score weights (sum = 1.0)
VICTIM_PROB_WEIGHT = 0.35
WATER_OVERLAP_WEIGHT = 0.30
PERSON_SIZE_WEIGHT = 0.25
DETECTOR_CONFIDENCE_WEIGHT = 0.10

# Interaction bonus: +10 pts when both victim probability and water overlap
# exceed 0.5. Captures the "deeply submerged victim" edge case that linear
# scoring underestimates.
INTERACTION_BONUS = 10.0
INTERACTION_VICTIM_THRESHOLD = 0.5
INTERACTION_WATER_THRESHOLD = 0.5

# Priority thresholds — widened MEDIUM band, lowered CRITICAL floor so it is
# actually reachable by the composite score (max linear ~85 without bonus).
CRITICAL_THRESHOLD = 70
HIGH_THRESHOLD = 50
MEDIUM_THRESHOLD = 30


@dataclass
class VictimFactors:
    victim_probability: float    # 0-1, from victim classifier
    water_overlap: float         # 0-1, ratio of water pixels in bbox
    detector_confidence: float   # 0-1, from YOLO
    flood_probability: float     # 0-1, from flood classifier (unused in scoring)
    person_size: float           # 0-1, normalized bbox area relative to image


def compute_risk_score(factors: VictimFactors) -> float:
    score = (
        VICTIM_PROB_WEIGHT * factors.victim_probability
        + WATER_OVERLAP_WEIGHT * factors.water_overlap
        + PERSON_SIZE_WEIGHT * factors.person_size
        + DETECTOR_CONFIDENCE_WEIGHT * factors.detector_confidence
    )
    # Interaction bonus for high-risk combinations
    if (factors.victim_probability > INTERACTION_VICTIM_THRESHOLD
            and factors.water_overlap > INTERACTION_WATER_THRESHOLD):
        score += INTERACTION_BONUS / 100  # convert pts to factor (10 pts / 100)
    return round(min(score, 1.0) * 100, 1)  # clamp at 100


def priority_level(score: float) -> str:
    if score >= CRITICAL_THRESHOLD:
        return "CRITICAL"
    elif score >= HIGH_THRESHOLD:
        return "HIGH"
    elif score >= MEDIUM_THRESHOLD:
        return "MEDIUM"
    return "LOW"


def priority_color(level: str) -> str:
    return {
        "CRITICAL": "#7c0000",
        "HIGH": "#dc2626",
        "MEDIUM": "#f59e0b",
        "LOW": "#16a34a",
    }.get(level, "#6b7280")


def compute_person_size(bbox, image_width: int, image_height: int) -> float:
    x1, y1, x2, y2 = bbox
    bbox_area = (x2 - x1) * (y2 - y1)
    image_area = image_width * image_height
    return min(bbox_area / image_area, 1.0) if image_area > 0 else 0.0


def build_rescue_row(factors: VictimFactors, victim_id: int) -> dict:
    score = compute_risk_score(factors)
    level = priority_level(score)
    return {
        "ID": victim_id,
        "Risk Score": score,
        "Priority": level,
        "Color": priority_color(level),
        "Victim Probability": f"{factors.victim_probability:.1%}",
        "Water Overlap": f"{factors.water_overlap:.1%}",
        "Detector Confidence": f"{factors.detector_confidence:.1%}",
        "Flood Probability": f"{factors.flood_probability:.1%}",
        "Person Size": f"{factors.person_size:.1%}",
    }
