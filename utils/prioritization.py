"""FloodVision AI — Rescue Risk Scoring Engine.
Single source of truth for victim classification and priority assignment.

Weight rationale (v2 — rescue-priority redesign):
  - water_overlap (0.45): dominant — direct, measurable submersion danger.
    Computed on a dilated bounding box to capture surrounding water.
  - person_size (0.25): proximity proxy — closer people are reached faster.
  - detector_confidence (0.20): detection reliability signal.
  - victim_probability (0.10): auxiliary only — ResNet classifier bonus.
    Never overrides the water-based victim determination.

Key design decisions:
  - The rule-based is_victim flag (water_overlap >= 0.20) is the primary
    rescue signal.  A confirmed victim always receives a minimum score floor
    so they are never incorrectly ranked LOW.
  - The interaction bonus fires when is_victim AND water_overlap > 0.5,
    NOT when the classifier exceeds a threshold.  The classifier should
    never gate the bonus for a confirmed victim.
"""
from dataclasses import dataclass


# Risk score weights (sum = 1.0)
WATER_OVERLAP_WEIGHT = 0.45
PERSON_SIZE_WEIGHT = 0.25
DETECTOR_CONFIDENCE_WEIGHT = 0.20
VICTIM_PROB_WEIGHT = 0.10

# Interaction bonus: +10 pts when the person is a confirmed victim AND water
# overlap exceeds 0.5.  This rewards deeply submerged victims that the linear
# formula alone would underestimate.
INTERACTION_BONUS = 10.0
INTERACTION_WATER_THRESHOLD = 0.5

# Victim floor: confirmed victims always score at least this value.
# Ensures is_victim=True persons are never classified as LOW priority.
VICTIM_MIN_SCORE = 35.0

# Priority thresholds
CRITICAL_THRESHOLD = 70
HIGH_THRESHOLD = 50
MEDIUM_THRESHOLD = 30


@dataclass
class VictimFactors:
    victim_probability: float    # 0-1, from victim classifier (auxiliary)
    water_overlap: float         # 0-1, ratio of water pixels in dilated bbox
    detector_confidence: float   # 0-1, from YOLO
    flood_probability: float     # 0-1, from flood classifier (unused in scoring)
    person_size: float           # 0-1, normalized bbox area relative to image


def compute_risk_score(factors: VictimFactors, is_victim: bool = False) -> float:
    score = (
        WATER_OVERLAP_WEIGHT * factors.water_overlap
        + PERSON_SIZE_WEIGHT * factors.person_size
        + DETECTOR_CONFIDENCE_WEIGHT * factors.detector_confidence
        + VICTIM_PROB_WEIGHT * factors.victim_probability
    )
    # Interaction bonus: confirmed victim with high water overlap
    if is_victim and factors.water_overlap > INTERACTION_WATER_THRESHOLD:
        score += INTERACTION_BONUS / 100  # +10 pts
    # Victim floor: confirmed victims always score at least VICTIM_MIN_SCORE
    if is_victim:
        score = max(score, VICTIM_MIN_SCORE / 100)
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


def build_rescue_row(factors: VictimFactors, victim_id: int, is_victim: bool = False) -> dict:
    score = compute_risk_score(factors, is_victim=is_victim)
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
