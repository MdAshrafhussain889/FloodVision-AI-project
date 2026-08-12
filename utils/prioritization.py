"""FloodVision AI — Rescue Risk Scoring Engine.
Single source of truth for victim classification and priority assignment.
"""
from dataclasses import dataclass
from typing import Optional


# Risk score weights
VICTIM_PROB_WEIGHT = 0.30
WATER_OVERLAP_WEIGHT = 0.25
DETECTOR_CONFIDENCE_WEIGHT = 0.20
FLOOD_PROB_WEIGHT = 0.15
PERSON_SIZE_WEIGHT = 0.10

# Priority thresholds
CRITICAL_THRESHOLD = 80
HIGH_THRESHOLD = 60
MEDIUM_THRESHOLD = 40


@dataclass
class VictimFactors:
    victim_probability: float    # 0-1, from victim classifier
    water_overlap: float         # 0-1, ratio of water pixels in bbox
    detector_confidence: float   # 0-1, from YOLO
    flood_probability: float     # 0-1, from flood classifier
    person_size: float           # 0-1, normalized bbox area relative to image


def compute_risk_score(factors: VictimFactors) -> float:
    score = (
        VICTIM_PROB_WEIGHT * factors.victim_probability
        + WATER_OVERLAP_WEIGHT * factors.water_overlap
        + DETECTOR_CONFIDENCE_WEIGHT * factors.detector_confidence
        + FLOOD_PROB_WEIGHT * factors.flood_probability
        + PERSON_SIZE_WEIGHT * factors.person_size
    )
    return round(score * 100, 1)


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
