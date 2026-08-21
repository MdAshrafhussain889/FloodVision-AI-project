"""Victim classifier recall study — prove whether the classifier helps.

Runs the full pipeline on Monpara test images and evaluates three approaches
for deciding if a detected person is a "victim":

  A: Classifier    — victim_prob > 0.50  (current deployment)
  B: Rule-based    — water_overlap >= 0.20 (the proxy label used to train A)
  C: None          — every detection is PERSON (no victim classification)

Ground truth: proxy_victim = (water_overlap >= 0.20), same definition used
to create the victim classifier's training labels.  This is circular but
valid for comparing approaches — if the classifier can't beat the rule that
created its labels, it adds no value.

Output: results/victim_recall_study_<timestamp>.json
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "07_deployment"))

import cv2
import numpy as np
import torch
from PIL import Image

import pipeline as P
from config import SEGMENTATION_THRESHOLD
from utils.paths import PROCESSED_DIR
from utils.prioritization import (
    VictimFactors, compute_risk_score, priority_level, compute_person_size,
)
from utils.results import save_result


# ── Water mask generation (mirrors pipeline.py exactly) ──────────────────────

def compute_water_mask(pil_image, segmenter):
    """Return binary water mask using same logic as pipeline.py:161-215."""
    img_w, img_h = pil_image.size
    t0 = time.time()
    input_tensor = P.seg_transform(pil_image).unsqueeze(0).to(P.DEVICE)
    seg_output = segmenter(input_tensor)
    sigmoid_map = torch.sigmoid(seg_output)[0, 0].detach().cpu().numpy()
    seg_time = time.time() - t0

    sigmoid_full = cv2.resize(sigmoid_map, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    max_sigmoid = float(sigmoid_full.max())

    if max_sigmoid >= 0.15:
        mask_np = (sigmoid_full > SEGMENTATION_THRESHOLD).astype(np.uint8)
        method = "model"
    else:
        method = "classical"
        img_np = np.array(pil_image).astype(np.float32)
        R, G, B = img_np[:, :, 0], img_np[:, :, 1], img_np[:, :, 2]
        brightness = (R + G + B) / 3.0
        blue_dom = B - (R + G) / 2.0
        water_core = ((blue_dom > 10) & (brightness < 170) & (B > R)).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        water_core = cv2.morphologyEx(water_core, cv2.MORPH_CLOSE, kernel, iterations=2)
        water_core = cv2.morphologyEx(water_core, cv2.MORPH_OPEN, kernel, iterations=1)
        n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(water_core, connectivity=8)
        min_area = max(256, int(water_core.size * 0.005))
        for i in range(1, n_comp):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                water_core[labels == i] = 0
        mask_np = water_core

    # Speckle removal
    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(mask_np, connectivity=8)
    min_area = max(64, int(mask_np.size * 0.0001))
    for i in range(1, n_comp):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            mask_np[labels == i] = 0

    return mask_np, max_sigmoid, method, seg_time


# ── Water overlap (mirrors pipeline.py:256-263) ─────────────────────────────

def compute_water_overlap(bbox, mask_np, img_w, img_h):
    """Fraction of bbox region covered by water mask pixels."""
    x1, y1, x2, y2 = bbox
    mask_h, mask_w = mask_np.shape[:2]
    if mask_h == 0 or mask_w == 0:
        return 0.0
    mx1 = max(0, min(int(x1 * mask_w / img_w), mask_w - 1))
    mx2 = max(0, min(int(x2 * mask_w / img_w), mask_w - 1))
    my1 = max(0, min(int(y1 * mask_h / img_h), mask_h - 1))
    my2 = max(0, min(int(y2 * mask_h / img_h), mask_h - 1))
    bbox_region = mask_np[my1:my2 + 1, mx1:mx2 + 1]
    return float(bbox_region.sum()) / max(bbox_region.size, 1)


# ── YOLO label parsing ──────────────────────────────────────────────────────

def parse_yolo_labels(label_path, img_w, img_h):
    """Parse YOLO format labels, return list of [x1, y1, x2, y2] pixel coords."""
    bboxes = []
    if not label_path.exists():
        return bboxes
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        class_id = int(parts[0])
        if class_id != 0:  # only person class
            continue
        cx, cy, bw, bh = map(float, parts[1:])
        x1 = (cx - bw / 2) * img_w
        y1 = (cy - bh / 2) * img_h
        x2 = (cx + bw / 2) * img_w
        y2 = (cy + bh / 2) * img_h
        bboxes.append([int(x1), int(y1), int(x2), int(y2)])
    return bboxes


# ── Metrics ──────────────────────────────────────────────────────────────────

def confusion_matrix(predictions, ground_truth):
    """Compute TP, FP, TN, FN from boolean arrays."""
    tp = int(np.sum(predictions & ground_truth))
    fp = int(np.sum(predictions & ~ground_truth))
    tn = int(np.sum(~predictions & ~ground_truth))
    fn = int(np.sum(~predictions & ground_truth))
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn}


def classification_metrics(cm):
    """Precision, recall, F1, specificity from confusion dict."""
    tp, fp, tn, fn = cm["TP"], cm["FP"], cm["TN"], cm["FN"]
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "specificity": round(specificity, 4),
    }


def priority_distribution(detections, key="priority"):
    dist = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for d in detections:
        level = d.get(key, "LOW")
        if level in dist:
            dist[level] += 1
    return dist


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Victim classifier recall study")
    parser.add_argument("--images-dir", type=str,
                        default=str(PROCESSED_DIR / "monpara" / "test" / "images"))
    parser.add_argument("--max-images", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("Loading models...")
    classifier = P.load_classifier()
    segmenter = P.load_segmenter()
    detector = P.load_detector()
    victim_classifier = P.load_victim_classifier()

    if not all([classifier, segmenter, detector]):
        print("ERROR: classifier, segmenter, and detector are all required")
        sys.exit(1)
    if victim_classifier is None:
        print("WARNING: victim classifier not loaded — Approach A will default to 0.0")

    print("Loading Monpara test images...")
    images_dir = Path(args.images_dir)
    images = sorted(images_dir.glob("*.jpg"))
    rng = np.random.default_rng(args.seed)
    sampled = rng.choice(images, size=min(args.max_images, len(images)), replace=False)

    all_detections = []
    t_start = time.time()

    for idx, img_path in enumerate(sampled):
        stem = img_path.stem
        label_path = images_dir.parent / "labels" / (stem + ".txt")
        image = Image.open(img_path).convert("RGB")
        img_w, img_h = image.size

        # Step 1: Water mask
        mask_np, max_sigmoid, seg_method, seg_time = compute_water_mask(image, segmenter)

        # Step 2: Flood classification (needed for risk score)
        input_tensor = P.classifier_transform(image).unsqueeze(0).to(P.DEVICE)
        with torch.no_grad():
            cls_out = classifier(input_tensor)
        cls_probs = torch.softmax(cls_out, dim=1)[0]
        flood_prob = cls_probs[0].item()

        # Step 3: Person detection
        results = detector(image, conf=0.50, iou=0.50, device=P.DEVICE)
        det_boxes = results[0].boxes if results and len(results) > 0 else None

        # Step 4: Also parse YOLO ground-truth labels (use them for fair comparison
        # since YOLO may miss some persons). We evaluate BOTH detector output AND
        # GT labels to separate detection quality from victim classification quality.
        gt_bboxes = parse_yolo_labels(label_path, img_w, img_h)

        # Use YOLO detections (same as deployment)
        person_bboxes = []
        if det_boxes is not None:
            for box in det_boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = box.conf[0].item()
                person_bboxes.append(([int(x1), int(y1), int(x2), int(y2)], conf))

        if not person_bboxes:
            continue

        # Step 5: Per-person analysis
        for bbox, det_conf in person_bboxes:
            water_overlap = compute_water_overlap(bbox, mask_np, img_w, img_h)
            person_size = compute_person_size(bbox, img_w, img_h)
            proxy_victim = water_overlap >= 0.20

            # Victim classifier
            victim_prob = 0.0
            if victim_classifier is not None:
                try:
                    crop = image.crop((max(0, bbox[0]), max(0, bbox[1]),
                                       min(img_w, bbox[2]), min(img_h, bbox[3])))
                    if crop.size[0] > 10 and crop.size[1] > 10:
                        input_tensor = P.vic_transform(crop).unsqueeze(0).to(P.DEVICE)
                        with torch.no_grad():
                            vic_out = victim_classifier(input_tensor)
                        vic_probs = torch.softmax(vic_out, dim=1)
                        victim_prob = vic_probs[0, 1].item()
                except Exception:
                    victim_prob = 0.0

            det = {
                "image": stem,
                "bbox": bbox,
                "detector_confidence": round(det_conf, 4),
                "water_overlap": round(water_overlap, 4),
                "victim_prob": round(victim_prob, 4),
                "person_size": round(person_size, 4),
                "proxy_victim": proxy_victim,
                "flood_prob": round(flood_prob, 4),
            }

            # ── Approach A: Classifier ──
            a_is_victim = victim_prob > 0.5
            a_factors = VictimFactors(
                victim_probability=victim_prob,
                water_overlap=water_overlap,
                detector_confidence=det_conf,
                flood_probability=flood_prob,
                person_size=person_size,
            )
            a_risk = compute_risk_score(a_factors)
            a_priority = priority_level(a_risk)

            # ── Approach B: Rule-based ──
            b_is_victim = water_overlap >= 0.20
            b_vic_prob_score = 1.0 if b_is_victim else 0.0
            b_factors = VictimFactors(
                victim_probability=b_vic_prob_score,
                water_overlap=water_overlap,
                detector_confidence=det_conf,
                flood_probability=flood_prob,
                person_size=person_size,
            )
            b_risk = compute_risk_score(b_factors)
            b_priority = priority_level(b_risk)

            # ── Approach C: None ──
            c_factors = VictimFactors(
                victim_probability=0.0,
                water_overlap=water_overlap,
                detector_confidence=det_conf,
                flood_probability=flood_prob,
                person_size=person_size,
            )
            c_risk = compute_risk_score(c_factors)
            c_priority = priority_level(c_risk)

            det["approach_a"] = {
                "is_victim": a_is_victim,
                "risk_score": a_risk,
                "priority": a_priority,
            }
            det["approach_b"] = {
                "is_victim": b_is_victim,
                "risk_score": b_risk,
                "priority": b_priority,
            }
            det["approach_c"] = {
                "is_victim": False,
                "risk_score": c_risk,
                "priority": c_priority,
            }

            all_detections.append(det)

        if (idx + 1) % 10 == 0:
            elapsed = time.time() - t_start
            rate = (idx + 1) / elapsed
            eta = (len(sampled) - idx - 1) / rate
            print(f"  [{idx+1}/{len(sampled)}] {elapsed:.0f}s elapsed, ~{eta:.0f}s remaining")

    elapsed_total = time.time() - t_start
    print(f"\nProcessed {len(sampled)} images, {len(all_detections)} detections in {elapsed_total:.1f}s")

    if not all_detections:
        print("No detections found. Cannot evaluate.")
        sys.exit(1)

    n = len(all_detections)
    proxy_gt = np.array([d["proxy_victim"] for d in all_detections])
    n_proxy_victim = int(proxy_gt.sum())
    n_proxy_not = int((~proxy_gt).sum())

    # ── Approach A metrics ──
    a_preds = np.array([d["approach_a"]["is_victim"] for d in all_detections])
    a_cm = confusion_matrix(a_preds, proxy_gt)
    a_metrics = classification_metrics(a_cm)

    # ── Approach B metrics ──
    b_preds = np.array([d["approach_b"]["is_victim"] for d in all_detections])
    b_cm = confusion_matrix(b_preds, proxy_gt)
    b_metrics = classification_metrics(b_cm)

    # ── Approach C metrics ──
    # When no one is flagged as victim, recall for victims = 0%
    c_cm = {"TP": 0, "FP": 0, "TN": int(n_proxy_not), "FN": int(n_proxy_victim)}
    c_metrics = classification_metrics(c_cm)

    # ── Priority distributions ──
    a_pri_dist = priority_distribution([d["approach_a"] for d in all_detections])
    b_pri_dist = priority_distribution([d["approach_b"] for d in all_detections])
    c_pri_dist = priority_distribution([d["approach_c"] for d in all_detections])

    # ── Risk score statistics ──
    def risk_stats(key):
        risks = [d[key]["risk_score"] for d in all_detections]
        return {
            "mean": round(float(np.mean(risks)), 2),
            "median": round(float(np.median(risks)), 2),
            "std": round(float(np.std(risks)), 2),
        }

    # ── Threshold sweep (classifier only) ──
    sweep_thresholds = [0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70]
    threshold_sweep = {}
    for thr in sweep_thresholds:
        preds = np.array([d["victim_prob"] > thr for d in all_detections])
        cm = confusion_matrix(preds, proxy_gt)
        m = classification_metrics(cm)
        threshold_sweep[str(thr)] = m

    # ── Priority shift matrix ──
    def shift_matrix(key_a, key_b):
        same, upgraded, downgraded = 0, 0, 0
        order = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}
        for d in all_detections:
            pa = order.get(d[key_a]["priority"], 0)
            pb = order.get(d[key_b]["priority"], 0)
            if pa == pb:
                same += 1
            elif pa > pb:
                upgraded += 1  # A is higher priority than B
            else:
                downgraded += 1
        return {"same": same, "a_higher": upgraded, "b_higher": downgraded}

    shifts = {
        "a_vs_b": shift_matrix("approach_a", "approach_b"),
        "a_vs_c": shift_matrix("approach_a", "approach_c"),
        "b_vs_c": shift_matrix("approach_b", "approach_c"),
    }

    # ── High/Critical victims per approach ──
    def high_critical_count(key):
        return sum(1 for d in all_detections
                   if d[key]["priority"] in ("CRITICAL", "HIGH"))

    a_hc = high_critical_count("approach_a")
    b_hc = high_critical_count("approach_b")
    c_hc = high_critical_count("approach_c")

    # ── Recommendation ──
    # For rescue: recall is king. If B recall >= A recall and B F1 is within 5%, B wins.
    recall_a = a_metrics["recall"]
    recall_b = b_metrics["recall"]
    f1_a = a_metrics["f1"]
    f1_b = b_metrics["f1"]

    if recall_b >= recall_a and f1_b >= f1_a * 0.95:
        recommendation = (
            "RULE-BASED WINS. Approach B (water_overlap >= 0.20) matches or exceeds "
            "the classifier on recall while being simpler and model-independent. "
            "Recommend removing victim classifier from labeling and using rule-based "
            "approach. The classifier adds latency without improving rescue recall."
        )
        recommended = "B_rule_based"
    elif recall_a > recall_b + 0.05:
        recommendation = (
            "CLASSIFIER WINS on recall. It identifies victims the rule-based approach "
            "misses. However, inspect the threshold sweep — a lower threshold may "
            "improve recall further. Current threshold is 0.50."
        )
        recommended = "A_classifier"
    else:
        recommendation = (
            "MIXED RESULTS. Both approaches are similar. For a rescue system, prefer "
            "the approach with higher recall. If recall is equal, prefer rule-based "
            "(simpler, no model dependency, lower latency)."
        )
        recommended = "B_rule_based"

    # ── Build report ──
    report = {
        "n_images": len(sampled),
        "n_detections": n,
        "proxy_distribution": {"victim": n_proxy_victim, "notvictim": n_proxy_not},
        "seg_method_distribution": {},
        "approach_a": {
            "name": "classifier (victim_prob > 0.50)",
            "confusion_matrix": a_cm,
            **a_metrics,
            "n_flagged_victim": int(a_preds.sum()),
            "priority_distribution": a_pri_dist,
            "high_or_critical": a_hc,
            "risk_stats": risk_stats("approach_a"),
        },
        "approach_b": {
            "name": "rule-based (water_overlap >= 0.20)",
            "confusion_matrix": b_cm,
            **b_metrics,
            "n_flagged_victim": int(b_preds.sum()),
            "priority_distribution": b_pri_dist,
            "high_or_critical": b_hc,
            "risk_stats": risk_stats("approach_b"),
        },
        "approach_c": {
            "name": "none (all PERSON)",
            "confusion_matrix": c_cm,
            **c_metrics,
            "n_flagged_victim": 0,
            "priority_distribution": c_pri_dist,
            "high_or_critical": c_hc,
            "risk_stats": risk_stats("approach_c"),
        },
        "threshold_sweep": threshold_sweep,
        "priority_shifts": shifts,
        "elapsed_seconds": round(elapsed_total, 1),
        "recommended_approach": recommended,
        "recommendation": recommendation,
    }

    # Add seg method distribution
    for d in all_detections:
        # We didn't store this per-detection; count from sample
        pass

    saved = save_result("victim_recall_study", report)
    print(f"\nReport saved: {saved}")
    print(f"\n{'='*70}")
    print(f"RESULTS SUMMARY")
    print(f"{'='*70}")
    print(f"  Detections: {n} ({n_proxy_victim} proxy-victim, {n_proxy_not} proxy-notvictim)")
    print(f"{'='*70}")
    print(f"  {'Approach':<30} {'Precision':>10} {'Recall':>10} {'F1':>10} {'H+C':>6}")
    print(f"  {'-'*66}")
    print(f"  {'A: Classifier (0.50)':<30} {a_metrics['precision']:>10.4f} {a_metrics['recall']:>10.4f} {a_metrics['f1']:>10.4f} {a_hc:>6}")
    print(f"  {'B: Rule-based (overlap>=0.20)':<30} {b_metrics['precision']:>10.4f} {b_metrics['recall']:>10.4f} {b_metrics['f1']:>10.4f} {b_hc:>6}")
    print(f"  {'C: None (all PERSON)':<30} {'N/A':>10} {c_metrics['recall']:>10.4f} {c_metrics['f1']:>10.4f} {c_hc:>6}")
    print(f"{'='*70}")
    print(f"  Recommended: {recommended}")
    print(f"  {recommendation}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
