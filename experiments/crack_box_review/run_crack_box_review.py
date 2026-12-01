"""Screen a detection box scorer trained on the designated TACK training split."""

from datetime import datetime
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diagnose_reem_followup_thresholds import MIN_CONF
from scripts.evaluate_models import box_iou
from scripts.experiment_identity import atomic_json
from scripts.run_reem_context_pair import FOLLOWUP, REPO, SEAMS, SEEDS, prepare, verify_v3
from scripts.run_reem_context_p4 import ARCHIVE, verified_archive
from scripts.run_reem_pilot import SIZE, YOLO, torch
from scripts.run_reem_refinement import OUTPUT, file_sha256, measure, read
from src.crack_box_review import FEATURES, box_features, review_scores
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class

REFERENCE = "detail_fusion_reem"
VARIANT = "with_box_review"
FIT_C = .1
RULE = dict(minimum_total_small_gain=2, maximum_mean_map_loss=.005, maximum_total_seam_increase=0)


def collect(weights, rows):
    detector = YOLO(str(weights))
    data = {}
    names = list(rows)
    for start in range(0, len(names), 16):
        batch = names[start:start + 16]
        outputs = detector.predict([str(ROOT / rows[name]["image"]) for name in batch], imgsz=SIZE, batch=16,
                                   device=0, conf=MIN_CONF, iou=.5, max_det=300, rect=False, verbose=False)
        for name, result in zip(batch, outputs, strict=True):
            if Path(result.path).stem != name:
                raise ValueError("Prediction order differs from the image order")
            boxes = result.boxes.xyxy.cpu().tolist()
            scores = result.boxes.conf.cpu().tolist()
            features = box_features(result.orig_img, boxes, scores)
            if not np.isfinite(features).all():
                raise ValueError(f"Invalid features for {name}")
            data[name] = boxes, scores, features
    return data


def fit(data, rows):
    features, actual, weights = [], [], []
    for name, (boxes, _, evidence) in data.items():
        if not boxes:
            continue
        iou = box_iou(boxes, rows[name]["boxes"])
        positive = (iou >= .5).any(axis=1)
        features.append(evidence)
        actual.extend(positive)
        weights.extend([1 / len(boxes)] * len(boxes))
    x, y = np.vstack(features), np.array(actual, dtype=np.int32)
    if len(np.unique(y)) != 2:
        raise ValueError("Fitting requires both matched and unmatched training predictions")
    w = np.asarray(weights) / np.mean(weights)
    scale = StandardScaler().fit(x, sample_weight=w)
    model = LogisticRegression(C=FIT_C, max_iter=500).fit(scale.transform(x), y, sample_weight=w)
    return dict(features=FEATURES, mean=scale.mean_.tolist(), scale=scale.scale_.tolist(),
                weights=model.coef_[0].tolist(), bias=float(model.intercept_[0]), training_boxes=len(y),
                matched_training_boxes=int(y.sum()), training_images=len(rows))


def predictions(data, calibration=None):
    if calibration is None:
        return {name: (boxes, scores) for name, (boxes, scores, _) in data.items()}
    return {name: (boxes, review_scores(evidence, calibration).tolist())
            for name, (boxes, _, evidence) in data.items()}


def average_precision(predicted, rows):
    validator = SimpleNamespace(iouv=torch.linspace(.5, .95, 10))
    targets = sum(len(row["boxes"]) for row in rows.values())
    matches, scores = [], []
    for name, (boxes, confidence) in predicted.items():
        labels = rows[name]["boxes"]
        iou = torch.from_numpy(box_iou(labels, boxes))
        matched = BaseValidator.match_predictions(validator, torch.zeros(len(boxes)), torch.zeros(len(labels)), iou)
        matches.append(matched.cpu().numpy())
        scores.extend(confidence)
    ap = ap_per_class(np.concatenate(matches), np.asarray(scores), np.zeros(len(scores)), np.zeros(targets))[5]
    return dict(map50=float(ap[0, 0]), map50_95=float(ap[0].mean()))


def threshold_at_budget(predicted, rows, budget):
    negative = sorted((max(scores) for name, (_, scores) in predicted.items()
                       if not rows[name]["boxes"] and scores), reverse=True)
    return math.nextafter(negative[budget], math.inf) if budget < len(negative) else 0.


def decision(experiments):
    small, ap, seams = [], [], []
    for rows in experiments.values():
        baseline, candidate = rows["baseline"], rows[VARIANT]
        small.append(candidate["operating_point"]["small_tp"] - baseline["operating_point"]["small_tp"])
        seams.append(candidate["operating_point"]["seam_fp"] - baseline["operating_point"]["seam_fp"])
        ap.append(candidate["map50_95"] - baseline["map50_95"])
    passed = (min(small) >= 0 and sum(small) >= RULE["minimum_total_small_gain"] and
              sum(seams) <= RULE["maximum_total_seam_increase"] and
              sum(ap) / len(ap) >= -RULE["maximum_mean_map_loss"])
    return dict(passed=passed, small_deltas=small, seam_deltas=seams, map50_95_deltas=ap)


def main():
    torch.set_num_threads(2)
    tack, mixed = verify_v3()
    _, _, digest = prepare(mixed)
    train = {row["name"]: row for row in tack["rows"] if row["split"] == "target_train" and not row["excluded"]}
    validation = {row["name"]: row for row in tack["rows"] if row["split"] == "target_val" and not row["excluded"]}
    seam_hash = file_sha256(SEAMS)
    if (len(train) != 140 or len(validation) != 426 or set(train) & set(validation) or
            seam_hash != read(FOLLOWUP / "protocol.json")["seam_sha256"]):
        raise ValueError("Training, validation or seam inventory changed")
    seams = {row["name"] for row in read(SEAMS)["rows"] if row["clear_seam"]}
    prior = verified_archive(digest, file_sha256(REPO / "src/reem_context_detector.py"))
    folder = OUTPUT / ("box_review_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    folder.mkdir(parents=True, exist_ok=False)
    record = dict(status="running", seeds=SEEDS, data_fingerprint=tack["fingerprint"],
                  reference_sha256=file_sha256(ARCHIVE), seam_sha256=seam_hash, min_prediction_conf=MIN_CONF,
                  fit_c=FIT_C, validation_rule=RULE, experiments={},
                  geometry_source_sha256=file_sha256(REPO / "src/crack_box_review.py"),
                  runner_sha256=file_sha256(Path(__file__)))
    output = folder / "comparison.json"
    atomic_json(output, record)
    print(f"RUN FOLDER {folder}", flush=True)
    for seed in SEEDS:
        archived = prior[str(seed)][REFERENCE]
        weights = ROOT / archived["checkpoint"]
        calibration = fit(collect(weights, train), train)
        observed = collect(weights, validation)
        raw, reviewed = predictions(observed), predictions(observed, calibration)
        budget = archived["matched"]["negative_fp"]
        baseline = measure(raw, validation, seams, archived["matched"]["conf"])
        if baseline != archived["matched"]:
            raise ValueError("Baseline replay differs from the archived checkpoint")
        threshold = threshold_at_budget(reviewed, validation, budget)
        revised = measure(reviewed, validation, seams, threshold)
        record["experiments"][str(seed)] = dict(
            checkpoint=archived["checkpoint"], weights_sha256=archived["weights_sha256"], calibration=calibration,
            baseline=dict(operating_point=baseline, **average_precision(raw, validation)),
            with_box_review=dict(operating_point=revised, **average_precision(reviewed, validation)))
        atomic_json(output, record)
        print(f"VALIDATED {seed} raw={baseline} reviewed={revised}", flush=True)
    record.update(status="complete", decision=decision(record["experiments"]))
    atomic_json(output, record)
    print(f"DECISION {record['decision']}", flush=True)


if __name__ == "__main__":
    main()
