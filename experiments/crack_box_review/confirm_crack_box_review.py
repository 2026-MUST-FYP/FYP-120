"""Calibrate a box review under two validation budgets and verify fixed thresholds."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.experiment_identity import atomic_json
from scripts.run_crack_box_review import (
    ARCHIVE, OUTPUT, REPO, SEAMS, SEEDS, VARIANT, average_precision, collect, decision,
    file_sha256, measure, predictions, read, threshold_at_budget, torch, verify_v3,
)
from scripts.verify_reem_refinement import MAX_NEGATIVE_FPR_INCREASE, TEST_SEAM_REVIEW


def score(weights, rows, seams, fitted, thresholds):
    data = collect(weights, rows)
    result = {}
    for variant, calibration in (("baseline", None), (VARIANT, fitted)):
        boxes = predictions(data, calibration)
        result[variant] = dict(operating_point=measure(boxes, rows, seams, thresholds[variant]),
                               **average_precision(boxes, rows))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    path = parser.parse_args().screen.resolve()
    if path.name != "comparison.json" or not path.is_relative_to(OUTPUT.resolve()):
        parser.error("Expected the box-review comparison.json")
    output = path.with_name("dual_budget_verification.json")
    if output.exists():
        raise ValueError("Preserve the existing verification")
    screen = read(path)
    if (screen["status"] != "complete" or tuple(map(int, screen["experiments"])) != SEEDS or
            screen["reference_sha256"] != file_sha256(ARCHIVE) or
            screen["geometry_source_sha256"] != file_sha256(REPO / "src/crack_box_review.py") or
            screen["seam_sha256"] != file_sha256(SEAMS)):
        raise ValueError("The frozen box-review screen or its inputs changed")
    torch.set_num_threads(2)
    tack, _ = verify_v3()
    if tack["fingerprint"] != screen["data_fingerprint"]:
        raise ValueError("The fixed data changed")
    rows = {split: {row["name"]: row for row in tack["rows"] if row["split"] == split and not row["excluded"]}
            for split in ("target_val", "target_test", "unseen_tc")}
    if [len(group) for group in rows.values()] != [426, 1898, 1305]:
        raise ValueError("Incomplete validation or test set")
    test_seams = read(TEST_SEAM_REVIEW)
    if test_seams["data_fingerprint"] != tack["fingerprint"] or test_seams["split"] != "target_test":
        raise ValueError("Test seams belong to a different split")
    seams = {"target_val": {r["name"] for r in read(SEAMS)["rows"] if r["clear_seam"]},
             "target_test": {r["name"] for r in test_seams["rows"] if r["clear_seam"]}, "unseen_tc": set()}
    if any(rows[split][name]["boxes"] for split in seams for name in seams[split]):
        raise ValueError("An audited negative seam image contains a positive label")

    result = dict(status="validation", screen_sha256=file_sha256(path), runner_sha256=file_sha256(Path(__file__)),
                  test_seam_sha256=file_sha256(TEST_SEAM_REVIEW),
                  split_images={split: len(group) for split, group in rows.items()},
                  maximum_mean_negative_fpr_increase=MAX_NEGATIVE_FPR_INCREASE,
                  validation_rule=screen["validation_rule"], validation={}, test={}, thresholds={})
    atomic_json(output, result)
    validation = rows["target_val"]
    validation_seams = seams["target_val"]
    for seed, trial in screen["experiments"].items():
        weights = ROOT / trial["checkpoint"]
        if file_sha256(weights) != trial["weights_sha256"]:
            raise ValueError(f"Invalid checkpoint for seed {seed}")
        candidate = predictions(collect(weights, validation), trial["calibration"])
        base = trial["baseline"]["operating_point"]
        all_cap = threshold_at_budget(candidate, validation, base["negative_fp"])
        subset = {name: candidate[name] for name in validation_seams}
        seam_cap = threshold_at_budget(subset, validation, base["seam_fp"])
        threshold = max(all_cap, seam_cap)
        metrics = measure(candidate, validation, validation_seams, threshold)
        if metrics["negative_fp"] > base["negative_fp"] or metrics["seam_fp"] > base["seam_fp"]:
            raise ValueError("Combined threshold missed a validation constraint")
        adjusted = {**trial[VARIANT], "operating_point": metrics}
        result["validation"][seed] = {"baseline": trial["baseline"], VARIANT: adjusted}
        result["thresholds"][seed] = {"baseline": base["conf"], VARIANT: threshold}
        atomic_json(output, result)
        print(f"VALIDATED {seed} raw={base} reviewed={metrics}", flush=True)
    validation_status = decision(result["validation"])
    result["validation_decision"] = validation_status
    if not validation_status["passed"]:
        result.update(status="complete", local_verification_passed=False)
        atomic_json(output, result)
        print(f"VALIDATION REJECTED {validation_status}", flush=True)
        return

    result["status"] = "test"
    atomic_json(output, result)
    for seed, trial in screen["experiments"].items():
        result["test"][seed] = {}
        for split in ("target_test", "unseen_tc"):
            compared = score(ROOT / trial["checkpoint"], rows[split], seams[split], trial["calibration"],
                             result["thresholds"][seed])
            result["test"][seed][split] = compared
            atomic_json(output, result)
            print(f"TEST {seed} {split}: {compared}", flush=True)
    primary = {seed: splits["target_test"] for seed, splits in result["test"].items()}
    primary_decision = decision(primary)
    negative_deltas = [pair[VARIANT]["operating_point"]["negative_fp"] - pair["baseline"]["operating_point"]["negative_fp"]
                       for pair in primary.values()]
    negatives = sum(not row["boxes"] for row in rows["target_test"].values())
    mean_fpr_change = sum(negative_deltas) / (len(primary) * negatives)
    unseen = {seed: splits["unseen_tc"] for seed, splits in result["test"].items()}
    unseen_small = decision(unseen)["small_deltas"]
    passed = (primary_decision["passed"] and mean_fpr_change <= MAX_NEGATIVE_FPR_INCREASE and
              sum(unseen_small) >= 0)
    result.update(status="complete", target_test_decision=primary_decision, mean_target_fpr_delta=mean_fpr_change,
                  unseen_small_deltas=unseen_small, local_verification_passed=passed)
    atomic_json(output, result)
    print(f"VERIFIED {passed}", flush=True)


if __name__ == "__main__":
    main()
