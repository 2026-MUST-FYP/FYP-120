"""Check whether a second detector module helps with the established box review enabled."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.experiment_identity import atomic_json
from scripts.run_crack_box_review import (
    VARIANT, average_precision, collect, decision, file_sha256, fit, measure, predictions,
    read, threshold_at_budget, torch, verify_v3,
)
from scripts.run_reem_context_pair import SEAMS, SEEDS
from scripts.run_reem_contrast_head import CONTEXT, DETAIL
from scripts.run_reem_p2_detection import VARIANT as P2_DETECTION
from scripts.run_reem_refinement import OUTPUT, REPO
from scripts.verify_reem_refinement import MAX_NEGATIVE_FPR_INCREASE, TEST_SEAM_REVIEW

BOX_REVIEW = OUTPUT / "box_review_20261201_165352"
MODULES = (P2_DETECTION, CONTEXT)


def test_full_pipeline(variant, shortlist, rows, seam_rows, output):
    results = {}
    for seed, options in shortlist.items():
        results[seed] = {}
        for split, targets in rows.items():
            pair = {}
            for key, name in (("baseline", DETAIL), (VARIANT, variant)):
                model = options[name]
                boxes = predictions(collect(ROOT / model["checkpoint"], targets), model["calibration"])
                pair[key] = dict(operating_point=measure(boxes, targets, seam_rows[split], model["threshold"]),
                                 **average_precision(boxes, targets))
            results[seed][split] = pair
            print(f"TEST {seed} {variant} {split}: {pair}", flush=True)
        output(results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    path = parser.parse_args().comparison.resolve()
    if path.name != "comparison.json" or not path.is_relative_to(OUTPUT.resolve()):
        parser.error("Expected a completed local comparison.json")
    output = path.with_name("reviewed_pipeline.json")
    if output.exists():
        raise ValueError("Preserve the existing pipeline evaluation")
    screen = read(path)
    base_screen_path = BOX_REVIEW / "comparison.json"
    base_screen = read(base_screen_path)
    base_eval = read(BOX_REVIEW / "dual_budget_verification.json")
    if (screen["status"] != "complete" or tuple(map(int, screen["experiments"])) != SEEDS or
            base_eval["screen_sha256"] != file_sha256(base_screen_path) or
            not base_eval["local_verification_passed"] or
            base_screen["geometry_source_sha256"] != file_sha256(REPO / "src/crack_box_review.py") or
            screen["seam_inventory_sha256"] != file_sha256(SEAMS)):
        raise ValueError("Detector or review inputs differ from the completed studies")
    torch.set_num_threads(2)
    tack, _ = verify_v3()
    if tack["fingerprint"] != screen["tack_fingerprint"] or tack["fingerprint"] != base_screen["data_fingerprint"]:
        raise ValueError("The frozen TACK split changed")
    splits = {name: {r["name"]: r for r in tack["rows"] if r["split"] == name and not r["excluded"]}
              for name in ("target_train", "target_val", "target_test", "unseen_tc")}
    if list(map(len, splits.values())) != [140, 426, 1898, 1305]:
        raise ValueError("Incomplete split inventory")
    train, validation = splits.pop("target_train"), splits.pop("target_val")
    validation_seams = {r["name"] for r in read(SEAMS)["rows"] if r["clear_seam"]}
    receipt = dict(status="validation", comparison_sha256=file_sha256(path), runner_sha256=file_sha256(Path(__file__)),
                   baseline_review_sha256=file_sha256(base_screen_path), box_review_evaluation_sha256=file_sha256(BOX_REVIEW / "dual_budget_verification.json"),
                   validation={}, models={}, test={})
    atomic_json(output, receipt)
    for seed, data in screen["experiments"].items():
        detail = data[DETAIL]
        verified = base_screen["experiments"][seed]
        if detail["weights_sha256"] != verified["weights_sha256"] or file_sha256(ROOT / detail["checkpoint"]) != detail["weights_sha256"]:
            raise ValueError("The reviewed P2 baseline does not match its prior weights")
        reference = base_eval["validation"][seed][VARIANT]
        baseline = reference["operating_point"]
        receipt["models"][seed] = {DETAIL: dict(checkpoint=detail["checkpoint"], calibration=verified["calibration"],
                                                threshold=baseline["conf"], weights_sha256=detail["weights_sha256"])}
        receipt["validation"][seed] = {DETAIL: reference}
        for variant in MODULES:
            trial = data[variant]
            weights = ROOT / trial["checkpoint"]
            if file_sha256(weights) != trial["weights_sha256"]:
                raise ValueError(f"Archived model changed: {weights}")
            fitted = fit(collect(weights, train), train)
            reviewed = predictions(collect(weights, validation), fitted)
            seam_sample = {name: reviewed[name] for name in validation_seams}
            threshold = max(threshold_at_budget(reviewed, validation, baseline["negative_fp"]),
                            threshold_at_budget(seam_sample, validation, baseline["seam_fp"]))
            result = dict(operating_point=measure(reviewed, validation, validation_seams, threshold),
                          **average_precision(reviewed, validation))
            receipt["models"][seed][variant] = dict(checkpoint=trial["checkpoint"], calibration=fitted,
                                                    threshold=threshold, weights_sha256=trial["weights_sha256"])
            receipt["validation"][seed][variant] = result
            print(f"VALIDATED {seed} {variant}: {result}", flush=True)
        atomic_json(output, receipt)
    decisions = {name: decision({seed: {"baseline": values[DETAIL], VARIANT: values[name]}
                                for seed, values in receipt["validation"].items()}) for name in MODULES}
    receipt["validation_decisions"] = decisions
    passing = [name for name in MODULES if decisions[name]["passed"]]
    if not passing:
        receipt.update(status="complete", selected=None, passed=False)
        atomic_json(output, receipt)
        print(f"VALIDATION REJECTED {decisions}", flush=True)
        return

    selected = max(passing, key=lambda name: (sum(decisions[name]["small_deltas"]),
                                             sum(decisions[name]["map50_95_deltas"])))
    test_review = read(TEST_SEAM_REVIEW)
    if test_review["data_fingerprint"] != tack["fingerprint"] or test_review["split"] != "target_test":
        raise ValueError("Test seams belong to a different split")
    seam_rows = {"target_test": {r["name"] for r in test_review["rows"] if r["clear_seam"]}, "unseen_tc": set()}
    if len(seam_rows["target_test"]) != 16 or any(splits["target_test"][name]["boxes"] for name in seam_rows["target_test"]):
        raise ValueError("Expected the 16 fixed no-crack seam images")
    receipt.update(status="test", selected=selected, test_seam_sha256=file_sha256(TEST_SEAM_REVIEW),
                   maximum_mean_negative_fpr_increase=MAX_NEGATIVE_FPR_INCREASE)
    atomic_json(output, receipt)

    def save_test(results):
        receipt["test"] = results
        atomic_json(output, receipt)

    results = test_full_pipeline(selected, receipt["models"], splits, seam_rows, save_test)
    main = {seed: model["target_test"] for seed, model in results.items()}
    main_result = decision(main)
    fpr_delta = sum(pair[VARIANT]["operating_point"]["negative_fp"] - pair["baseline"]["operating_point"]["negative_fp"]
                    for pair in main.values()) / (len(main) * sum(not r["boxes"] for r in splits["target_test"].values()))
    transfer = decision({seed: model["unseen_tc"] for seed, model in results.items()})["small_deltas"]
    passed = main_result["passed"] and fpr_delta <= MAX_NEGATIVE_FPR_INCREASE and sum(transfer) >= 0
    receipt.update(status="complete", test_decision=main_result, mean_target_fpr_delta=fpr_delta,
                   unseen_small_deltas=transfer, passed=passed)
    atomic_json(output, receipt)
    print(f"VERIFIED {selected} {passed}", flush=True)


if __name__ == "__main__":
    main()
