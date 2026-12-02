"""Screen short-side-aware NWD sample assignment on the frozen local benchmark."""

import csv
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.experiment_identity import atomic_json
from scripts.run_crack_localization_loss import (
    ARCHIVE, BASELINE, CONFIG, FOLLOWUP, ORIGINAL, OUTPUT, REPO, RULE, SEAMS, SEEDS, SETTINGS,
    SeededDetectionTrainer, build_detail_detector, compare, decision, file_sha256, prepare, read,
    torch, unwrap_model, verified_archive, verify_v3,
)
from src.crack_sample_assignment import ShortSideAssigner
from ultralytics.utils.tal import TaskAlignedAssigner

VARIANT = "detail_short_side_assignment"


def preflight():
    stock = TaskAlignedAssigner()
    candidate = ShortSideAssigner(**CONFIG)
    target = torch.tensor([[0., 0., 36., 4.], [0., 0., 60., 70.], [0., 0., 36., 4.]])
    prediction = torch.tensor([[0., 6., 36., 10.], [2., 7., 58., 66.], [0., 0., 36., 4.]])
    before = stock.iou_calculation(target, prediction)
    after = candidate.iou_calculation(target, prediction)
    torch.testing.assert_close(after[1:], before[1:], rtol=0, atol=1e-6)
    if after[0] <= before[0] or not torch.isfinite(after).all():
        raise ValueError("Expected partial geometric credit for a disjoint thin-box candidate")


def train(folder, datafile, seed):
    class AssignmentTrainer(SeededDetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            return build_detail_detector(weights, seed, verbose)

    def enable_assigner(trainer):
        criterion = unwrap_model(trainer.model).criterion
        original = criterion.assigner
        criterion.assigner = ShortSideAssigner(topk=original.topk, num_classes=original.num_classes,
                                                alpha=original.alpha, beta=original.beta, eps=original.eps, **CONFIG)
        print(f"TRAINING ASSIGNER {CONFIG}", flush=True)

    print(f"TRAIN {seed} {VARIANT}", flush=True)
    trainer = AssignmentTrainer(overrides=dict(SETTINGS, model=str(BASELINE), data=str(datafile),
                                                 project=str(folder / str(seed)), name=VARIANT, seed=seed))
    trainer.add_callback("on_pretrain_routine_end", enable_assigner)
    trainer.train()
    run = folder / str(seed) / VARIANT
    weights = run / "weights/last.pt"
    with (run / "results.csv").open(encoding="utf-8", newline="") as handle:
        history = list(csv.DictReader(handle))
    if len(history) != SETTINGS["epochs"] or not weights.is_file():
        raise ValueError(f"Training did not finish for seed {seed}")
    final = {key.strip(): float(value) for key, value in history[-1].items()}
    return weights, final["metrics/mAP50(B)"], final["metrics/mAP50-95(B)"]


def main():
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("Local training requires the local GPU")
    preflight()
    tack, mixed = verify_v3()
    datafile, data, digest = prepare(mixed)
    targets = {row["name"]: row for row in tack["rows"] if row["split"] == "target_val" and not row["excluded"]}
    seam_hash = file_sha256(SEAMS)
    if len(targets) != 426 or seam_hash != read(FOLLOWUP / "protocol.json")["seam_sha256"]:
        raise ValueError("Validation or seam inventory changed")
    seams = {row["name"] for row in read(SEAMS)["rows"] if row["clear_seam"]}
    archived = verified_archive(digest, file_sha256(REPO / "src/reem_context_detector.py"))
    folder = OUTPUT / ("short_side_assignment_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    folder.mkdir(parents=True, exist_ok=False)
    output = folder / "comparison.json"
    record = dict(status="running", settings=SETTINGS, seeds=SEEDS, assigner_config=CONFIG, rule=RULE,
                  training_manifest_sha256=digest, training_presentations=data["train_presentations"],
                  initial_weights_sha256=file_sha256(BASELINE), reference_sha256=file_sha256(ARCHIVE),
                  tack_fingerprint=tack["fingerprint"], validation_images=len(targets), seam_inventory_sha256=seam_hash,
                  assigner_source_sha256=file_sha256(REPO / "src/crack_sample_assignment.py"),
                  distance_source_sha256=file_sha256(REPO / "src/crack_localization_loss.py"),
                  runner_sha256=file_sha256(Path(__file__)), experiments={})
    atomic_json(output, record)
    print(f"RUN FOLDER {folder}", flush=True)
    for seed in SEEDS:
        previous = archived[str(seed)]
        original = previous[ORIGINAL]
        reference = ROOT / original["checkpoint"], original["map50"], original["map50_95"]
        scores = compare({ORIGINAL: reference, VARIANT: train(folder, datafile, seed)}, targets, seams)
        if scores[ORIGINAL] != original:
            raise ValueError("Original REEM scoring differs from the archived comparison")
        record["experiments"][str(seed)] = {**previous, VARIANT: scores[VARIANT]}
        atomic_json(output, record)
        print(f"VALIDATED {seed} {scores[VARIANT]}", flush=True)
    record.update(status="complete", decision=decision(record["experiments"], VARIANT))
    atomic_json(output, record)
    print(f"DECISION {record['decision']}", flush=True)


if __name__ == "__main__":
    main()
