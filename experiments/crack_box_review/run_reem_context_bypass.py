"""Screen a detail bypass against the frozen P2 and serial P3 runs."""

import csv
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.experiment_identity import atomic_json
from scripts.run_reem_context_p4 import ARCHIVE, verified_archive
from scripts.run_reem_context_pair import BASELINE, FOLLOWUP, REPO, SEAMS, SEEDS, SETTINGS, prepare, verify_v3
from scripts.run_reem_refinement import ORIGINAL, compare, file_sha256, load_checkpoint, read, torch
from scripts.seeded_trainer import SeededDetectionTrainer
from src.reem_context_detail_bypass import build_detail_bypass_detector
from src.reem_context_detector import build_module_detector

VARIANT = "detail_context_bypass"
DETAIL = "detail_fusion_reem"
RULE = dict(minimum_total_small_gain=2, maximum_mean_map_loss=.005, maximum_total_seam_increase=0)


def preflight(seed):
    source, _ = load_checkpoint(BASELINE)
    serial = build_module_detector(source, "detail_context", seed).eval()
    bypass = build_detail_bypass_detector(source, seed).eval()
    sample = torch.randn(1, 3, 128, 128, generator=torch.Generator().manual_seed(seed))
    params = sum(p.numel() for p in bypass.parameters())
    if params != sum(p.numel() for p in serial.parameters()):
        raise ValueError("The serial and bypass models must have the same parameters")
    with torch.no_grad():
        initial = bypass(sample)[0]
        if initial.shape != (1, 5, 336) or not torch.isfinite(initial).all():
            raise ValueError("Invalid bypass detector output")
        torch.testing.assert_close(initial, serial(sample)[0], rtol=0, atol=0)
    module = bypass.model[-2].train()
    coarse = torch.randn(2, 64, 8, 8, generator=torch.Generator().manual_seed(seed))
    fine = torch.randn(2, 64, 16, 16, generator=torch.Generator().manual_seed(seed + 1))
    module([coarse, fine]).square().mean().backward()
    for weight in (module.detail.detail_projection.weight, module.context.branches[0][0].weight):
        if weight.grad is None or not torch.isfinite(weight.grad).all() or not weight.grad.count_nonzero():
            raise ValueError("Detail and Context must both receive a valid gradient")
    return params


def train(folder, datafile, seed):
    class BypassTrainer(SeededDetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            return build_detail_bypass_detector(weights, seed, verbose)

    print(f"TRAIN {seed} {VARIANT}", flush=True)
    project = folder / str(seed)
    trainer = BypassTrainer(overrides=dict(SETTINGS, model=str(BASELINE), data=str(datafile),
                                           project=str(project), name=VARIANT, seed=seed))
    trainer.train()
    weights = project / VARIANT / "weights/last.pt"
    with (project / VARIANT / "results.csv").open(encoding="utf-8", newline="") as handle:
        history = list(csv.DictReader(handle))
    if len(history) != SETTINGS["epochs"] or not weights.is_file():
        raise ValueError(f"Training did not finish for seed {seed}")
    final = {key.strip(): float(value) for key, value in history[-1].items()}
    return weights, final["metrics/mAP50(B)"], final["metrics/mAP50-95(B)"]


def validation_decision(experiments):
    small, seams, ap = [], [], []
    for arms in experiments.values():
        reference, candidate = arms[DETAIL], arms[VARIANT]
        small.append(candidate["matched"]["small_tp"] - reference["matched"]["small_tp"])
        seams.append(candidate["matched"]["seam_fp"] - reference["matched"]["seam_fp"])
        ap.append(candidate["map50_95"] - reference["map50_95"])
    passed = (min(small) >= 0 and sum(small) >= RULE["minimum_total_small_gain"] and
              sum(seams) <= RULE["maximum_total_seam_increase"] and
              sum(ap) / len(ap) >= -RULE["maximum_mean_map_loss"])
    return dict(passed=passed, small_deltas=small, seam_deltas=seams, map50_95_deltas=ap)


def main():
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("This screen requires the local GPU")
    tack, mixed = verify_v3()
    datafile, data, digest = prepare(mixed)
    targets = {row["name"]: row for row in tack["rows"] if row["split"] == "target_val" and not row["excluded"]}
    seam_hash = file_sha256(SEAMS)
    if len(targets) != 426 or seam_hash != read(FOLLOWUP / "protocol.json")["seam_sha256"]:
        raise ValueError("Validation or seam inventory changed")
    seams = {row["name"] for row in read(SEAMS)["rows"] if row["clear_seam"]}
    context_hash = file_sha256(REPO / "src/reem_context_detector.py")
    previous = verified_archive(digest, context_hash)
    parameters = preflight(SEEDS[0])
    folder = ROOT / "runs/reem_refinement" / ("detail_bypass_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "comparison.json"
    record = dict(status="running", settings=SETTINGS, seeds=SEEDS, parameters=parameters,
                  validation_images=len(targets), training_presentations=data["train_presentations"],
                  training_manifest_sha256=digest, initial_weights_sha256=file_sha256(BASELINE),
                  reference_sha256=file_sha256(ARCHIVE), seam_inventory_sha256=seam_hash,
                  context_source_sha256=context_hash, tack_fingerprint=tack["fingerprint"],
                  bypass_source_sha256=file_sha256(REPO / "src/reem_context_detail_bypass.py"),
                  runner_sha256=file_sha256(Path(__file__)), validation_rule=RULE, experiments={})
    atomic_json(path, record)
    print(f"RUN FOLDER {folder}", flush=True)
    for seed in SEEDS:
        archived = previous[str(seed)]
        original = archived[ORIGINAL]
        reference = ROOT / original["checkpoint"], original["map50"], original["map50_95"]
        scored = compare({ORIGINAL: reference, VARIANT: train(folder, datafile, seed)}, targets, seams)
        if scored[ORIGINAL] != original:
            raise ValueError("Original REEM scoring differs from the archived comparison")
        record["experiments"][str(seed)] = {**archived, VARIANT: scored[VARIANT]}
        atomic_json(path, record)
        print(f"VALIDATED {seed} {scored[VARIANT]}", flush=True)
    record.update(status="complete", decision=validation_decision(record["experiments"]))
    atomic_json(path, record)
    print(f"DECISION {record['decision']}", flush=True)


if __name__ == "__main__":
    main()
