"""Screen a local-contrast classification adapter as the second detector module."""

import csv
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.experiment_identity import atomic_json
from scripts.run_reem_context_p4 import ARCHIVE, verified_archive
from scripts.run_reem_context_pair import BASELINE, FOLLOWUP, REPO, SEAMS, SEEDS, SETTINGS, prepare, verify_v3
from scripts.run_reem_refinement import ORIGINAL, OUTPUT, compare, file_sha256, load_checkpoint, read, torch
from scripts.seeded_trainer import SeededDetectionTrainer
from src.reem_contrast_head import build_contrast_detector
from src.reem_detail_fusion import build_detail_detector

DETAIL = "detail_fusion_reem"
CONTEXT = "detail_context"
VARIANT = "detail_contrast_head"
RULE = dict(minimum_total_small_gain=2, maximum_mean_map_loss=.005, maximum_total_seam_increase=0)


def preflight(seed):
    source, _ = load_checkpoint(BASELINE)
    baseline = build_detail_detector(source, seed).eval()
    model = build_contrast_detector(source, seed).eval()
    sample = torch.randn(1, 3, 128, 128, generator=torch.Generator().manual_seed(seed))
    adapter = model.model[-1].cv3[0][0]
    with torch.no_grad():
        expected = baseline(sample)[0]
        prediction = model(sample)[0]
        torch.testing.assert_close(prediction, expected, rtol=0, atol=0)
        adapter.mix.weight.fill_(.05)
        changed = model(sample)[0]
        torch.testing.assert_close(changed[:, :4], expected[:, :4], rtol=0, atol=0)
        if not torch.isfinite(changed).all() or torch.equal(changed[:, 4:], expected[:, 4:]):
            raise ValueError("Only the P3 class scores should change with the new adapter")
        adapter.mix.weight.zero_()
    adapter.train()
    probe = torch.randn(2, 64, 8, 8, generator=torch.Generator().manual_seed(seed))
    adapter(probe).square().mean().backward()
    gradient = adapter.mix.weight.grad
    if gradient is None or not torch.isfinite(gradient).all() or not gradient.count_nonzero():
        raise ValueError("The added adapter must receive a finite, nonzero gradient")
    return sum(p.numel() for p in adapter.parameters())


def train(folder, datafile, seed):
    class ContrastTrainer(SeededDetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            return build_contrast_detector(weights, seed, verbose)

    print(f"TRAIN {seed} {VARIANT}", flush=True)
    trainer = ContrastTrainer(overrides=dict(SETTINGS, model=str(BASELINE), data=str(datafile),
                                             project=str(folder / str(seed)), name=VARIANT, seed=seed))
    trainer.train()
    run = folder / str(seed) / VARIANT
    weights = run / "weights/last.pt"
    with (run / "results.csv").open(encoding="utf-8", newline="") as handle:
        history = list(csv.DictReader(handle))
    if len(history) != SETTINGS["epochs"] or not weights.is_file():
        raise ValueError(f"Training did not finish for seed {seed}")
    final = {key.strip(): float(value) for key, value in history[-1].items()}
    return weights, final["metrics/mAP50(B)"], final["metrics/mAP50-95(B)"]


def decision(experiments, candidate):
    small, ap, seam = [], [], []
    for arms in experiments.values():
        detail, model = arms[DETAIL], arms[candidate]
        small.append(model["matched"]["small_tp"] - detail["matched"]["small_tp"])
        seam.append(model["matched"]["seam_fp"] - detail["matched"]["seam_fp"])
        ap.append(model["map50_95"] - detail["map50_95"])
    passed = (min(small) >= 0 and sum(small) >= RULE["minimum_total_small_gain"] and
              sum(seam) <= RULE["maximum_total_seam_increase"] and
              sum(ap) / len(ap) >= -RULE["maximum_mean_map_loss"])
    return dict(passed=passed, small_deltas=small, seam_deltas=seam, map50_95_deltas=ap)


def main():
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("Local training requires the local GPU")
    tack, mixed = verify_v3()
    datafile, data, digest = prepare(mixed)
    targets = {row["name"]: row for row in tack["rows"] if row["split"] == "target_val" and not row["excluded"]}
    seam_hash = file_sha256(SEAMS)
    if len(targets) != 426 or seam_hash != read(FOLLOWUP / "protocol.json")["seam_sha256"]:
        raise ValueError("Validation or seam inventory changed")
    seams = {row["name"] for row in read(SEAMS)["rows"] if row["clear_seam"]}
    previous = verified_archive(digest, file_sha256(REPO / "src/reem_context_detector.py"))
    new_parameters = preflight(SEEDS[0])
    folder = OUTPUT / ("contrast_head_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "comparison.json"
    result = dict(status="running", settings=SETTINGS, seeds=SEEDS, additional_parameters=new_parameters,
                  training_manifest_sha256=digest, training_presentations=data["train_presentations"],
                  initial_weights_sha256=file_sha256(BASELINE), reference_sha256=file_sha256(ARCHIVE),
                  tack_fingerprint=tack["fingerprint"], validation_images=len(targets), seam_inventory_sha256=seam_hash,
                  adapter_source_sha256=file_sha256(REPO / "src/reem_contrast_head.py"),
                  runner_sha256=file_sha256(Path(__file__)), rule=RULE, experiments={})
    atomic_json(path, result)
    print(f"RUN FOLDER {folder}", flush=True)
    for seed in SEEDS:
        archived = previous[str(seed)]
        original = archived[ORIGINAL]
        reference = ROOT / original["checkpoint"], original["map50"], original["map50_95"]
        scores = compare({ORIGINAL: reference, VARIANT: train(folder, datafile, seed)}, targets, seams)
        if scores[ORIGINAL] != original:
            raise ValueError("Original REEM scoring differs from the archived comparison")
        result["experiments"][str(seed)] = {**archived, VARIANT: scores[VARIANT]}
        atomic_json(path, result)
        print(f"VALIDATED {seed} {scores[VARIANT]}", flush=True)
    result.update(status="complete", decisions={variant: decision(result["experiments"], variant)
                                                 for variant in (CONTEXT, VARIANT)})
    atomic_json(path, result)
    print(f"DECISION {result['decisions']}", flush=True)


if __name__ == "__main__":
    main()
