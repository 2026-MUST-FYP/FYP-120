"""Compare P3 and P4 Context placements with the same P2-detail REEM and data."""

import csv
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.experiment_identity import atomic_json
from scripts.run_reem_context_pair import BASELINE, FOLLOWUP, REPO, SEAMS, SEEDS, SETTINGS, prepare, verify_v3
from scripts.run_reem_refinement import ORIGINAL, compare, file_sha256, load_checkpoint, read, torch
from scripts.seeded_trainer import SeededDetectionTrainer
from src.reem_context_p4_detector import build_p4_context_detector
from src.reem_detail_fusion import build_detail_detector

ARCHIVE = ROOT / "runs/reem_refinement/p2_context_pair_20261201_112428/comparison.json"
VARIANT = "detail_context_p4"
OLD_ARMS = {"baseline", ORIGINAL, "detail_fusion_reem", "context", "detail_context"}


def preflight(seed):
    source, _ = load_checkpoint(BASELINE)
    detail = build_detail_detector(source, seed).eval()
    model = build_p4_context_detector(source, seed).eval()
    p3_index, p4_index, p5_index = detail.model[-1].f
    context = model.model[-2]
    if context.f != p4_index or model.model[-1].f != [p3_index, context.i, p5_index]:
        raise ValueError("Expected Context to change only the P4 input to the detection head")
    image = torch.randn(1, 3, 128, 128, generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        output = model(image)[0]
        if output.shape != (1, 5, 336) or not torch.isfinite(output).all():
            raise ValueError("Invalid P4 model output")
    context.train()
    features = torch.randn(2, 128, 8, 8, generator=torch.Generator().manual_seed(seed))
    context(features).square().mean().backward()
    gradient = context.branches[0][0].weight.grad
    if gradient is None or not torch.isfinite(gradient).all() or not gradient.count_nonzero():
        raise ValueError("P4 Context must receive a valid gradient")
    return sum(weight.numel() for weight in model.parameters())


def verified_archive(digest, reference_hash):
    archive = read(ARCHIVE)
    expected = dict(status="complete", settings=SETTINGS, seeds=list(SEEDS), validation_images=426,
                    training_manifest_sha256=digest, initial_weights_sha256=file_sha256(BASELINE),
                    context_source_sha256=reference_hash)
    if any(archive.get(key) != value for key, value in expected.items()):
        raise ValueError("P3 comparison is incompatible with the current run")
    for seed in SEEDS:
        previous = archive["experiments"][str(seed)]
        if set(previous) != OLD_ARMS:
            raise ValueError(f"Incomplete P3 comparison at seed {seed}")
        for trial in previous.values():
            if file_sha256(ROOT / trial["checkpoint"]) != trial["weights_sha256"]:
                raise ValueError(f"Archived checkpoint changed: {trial['checkpoint']}")
    return archive["experiments"]


def train(folder, datafile, seed):
    class P4Trainer(SeededDetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            return build_p4_context_detector(weights, seed, verbose)

    print(f"TRAIN {seed} {VARIANT}", flush=True)
    trainer = P4Trainer(overrides=dict(SETTINGS, model=str(BASELINE), data=str(datafile),
                                       project=str(folder / str(seed)), name=VARIANT, seed=seed))
    trainer.train()
    run = folder / str(seed) / VARIANT
    weights = run / "weights/last.pt"
    with (run / "results.csv").open(encoding="utf-8", newline="") as handle:
        history = list(csv.DictReader(handle))
    if len(history) != SETTINGS["epochs"] or not weights.is_file():
        raise ValueError(f"Training did not finish: {run}")
    final = {key.strip(): float(value) for key, value in history[-1].items()}
    return weights, final["metrics/mAP50(B)"], final["metrics/mAP50-95(B)"]


def main():
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("Local training requires the local GPU")
    tack, mixed = verify_v3()
    datafile, data, digest = prepare(mixed)
    target_rows = {row["name"]: row for row in tack["rows"] if row["split"] == "target_val" and not row["excluded"]}
    seam_hash = file_sha256(SEAMS)
    if len(target_rows) != 426 or seam_hash != read(FOLLOWUP / "protocol.json")["seam_sha256"]:
        raise ValueError("Validation or seam inventory changed")
    seams = {row["name"] for row in read(SEAMS)["rows"] if row["clear_seam"]}
    reference_hash = file_sha256(REPO / "src/reem_context_detector.py")
    archived = verified_archive(digest, reference_hash)
    parameters = preflight(SEEDS[0])
    folder = ROOT / "runs/reem_refinement" / ("p4_context_pair_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "comparison.json"
    result = dict(status="running", settings=SETTINGS, seeds=SEEDS, validation_images=len(target_rows),
                  training_presentations=data["train_presentations"], training_manifest_sha256=digest,
                  initial_weights_sha256=file_sha256(BASELINE), reference_sha256=file_sha256(ARCHIVE),
                  seam_inventory_sha256=seam_hash, p4_parameters=parameters,
                  context_source_sha256=reference_hash,
                  p4_source_sha256=file_sha256(REPO / "src/reem_context_p4_detector.py"),
                  runner_sha256=file_sha256(Path(__file__)), experiments={})
    atomic_json(path, result)
    print(f"RUN FOLDER {folder}", flush=True)
    for seed in SEEDS:
        previous = archived[str(seed)]
        original = previous[ORIGINAL]
        reference = ROOT / original["checkpoint"], original["map50"], original["map50_95"]
        evaluated = compare({ORIGINAL: reference, VARIANT: train(folder, datafile, seed)}, target_rows, seams)
        if evaluated[ORIGINAL] != original:
            raise ValueError("Original REEM scoring differs from the archived comparison")
        result["experiments"][str(seed)] = {**previous, VARIANT: evaluated[VARIANT]}
        atomic_json(path, result)
        print(f"VALIDATED {seed} {evaluated[VARIANT]}", flush=True)
    result["status"] = "complete"
    atomic_json(path, result)


if __name__ == "__main__":
    main()
