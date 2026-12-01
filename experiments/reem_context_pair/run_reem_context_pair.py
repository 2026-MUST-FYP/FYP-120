"""Run the missing arms of the same-seed REEM and Context comparison."""

import csv
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.experiment_identity import atomic_json
from scripts.run_reem_refinement import FOLLOWUP, SEAMS, compare, file_sha256, load_checkpoint, read, torch
from scripts.run_reem_tongji_trial import BASELINE, REPO, SETTINGS, prepare, verify_v3
from scripts.seeded_trainer import SeededDetectionTrainer
from src.reem_context_detector import build_module_detector

REFERENCE = ROOT / "runs/reem_refinement/tack_primary_p2_12_20261126/result.json"
SETTINGS = dict(SETTINGS, epochs=12)
SEEDS = (20261224, 20261225)
NEW_ARMS = ("baseline", "context", "detail_context")


def preflight(seed):
    source, _ = load_checkpoint(BASELINE)
    models = {name: build_module_detector(source, name, seed).eval() for name in NEW_ARMS}
    image = torch.randn(1, 3, 128, 128, generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        for model in models.values():
            output = model(image)[0]
            if output.shape != (1, 5, 336) or not torch.isfinite(output).all():
                raise ValueError("Invalid detector forward pass")
    for key, state in models["context"].model[-2].state_dict().items():
        torch.testing.assert_close(state, models["detail_context"].model[-2].state_dict()[key], rtol=0, atol=0)
    combined = models["detail_context"].train()
    p3 = torch.randn(2, 64, 17, 19, generator=torch.Generator().manual_seed(seed))
    p2 = torch.randn(2, 64, 34, 38, generator=torch.Generator().manual_seed(seed + 1))
    features = combined.model[-3]([p3, p2])
    combined.model[-2](features).square().mean().backward()
    for weight in (combined.model[-3].detail_projection.weight, combined.model[-2].branches[0][0].weight):
        if weight.grad is None or not torch.isfinite(weight.grad).all() or not weight.grad.count_nonzero():
            raise ValueError("Each added branch must receive valid gradients")


def existing(seed, data_hash, data_fingerprint):
    reference = read(REFERENCE)["validation"][str(seed)]
    training_record = (ROOT / reference["original_reem"]["checkpoint"]).parents[2] / "comparison.json"
    record = read(training_record)
    expected = dict(status="complete", settings=SETTINGS, training_manifest_sha256=data_hash,
                    validation_images=426, initial_weights_sha256=file_sha256(BASELINE),
                    model_source_sha256=file_sha256(REPO / "src/reem_detail_fusion.py"),
                    tack_fingerprint=data_fingerprint, seed=seed, experiments=reference)
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Archived reference does not match protocol: {training_record}")
    artifacts = {}
    for variant, trial in reference.items():
        weights = ROOT / trial["checkpoint"]
        if file_sha256(weights) != trial["weights_sha256"]:
            raise ValueError(f"Archived checkpoint changed: {weights}")
        artifacts[variant] = weights, trial["map50"], trial["map50_95"]
    return artifacts


def train(variant, directory, datafile, seed):
    class PairedTrainer(SeededDetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            return build_module_detector(weights, variant, seed, verbose)

    print(f"TRAIN {seed} {variant}", flush=True)
    trainer = PairedTrainer(overrides=dict(SETTINGS, model=str(BASELINE), data=str(datafile),
                                           project=str(directory), name=variant, seed=seed))
    trainer.train()
    result = directory / variant
    checkpoint = result / "weights/last.pt"
    with (result / "results.csv").open(encoding="utf-8", newline="") as handle:
        history = list(csv.DictReader(handle))
    if len(history) != SETTINGS["epochs"] or not checkpoint.is_file():
        raise ValueError(f"Training artifacts incomplete: {result}")
    final = {key.strip(): float(value) for key, value in history[-1].items()}
    return checkpoint, final["metrics/mAP50(B)"], final["metrics/mAP50-95(B)"]


def main():
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("The paired comparison requires the local GPU")
    tack, mixed = verify_v3()
    datafile, data, digest = prepare(mixed)
    targets = {row["name"]: row for row in tack["rows"] if row["split"] == "target_val" and not row["excluded"]}
    if len(targets) != 426 or file_sha256(SEAMS) != read(FOLLOWUP / "protocol.json")["seam_sha256"]:
        raise ValueError("Validation or seam inventory changed")
    seams = {row["name"] for row in read(SEAMS)["rows"] if row["clear_seam"]}
    archived = {seed: existing(seed, digest, tack["fingerprint"]) for seed in SEEDS}
    preflight(SEEDS[0])
    folder = ROOT / "runs/reem_refinement" / ("p2_context_pair_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "comparison.json"
    result = dict(status="running", seeds=SEEDS, settings=SETTINGS, validation_images=len(targets),
                  training_presentations=data["train_presentations"], training_manifest_sha256=digest,
                  reference_sha256=file_sha256(REFERENCE), initial_weights_sha256=file_sha256(BASELINE),
                  context_source_sha256=file_sha256(REPO / "src/reem_context_detector.py"),
                  runner_sha256=file_sha256(Path(__file__)), experiments={})
    atomic_json(path, result)
    print(f"RUN FOLDER {folder}", flush=True)
    for seed in SEEDS:
        artifacts = dict(archived[seed])
        for variant in NEW_ARMS:
            artifacts[variant] = train(variant, folder / str(seed), datafile, seed)
        result["experiments"][str(seed)] = compare(artifacts, targets, seams)
        atomic_json(path, result)
        print(f"VALIDATED {seed}: {result['experiments'][str(seed)]}", flush=True)
    result["status"] = "complete"
    atomic_json(path, result)


if __name__ == "__main__":
    main()
