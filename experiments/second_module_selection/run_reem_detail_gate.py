"""Test the continuity gate after the preceding second-module screens."""

import csv
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.experiment_identity import atomic_json
from scripts.run_reem_context_pair import BASELINE, FOLLOWUP, REPO, SEAMS, SEEDS, SETTINGS, prepare, verify_v3
from scripts.run_reem_contrast_head import RULE, decision
from scripts.run_reem_refinement import ORIGINAL, OUTPUT, compare, file_sha256, load_checkpoint, read, torch
from scripts.seeded_trainer import SeededDetectionTrainer
from src.reem_detail_fusion import build_detail_detector
from src.reem_detail_gate import build_gated_detail_detector

VARIANT = "detail_continuity_gate"
ARCHIVE = OUTPUT / "p2_detection_20261201_172230/comparison.json"


def preflight(seed):
    source, _ = load_checkpoint(BASELINE)
    baseline = build_detail_detector(source, seed).eval()
    candidate = build_gated_detail_detector(source, seed).eval()
    image = torch.randn(1, 3, 128, 128, generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        torch.testing.assert_close(candidate(image)[0], baseline(image)[0], rtol=0, atol=0)
    layer = candidate.model[-2].train()
    with torch.no_grad():
        layer.original.detail_projection.weight.fill_(.05)
    generator = torch.Generator().manual_seed(seed)
    coarse = torch.randn(2, 64, 8, 8, generator=generator)
    fine = torch.randn(2, 64, 16, 16, generator=generator)
    layer([coarse, fine]).square().mean().backward()
    gradient = layer.gate.gain.weight.grad
    if gradient is None or not torch.isfinite(gradient).all() or not gradient.count_nonzero():
        raise ValueError("The continuity gate must receive a valid gradient when detail is active")
    return sum(p.numel() for p in layer.gate.parameters())


def train(folder, datafile, seed):
    class GateTrainer(SeededDetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            return build_gated_detail_detector(weights, seed, verbose)

    print(f"TRAIN {seed} {VARIANT}", flush=True)
    trainer = GateTrainer(overrides=dict(SETTINGS, model=str(BASELINE), data=str(datafile),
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
    previous = read(ARCHIVE)
    expected = dict(status="complete", settings=SETTINGS, seeds=list(SEEDS), rule=RULE,
                    tack_fingerprint=tack["fingerprint"], seam_inventory_sha256=seam_hash,
                    training_manifest_sha256=digest, initial_weights_sha256=file_sha256(BASELINE))
    if any(previous.get(key) != value for key, value in expected.items()):
        raise ValueError("Prior screen is incompatible with the current comparison")
    for arms in previous["experiments"].values():
        for trial in arms.values():
            if file_sha256(ROOT / trial["checkpoint"]) != trial["weights_sha256"]:
                raise ValueError(f"Prior checkpoint changed: {trial['checkpoint']}")
    parameters = preflight(SEEDS[0])
    folder = OUTPUT / ("detail_gate_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "comparison.json"
    record = dict(**dict(expected, status="running"), additional_parameters=parameters,
                  training_presentations=data["train_presentations"], validation_images=len(targets),
                  reference_sha256=file_sha256(ARCHIVE), runner_sha256=file_sha256(Path(__file__)),
                  continuity_gate_source_sha256=file_sha256(REPO / "src/reem_detail_gate.py"), experiments={})
    atomic_json(path, record)
    print(f"RUN FOLDER {folder}", flush=True)
    for seed in SEEDS:
        archived = previous["experiments"][str(seed)]
        original = archived[ORIGINAL]
        reference = ROOT / original["checkpoint"], original["map50"], original["map50_95"]
        scores = compare({ORIGINAL: reference, VARIANT: train(folder, datafile, seed)}, targets, seams)
        if scores[ORIGINAL] != original:
            raise ValueError("Original REEM scoring differs from the archived comparison")
        record["experiments"][str(seed)] = {**archived, VARIANT: scores[VARIANT]}
        atomic_json(path, record)
        print(f"VALIDATED {seed} {scores[VARIANT]}", flush=True)
    record.update(status="complete", decisions={**previous["decisions"], VARIANT: decision(record["experiments"], VARIANT)})
    atomic_json(path, record)
    print(f"DECISION {record['decisions']}", flush=True)


if __name__ == "__main__":
    main()
