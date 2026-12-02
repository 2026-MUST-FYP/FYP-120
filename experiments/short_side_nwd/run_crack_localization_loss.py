"""Compare a short-side-conditioned localization loss against CIoU training."""

import csv
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diagnose_v3_sizes import SHORT_SIDE_LIMIT
from scripts.experiment_identity import atomic_json
from scripts.run_reem_context_pair import BASELINE, FOLLOWUP, REPO, SEAMS, SEEDS, SETTINGS, prepare, verify_v3
from scripts.run_reem_context_p4 import ARCHIVE, verified_archive
from scripts.run_reem_contrast_head import RULE, decision
from scripts.run_reem_refinement import ORIGINAL, OUTPUT, compare, file_sha256, read, torch
from scripts.seeded_trainer import SeededDetectionTrainer
from src.crack_localization_loss import ShortSideBoxLoss, ShortSideDetectionLoss, nwd_loss
from src.reem_detail_fusion import build_detail_detector
from ultralytics.utils.loss import BboxLoss
from ultralytics.utils.torch_utils import unwrap_model

VARIANT = "detail_short_side_nwd"
CONFIG = dict(short_side=SHORT_SIDE_LIMIT, scale=12.8, mix=.25)


def preflight():
    target = torch.tensor([[0., 0., 32., 4.], [0., 0., 32., 4.]])
    predicted = torch.tensor([[0., 0., 32., 4.], [0., 6., 32., 10.]], requires_grad=True)
    loss = nwd_loss(predicted, target, CONFIG["scale"])
    loss.sum().backward()
    if loss[0] != 0 or loss[1] <= 0 or not torch.isfinite(predicted.grad).all() or not predicted.grad[1].count_nonzero():
        raise ValueError("NWD must be zero on identical boxes and guide disjoint predictions")

    loss_fn = ShortSideBoxLoss(16, **CONFIG)
    loss_fn.anchor_strides = torch.tensor([8., 8.])
    prediction = torch.tensor([[[0., 0., 6., 6.], [0., 0., 5., 2.]]])
    target = torch.tensor([[[0., 0., 7., 7.], [0., 0., 6., 1.]]])
    common = (torch.randn(1, 2, 64), prediction, torch.tensor([[2., 2.], [2., 1.]]), target, torch.ones(1, 2, 1))
    large_only = (*common, 1, torch.tensor([[True, False]]))
    both = (*common, 2, torch.tensor([[True, True]]))
    stock = BboxLoss(16)
    torch.testing.assert_close(loss_fn(*large_only), stock(*large_only), rtol=0, atol=0)
    hybrid, dfl = loss_fn(*both)
    plain, original_dfl = stock(*both)
    torch.testing.assert_close(dfl, original_dfl, rtol=0, atol=0)
    if not torch.isfinite(hybrid) or torch.equal(hybrid, plain):
        raise ValueError("The hybrid box loss must change when short targets are present")


def train(folder, datafile, seed):
    class LocalizationTrainer(SeededDetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            return build_detail_detector(weights, seed, verbose)

    def enable_loss(trainer):
        model = unwrap_model(trainer.model)
        model.criterion = ShortSideDetectionLoss(model, **CONFIG)
        print(f"TRAINING LOSS {CONFIG}", flush=True)

    print(f"TRAIN {seed} {VARIANT}", flush=True)
    trainer = LocalizationTrainer(overrides=dict(SETTINGS, model=str(BASELINE), data=str(datafile),
                                                   project=str(folder / str(seed)), name=VARIANT, seed=seed))
    trainer.add_callback("on_pretrain_routine_end", enable_loss)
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
    folder = OUTPUT / ("short_side_nwd_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "comparison.json"
    record = dict(status="running", settings=SETTINGS, seeds=SEEDS, loss_config=CONFIG, rule=RULE,
                  training_manifest_sha256=digest, training_presentations=data["train_presentations"],
                  initial_weights_sha256=file_sha256(BASELINE), reference_sha256=file_sha256(ARCHIVE),
                  tack_fingerprint=tack["fingerprint"], validation_images=len(targets), seam_inventory_sha256=seam_hash,
                  loss_source_sha256=file_sha256(REPO / "src/crack_localization_loss.py"),
                  runner_sha256=file_sha256(Path(__file__)), experiments={})
    atomic_json(path, record)
    print(f"RUN FOLDER {folder}", flush=True)
    for seed in SEEDS:
        previous = archived[str(seed)]
        original = previous[ORIGINAL]
        reference = ROOT / original["checkpoint"], original["map50"], original["map50_95"]
        scores = compare({ORIGINAL: reference, VARIANT: train(folder, datafile, seed)}, targets, seams)
        if scores[ORIGINAL] != original:
            raise ValueError("Original REEM scoring differs from the archived comparison")
        record["experiments"][str(seed)] = {**previous, VARIANT: scores[VARIANT]}
        atomic_json(path, record)
        print(f"VALIDATED {seed} {scores[VARIANT]}", flush=True)
    record.update(status="complete", decision=decision(record["experiments"], VARIANT))
    atomic_json(path, record)
    print(f"DECISION {record['decision']}", flush=True)


if __name__ == "__main__":
    main()
