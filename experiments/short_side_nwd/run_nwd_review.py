"""Screen both NWD variants with box review and test only the validation winner."""

import argparse
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import screen_reem_reviewed_modules as review
from scripts.experiment_identity import atomic_json
from scripts.run_crack_localization_loss import VARIANT as LOSS
from scripts.run_crack_sample_assignment import VARIANT as ASSIGNMENT
from scripts.run_reem_refinement import OUTPUT, file_sha256, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("localization", type=Path)
    parser.add_argument("assignment", type=Path)
    args = parser.parse_args()
    localization, assignment = (p.resolve() for p in (args.localization, args.assignment))
    loss_data, assignment_data = read(localization), read(assignment)
    shared = ("status", "settings", "seeds", "rule", "training_manifest_sha256", "initial_weights_sha256",
              "reference_sha256", "tack_fingerprint", "validation_images", "seam_inventory_sha256")
    if loss_data["status"] != "complete" or any(loss_data[key] != assignment_data[key] for key in shared):
        raise ValueError("NWD runs must have completed under the same settings")
    models = {}
    for seed, loss_arms in loss_data["experiments"].items():
        assign_arms = assignment_data["experiments"][seed]
        if (LOSS not in loss_arms or ASSIGNMENT not in assign_arms or
                any(loss_arms[name] != assign_arms[name] for name in loss_arms if name != LOSS)):
            raise ValueError(f"Reference results differ for seed {seed}")
        models[seed] = {**loss_arms, ASSIGNMENT: assign_arms[ASSIGNMENT]}
    folder = OUTPUT / ("nwd_review_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    folder.mkdir(parents=True, exist_ok=False)
    receipt = folder / "comparison.json"
    atomic_json(receipt, dict(**{key: loss_data[key] for key in shared}, experiments=models,
                              localization_sha256=file_sha256(localization), assignment_sha256=file_sha256(assignment),
                              review_wrapper_sha256=file_sha256(Path(__file__))))
    print(f"REVIEW FOLDER {folder}", flush=True)
    review.MODULES = (LOSS, ASSIGNMENT)
    sys.argv[1:] = [str(receipt)]
    review.main()


if __name__ == "__main__":
    main()
