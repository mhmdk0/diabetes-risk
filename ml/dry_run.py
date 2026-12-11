"""Pick the quality gates before any real evaluation, using training data only
(evaluation.csv is never read here).

Replays a release transition (v1 -> v2 or v2 -> v3) on a validation slice drawn from the
rows the newer version adds: the previous release never saw them and the candidate is
trained without them.

    python -m ml.dry_run                           # v1 -> v2, writes results/dry_run.json
    python -m ml.dry_run --transition v2-to-v3     # v2 -> v3, writes results/dry_run_v2_to_v3.json
"""

import argparse
import json
from pathlib import Path

from ml.data import read_split
from ml.model import MODEL_BY_RELEASE, evaluate, train_model
from ml.schema import LABEL, ROW_ID

SEED = 42
VALIDATION_FRACTION = 0.2
DEFAULT_DATA_DIR = Path("data")
TRANSITIONS = {
    "v1-to-v2": ("v1", "v2"),
    "v2-to-v3": ("v2", "v3"),
}


def replay(previous_version, next_version, data_dir=DEFAULT_DATA_DIR):
    prev_frame = read_split(data_dir / previous_version / "train.csv")
    next_frame = read_split(data_dir / next_version / "train.csv")
    new_rows = next_frame[next_frame[ROW_ID] > prev_frame[ROW_ID].max()]
    validation = new_rows.sample(frac=VALIDATION_FRACTION, random_state=SEED)
    candidate_train = next_frame.drop(validation.index)

    baseline_kind = MODEL_BY_RELEASE[previous_version]
    candidate_kind = MODEL_BY_RELEASE[next_version]
    baseline = evaluate(train_model(prev_frame, baseline_kind), validation)["roc_auc"]
    candidate = evaluate(train_model(candidate_train, candidate_kind), validation)["roc_auc"]
    same_kind_more_data = evaluate(train_model(candidate_train, baseline_kind), validation)["roc_auc"]
    return {
        "transition": f"{previous_version}->{next_version}",
        "validation_rows": len(validation),
        "validation_positive_rate": round(float(validation[LABEL].mean()), 4),
        f"{previous_version}_{baseline_kind}_roc_auc": round(baseline, 4),
        f"{next_version}_{candidate_kind}_roc_auc": round(candidate, 4),
        f"{next_version}_{baseline_kind}_roc_auc": round(same_kind_more_data, 4),
        "expected_improvement": round(candidate - baseline, 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transition", choices=tuple(TRANSITIONS), default="v1-to-v2")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    previous_version, next_version = TRANSITIONS[args.transition]
    report = replay(previous_version, next_version, args.data_dir)
    Path("results").mkdir(exist_ok=True)
    filename = "dry_run.json" if args.transition == "v1-to-v2" else f"dry_run_{args.transition.replace('-', '_')}.json"
    Path("results", filename).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
