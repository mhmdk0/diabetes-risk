"""End to end on a throwaway registry: bootstrap, rejected candidate, guarded rollback."""

import argparse
import json

from mlflow import MlflowClient

from ml import pipeline, policy
from ml.model import features
from ml.registry import get_champion, load_version
from tests.synthetic import synthetic_frame


def write_release(root, version, train_rows, seed):
    target = root / version
    target.mkdir(parents=True)
    synthetic_frame(train_rows, seed=seed).to_csv(target / "train.csv", index=False)
    synthetic_frame(300, seed=99, start_row=5000).to_csv(target / "evaluation.csv", index=False)


def run(**kwargs):
    args = argparse.Namespace(dataset_version=kwargs.get("dataset_version"), rollback=kwargs.get("rollback"))
    code = pipeline.execute(args)
    return code, json.loads(open("results/decision.json").read())


def test_bootstrap_reject_and_rollback(local_registry, tmp_path, monkeypatch):
    write_release(tmp_path / "data", "v1", 400, seed=1)
    write_release(tmp_path / "data", "v2", 1200, seed=2)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(policy, "MIN_ROC_AUC", 0.6)

    code, decision = run(dataset_version="v1")
    assert code == 0 and decision["decision"] == "bootstrapped" and decision["champion_after"] == "1"

    # A candidate that cannot meet the margin is rejected and the champion is retained.
    monkeypatch.setattr(policy, "MIN_ROC_AUC_IMPROVEMENT", 1.0)
    code, decision = run(dataset_version="v2")
    assert code == 0 and decision["decision"] == "retain_rejected"
    assert decision["champion_after"] == "1" and "less than the required 1.0" in decision["reason"]

    # Rollback to a version that does not exist fails without moving the alias.
    code, decision = run(rollback="5")
    assert code == 1 and decision["decision"] == "failed"
    assert str(MlflowClient().get_registered_model("diabetes-risk-test").aliases["champion"]) == "1"

    code, decision = run(rollback="1")
    assert code == 0 and decision["decision"] == "rollback_unchanged"


def test_v3_promotion_registers_and_loads_clinical_ensemble(local_registry, tmp_path, monkeypatch):
    write_release(tmp_path / "data", "v1", 400, seed=1)
    write_release(tmp_path / "data", "v3", 600, seed=3)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(policy, "MIN_ROC_AUC", 0.6)

    code, decision = run(dataset_version="v1")
    assert code == 0 and decision["decision"] == "bootstrapped" and decision["champion_after"] == "1"

    monkeypatch.setattr(policy, "MIN_ROC_AUC_IMPROVEMENT", -1.0)
    code, decision = run(dataset_version="v3")
    assert code == 0
    assert decision["decision"] == "promoted"
    assert decision["model_kind"] == "clinical_ensemble"
    assert decision["dataset_version"] == "v3"
    assert decision["champion_before"] == "1" and decision["champion_after"] == "2"

    champion = get_champion(MlflowClient(), "diabetes-risk-test")
    assert champion is not None and str(champion.version) == "2"
    loaded = load_version(champion)
    probs = loaded.predict_proba(features(synthetic_frame(rows=10, seed=5)))[:, 1]
    assert probs.shape == (10,) and ((probs >= 0.0) & (probs <= 1.0)).all()
