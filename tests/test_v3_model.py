"""Tests for the v3 dataset split, clinical feature engineering, ensemble model and dry run."""

import pickle

import numpy as np
import pandas as pd

from app.explainer import explain_prediction
from app.presets import SAMPLE_PRESETS
from ml import dry_run, make_datasets
from ml.data import validate_splits
from ml.model import (
    ENGINEERED_FEATURES,
    HYPERPARAMETERS,
    MODEL_BY_RELEASE,
    add_clinical_features,
    build_model,
    evaluate,
    features,
    labels,
)
from ml.schema import FEATURES, LABEL, ROW_ID, limits
from tests.synthetic import synthetic_frame


def test_make_datasets_defines_v3_and_builds_valid_splits(tmp_path, monkeypatch):
    assert make_datasets.TRAIN_ROWS == {"v1": 20_000, "v2": 100_000, "v3": 150_000}
    assert make_datasets.EVALUATION_ROWS == 30_000

    monkeypatch.setattr(make_datasets, "TRAIN_ROWS", {"v1": 40, "v2": 80, "v3": 120})
    monkeypatch.setattr(make_datasets, "EVALUATION_ROWS", 30)
    raw = synthetic_frame(rows=160, seed=11).drop(columns=[ROW_ID])
    make_datasets.build(raw, tmp_path)

    eval_bytes = {}
    trains = {}
    for version, expected_rows in (("v1", 40), ("v2", 80), ("v3", 120)):
        paths = {"train": tmp_path / version / "train.csv", "evaluation": tmp_path / version / "evaluation.csv"}
        train, evaluation = validate_splits(paths)
        assert len(train) == expected_rows
        assert len(evaluation) == 30
        eval_bytes[version] = paths["evaluation"].read_bytes()
        trains[version] = train

    assert eval_bytes["v1"] == eval_bytes["v2"] == eval_bytes["v3"]
    assert trains["v1"].equals(trains["v2"].head(40))
    assert trains["v2"].equals(trains["v3"].head(80))


def test_add_clinical_features_handles_dataframe_array_and_bounds():
    low_row = {col: limits(col)[0] for col in FEATURES}
    high_row = {col: limits(col)[1] for col in FEATURES}
    frame = pd.DataFrame([low_row, SAMPLE_PRESETS["high_risk"], high_row]).loc[:, list(FEATURES)]

    from_df = add_clinical_features(frame)
    from_arr = add_clinical_features(frame.to_numpy())

    assert tuple(from_df.columns) == (*FEATURES, *ENGINEERED_FEATURES)
    assert np.isfinite(from_df.to_numpy()).all()
    assert np.allclose(from_df.to_numpy(), from_arr.to_numpy())

    sample_out = from_df.iloc[1]
    sample_in = SAMPLE_PRESETS["high_risk"]
    assert sample_out["cardio_risk_count"] == (
        sample_in["HighBP"]
        + sample_in["HighChol"]
        + sample_in["Stroke"]
        + sample_in["HeartDiseaseorAttack"]
        + sample_in["DiffWalk"]
    )
    assert sample_out["unhealthy_days"] == sample_in["PhysHlth"] + sample_in["MentHlth"]
    assert sample_out["bmi_excess"] == max(sample_in["BMI"] - 25.0, 0.0)
    assert sample_out["bp_x_chol"] == sample_in["HighBP"] * sample_in["HighChol"]


def test_v3_clinical_ensemble_trains_pickles_and_explains():
    assert MODEL_BY_RELEASE["v3"] == "clinical_ensemble"
    for value in HYPERPARAMETERS["clinical_ensemble"].values():
        assert isinstance(value, (int, float, str))

    train = synthetic_frame(rows=500, seed=7)
    eval_frame = synthetic_frame(rows=200, seed=19, start_row=1000)

    model = build_model("clinical_ensemble").fit(features(train), labels(train))
    scores = evaluate(model, eval_frame)
    assert scores["roc_auc"] > 0.75

    restored = pickle.loads(pickle.dumps(model))
    orig_probs = model.predict_proba(features(eval_frame))
    restored_probs = restored.predict_proba(features(eval_frame))
    assert np.allclose(orig_probs, restored_probs)

    high_p, base_p, high_drivers = explain_prediction(restored, SAMPLE_PRESETS["high_risk"])
    low_p, _, low_drivers = explain_prediction(restored, SAMPLE_PRESETS["low_risk"])
    assert 0.0 <= base_p <= 1.0
    assert high_p > low_p
    assert high_drivers and low_drivers


def test_dry_run_supports_v2_to_v3_transition(tmp_path):
    full = synthetic_frame(rows=500, seed=3)
    for version, rows in (("v2", 300), ("v3", 500)):
        target = tmp_path / version
        target.mkdir(parents=True)
        full.head(rows).to_csv(target / "train.csv", index=False)

    report = dry_run.replay("v2", "v3", data_dir=tmp_path)
    assert report["transition"] == "v2->v3"
    assert report["validation_rows"] == 40
    assert 0.0 < report["v2_hist_gradient_boosting_roc_auc"] <= 1.0
    assert 0.0 < report["v3_clinical_ensemble_roc_auc"] <= 1.0
    assert 0.0 < report["v3_hist_gradient_boosting_roc_auc"] <= 1.0
    assert "expected_improvement" in report
    assert not (tmp_path / "v3" / "evaluation.csv").exists()
    assert LABEL in full.columns
