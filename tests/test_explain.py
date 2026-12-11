"""Explanations, built-in sample presets, and UI elements for risk breakdown and what-if controls."""

import json
from pathlib import Path

from app.explainer import explain_prediction
from app.presets import SAMPLE_PRESETS
from app.schemas import PatientAnswers
from ml.model import build_model
from ml.schema import FEATURES, LABEL
from tests.conftest import SAMPLE
from tests.synthetic import synthetic_frame

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def test_explain_endpoint_matches_predict_and_returns_drivers(ready_client):
    pred = ready_client.post("/predict", json=SAMPLE).json()
    response = ready_client.post("/predict/explain", json=SAMPLE)
    assert response.status_code == 200
    body = response.json()

    assert body["probability"] == pred["probability"]
    assert body["risk_band"] == pred["risk_band"]
    assert body["model_name"] == pred["model_name"]
    assert body["model_version"] == pred["model_version"]
    assert 0.0 <= body["baseline_probability"] <= 1.0

    drivers = body["top_drivers"]
    assert 1 <= len(drivers) <= 6
    impacts = [abs(item["impact"]) for item in drivers]
    assert impacts == sorted(impacts, reverse=True)
    for item in drivers:
        assert item["feature"] in FEATURES
        assert item["label"]
        assert item["display_value"]
        assert item["direction"] == ("increases" if item["impact"] >= 0 else "decreases")


def test_explain_endpoint_respects_readiness_and_validation(ready_client, loading_client):
    assert loading_client.post("/predict/explain", json=SAMPLE).status_code == 503
    assert ready_client.post("/predict/explain", json={**SAMPLE, "BMI": 500}).status_code == 422
    assert ready_client.post("/predict/explain", json={**SAMPLE, "Unknown": 1}).status_code == 422

    what_if_resp = ready_client.post("/predict/explain", json=SAMPLE, headers={"X-What-If": "1"})
    assert what_if_resp.status_code == 200


def test_explainer_works_with_hist_gradient_boosting():
    frame = synthetic_frame(rows=400, seed=7)
    model = build_model("hist_gradient_boosting").fit(frame.loc[:, list(FEATURES)], frame[LABEL])

    high_p, base_p, high_drivers = explain_prediction(model, SAMPLE_PRESETS["high_risk"])
    low_p, _, low_drivers = explain_prediction(model, SAMPLE_PRESETS["low_risk"])

    assert 0.0 <= base_p <= 1.0
    assert high_p > low_p
    assert high_drivers and low_drivers
    assert {"HighBP", "Age"} & {item["feature"] for item in high_drivers[:3]}


def test_presets_match_sample_files_and_schema(ready_client):
    high_file = json.loads((SAMPLES_DIR / "high_risk.json").read_text(encoding="utf-8"))
    low_file = json.loads((SAMPLES_DIR / "low_risk.json").read_text(encoding="utf-8"))

    assert SAMPLE_PRESETS["high_risk"] == high_file
    assert SAMPLE_PRESETS["low_risk"] == low_file
    for preset in SAMPLE_PRESETS.values():
        PatientAnswers(**preset)

    high_p = ready_client.post("/predict/explain", json=SAMPLE_PRESETS["high_risk"]).json()["probability"]
    low_p = ready_client.post("/predict/explain", json=SAMPLE_PRESETS["low_risk"]).json()["probability"]
    assert high_p > low_p


def test_index_page_renders_ux_enhancements(ready_client):
    response = ready_client.get("/")
    assert response.status_code == 200
    html = response.text
    for token in (
        "preset-high",
        "preset-low",
        "risk-marker",
        "baseline-marker",
        "drivers-list",
        "wi-BMI",
        "wi-PhysActivity",
        "/predict/explain",
        "window.scrollTo",
        '"high_risk"',
        '"low_risk"',
    ):
        assert token in html
