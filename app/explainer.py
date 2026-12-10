"""Fast, model-agnostic local explanations for single-patient risk predictions.

Uses marginal feature counterfactuals averaged across a fixed 12-row survey reference
cohort in one batched predict_proba call, so it works with both linear pipelines and
tree-based models without extra runtime dependencies.
"""

import numpy as np
import pandas as pd

from ml.schema import BINARY, FEATURES

FEATURE_LABELS = {
    "HighBP": "High blood pressure",
    "HighChol": "High cholesterol",
    "CholCheck": "Cholesterol check (5 yr)",
    "BMI": "Body mass index (BMI)",
    "Smoker": "Smoked 100+ cigarettes",
    "Stroke": "History of stroke",
    "HeartDiseaseorAttack": "Heart disease or attack",
    "PhysActivity": "Physical activity (30 days)",
    "Fruits": "Daily fruit intake",
    "Veggies": "Daily vegetable intake",
    "HvyAlcoholConsump": "Heavy alcohol use",
    "AnyHealthcare": "Health care coverage",
    "NoDocbcCost": "Skipped care due to cost",
    "GenHlth": "General health",
    "MentHlth": "Poor mental health days",
    "PhysHlth": "Poor physical health days",
    "DiffWalk": "Difficulty walking",
    "Sex": "Sex",
    "Age": "Age group",
    "Education": "Education level",
    "Income": "Household income",
}

_CATEGORY_LABELS = {
    "GenHlth": {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"},
    "Sex": {0: "Female", 1: "Male"},
    "Age": {
        1: "18–24", 2: "25–29", 3: "30–34", 4: "35–39", 5: "40–44", 6: "45–49", 7: "50–54",
        8: "55–59", 9: "60–64", 10: "65–69", 11: "70–74", 12: "75–79", 13: "80+",
    },
    "Education": {
        1: "Kindergarten or less", 2: "Elementary", 3: "Some high school",
        4: "High school graduate", 5: "Some college", 6: "College graduate",
    },
    "Income": {
        1: "< $10k", 2: "$10k–15k", 3: "$15k–20k", 4: "$20k–25k",
        5: "$25k–35k", 6: "$35k–50k", 7: "$50k–75k", 8: "$75k+",
    },
}

# Fixed, survey-shaped background cohort spanning age, BMI, health, and lifestyle variation.
_REFERENCE_ROWS = (
    {
        "HighBP": 0, "HighChol": 0, "CholCheck": 1, "BMI": 21, "Smoker": 0, "Stroke": 0,
        "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 1, "Veggies": 1,
        "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 1,
        "MentHlth": 0, "PhysHlth": 0, "DiffWalk": 0, "Sex": 0, "Age": 2, "Education": 6, "Income": 8,
    },
    {
        "HighBP": 0, "HighChol": 0, "CholCheck": 1, "BMI": 25, "Smoker": 0, "Stroke": 0,
        "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 1, "Veggies": 1,
        "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 2,
        "MentHlth": 2, "PhysHlth": 0, "DiffWalk": 0, "Sex": 1, "Age": 4, "Education": 5, "Income": 6,
    },
    {
        "HighBP": 0, "HighChol": 1, "CholCheck": 1, "BMI": 26, "Smoker": 1, "Stroke": 0,
        "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 0, "Veggies": 1,
        "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 2,
        "MentHlth": 3, "PhysHlth": 2, "DiffWalk": 0, "Sex": 1, "Age": 5, "Education": 4, "Income": 5,
    },
    {
        "HighBP": 0, "HighChol": 0, "CholCheck": 1, "BMI": 28, "Smoker": 0, "Stroke": 0,
        "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 1, "Veggies": 1,
        "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 2,
        "MentHlth": 0, "PhysHlth": 0, "DiffWalk": 0, "Sex": 0, "Age": 7, "Education": 5, "Income": 6,
    },
    {
        "HighBP": 1, "HighChol": 0, "CholCheck": 1, "BMI": 31, "Smoker": 1, "Stroke": 0,
        "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 0, "Veggies": 1,
        "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 3,
        "MentHlth": 5, "PhysHlth": 5, "DiffWalk": 0, "Sex": 1, "Age": 8, "Education": 4, "Income": 5,
    },
    {
        "HighBP": 0, "HighChol": 1, "CholCheck": 1, "BMI": 27, "Smoker": 0, "Stroke": 0,
        "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 1, "Veggies": 1,
        "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 3,
        "MentHlth": 4, "PhysHlth": 3, "DiffWalk": 0, "Sex": 0, "Age": 8, "Education": 5, "Income": 7,
    },
    {
        "HighBP": 1, "HighChol": 0, "CholCheck": 1, "BMI": 24, "Smoker": 0, "Stroke": 0,
        "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 1, "Veggies": 1,
        "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 2,
        "MentHlth": 0, "PhysHlth": 1, "DiffWalk": 0, "Sex": 0, "Age": 10, "Education": 6, "Income": 7,
    },
    {
        "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 30, "Smoker": 1, "Stroke": 0,
        "HeartDiseaseorAttack": 0, "PhysActivity": 0, "Fruits": 1, "Veggies": 0,
        "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 3,
        "MentHlth": 2, "PhysHlth": 7, "DiffWalk": 0, "Sex": 1, "Age": 10, "Education": 4, "Income": 4,
    },
    {
        "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 36, "Smoker": 1, "Stroke": 0,
        "HeartDiseaseorAttack": 0, "PhysActivity": 0, "Fruits": 0, "Veggies": 0,
        "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 4,
        "MentHlth": 10, "PhysHlth": 15, "DiffWalk": 1, "Sex": 1, "Age": 11, "Education": 3, "Income": 3,
    },
    {
        "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 29, "Smoker": 1, "Stroke": 1,
        "HeartDiseaseorAttack": 1, "PhysActivity": 0, "Fruits": 0, "Veggies": 1,
        "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 4,
        "MentHlth": 5, "PhysHlth": 20, "DiffWalk": 1, "Sex": 0, "Age": 12, "Education": 3, "Income": 2,
    },
    {
        "HighBP": 0, "HighChol": 0, "CholCheck": 0, "BMI": 29, "Smoker": 1, "Stroke": 0,
        "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 0, "Veggies": 0,
        "HvyAlcoholConsump": 1, "AnyHealthcare": 0, "NoDocbcCost": 1, "GenHlth": 3,
        "MentHlth": 15, "PhysHlth": 5, "DiffWalk": 0, "Sex": 1, "Age": 3, "Education": 3, "Income": 2,
    },
    {
        "HighBP": 0, "HighChol": 1, "CholCheck": 1, "BMI": 23, "Smoker": 0, "Stroke": 0,
        "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 1, "Veggies": 1,
        "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 1,
        "MentHlth": 0, "PhysHlth": 0, "DiffWalk": 0, "Sex": 0, "Age": 11, "Education": 6, "Income": 8,
    },
)

_BACKGROUND_ARRAY = np.array(
    [[row[feature] for feature in FEATURES] for row in _REFERENCE_ROWS],
    dtype=np.int64,
)


def format_feature_value(feature, value):
    """Return a user-friendly label for a coded survey answer."""
    if feature in _CATEGORY_LABELS:
        return _CATEGORY_LABELS[feature].get(value, str(value))
    if feature in BINARY:
        return "Yes" if value else "No"
    if feature in ("MentHlth", "PhysHlth"):
        return f"{value} day" if value == 1 else f"{value} days"
    return str(value)


def explain_prediction(model, answers, top_n=6, min_abs_impact=0.0005):
    """Return (probability, baseline_probability, top_drivers) for one answer dict."""
    patient_frame = pd.DataFrame([answers]).loc[:, list(FEATURES)]
    probability = float(model.predict_proba(patient_frame)[0, 1])

    x_arr = patient_frame.to_numpy(dtype=np.int64)[0]
    n_feat = len(FEATURES)
    n_bg = len(_BACKGROUND_ARRAY)

    # Stack [counterfactual_rows..., background_rows...] into a single model call.
    counterfactuals = np.tile(x_arr, (n_feat * n_bg, 1))
    for idx in range(n_feat):
        counterfactuals[idx * n_bg : (idx + 1) * n_bg, idx] = _BACKGROUND_ARRAY[:, idx]

    batch = np.vstack([counterfactuals, _BACKGROUND_ARRAY])
    frame = pd.DataFrame(batch, columns=list(FEATURES))
    probs = model.predict_proba(frame)[:, 1]

    cf_probs = probs[: n_feat * n_bg].reshape(n_feat, n_bg)
    baseline_probability = float(probs[n_feat * n_bg :].mean())
    impacts = probability - cf_probs.mean(axis=1)

    ranked = sorted(
        ((FEATURES[idx], int(x_arr[idx]), float(impacts[idx])) for idx in range(n_feat)),
        key=lambda item: abs(item[2]),
        reverse=True,
    )
    significant = [item for item in ranked if abs(item[2]) >= min_abs_impact]
    selected = significant[:top_n] if significant else [item for item in ranked if abs(item[2]) >= 1e-4][:top_n]

    drivers = [
        {
            "feature": feature,
            "label": FEATURE_LABELS[feature],
            "value": value,
            "display_value": format_feature_value(feature, value),
            "impact": round(impact, 6),
            "direction": "increases" if impact >= 0 else "decreases",
        }
        for feature, value, impact in selected
    ]
    return probability, baseline_probability, drivers
