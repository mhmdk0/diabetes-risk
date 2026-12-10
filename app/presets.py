"""Built-in example profiles matching samples/*.json so the container needs no samples/ folder."""

HIGH_RISK_PRESET = {
    "HighBP": 1,
    "HighChol": 1,
    "CholCheck": 1,
    "BMI": 38,
    "Smoker": 1,
    "Stroke": 0,
    "HeartDiseaseorAttack": 1,
    "PhysActivity": 0,
    "Fruits": 0,
    "Veggies": 0,
    "HvyAlcoholConsump": 0,
    "AnyHealthcare": 1,
    "NoDocbcCost": 0,
    "GenHlth": 5,
    "MentHlth": 10,
    "PhysHlth": 20,
    "DiffWalk": 1,
    "Sex": 1,
    "Age": 11,
    "Education": 3,
    "Income": 2,
}

LOW_RISK_PRESET = {
    "HighBP": 0,
    "HighChol": 0,
    "CholCheck": 1,
    "BMI": 22,
    "Smoker": 0,
    "Stroke": 0,
    "HeartDiseaseorAttack": 0,
    "PhysActivity": 1,
    "Fruits": 1,
    "Veggies": 1,
    "HvyAlcoholConsump": 0,
    "AnyHealthcare": 1,
    "NoDocbcCost": 0,
    "GenHlth": 1,
    "MentHlth": 0,
    "PhysHlth": 0,
    "DiffWalk": 0,
    "Sex": 0,
    "Age": 3,
    "Education": 6,
    "Income": 8,
}

SAMPLE_PRESETS = {
    "high_risk": HIGH_RISK_PRESET,
    "low_risk": LOW_RISK_PRESET,
}
