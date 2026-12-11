"""Classifiers, performance metrics and basic feature monitoring."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ml.schema import CATEGORICAL, FEATURES, LABEL

ENGINEERED_FEATURES = (
    "cardio_risk_count",
    "unhealthy_days",
    "phys_to_total_hlth",
    "bmi_x_age",
    "bmi_x_genhlth",
    "age_x_genhlth",
    "bp_x_chol",
    "bmi_excess",
    "lifestyle_score",
    "socioecon_score",
    "genhlth_x_cardio",
)

# v1 trains the baseline, v2 upgrades to gradient boosting, and v3 adds clinical features + an ensemble.
MODEL_BY_RELEASE = {
    "v1": "logistic_regression",
    "v2": "hist_gradient_boosting",
    "v3": "clinical_ensemble",
}
HYPERPARAMETERS = {
    "logistic_regression": {"C": 1.0, "max_iter": 1000},
    "hist_gradient_boosting": {
        "max_iter": 300,
        "learning_rate": 0.05,
        "max_leaf_nodes": 31,
        "random_state": 42,
    },
    "clinical_ensemble": {
        "engineered_features": len(ENGINEERED_FEATURES),
        "voting": "soft",
        "weights": "0.45,0.35,0.20",
        "hgb_balanced_max_iter": 350,
        "hgb_balanced_lr": 0.03,
        "hgb_balanced_max_leaf_nodes": 31,
        "hgb_balanced_min_samples_leaf": 60,
        "hgb_balanced_l2": 2.0,
        "hgb_balanced_max_features": 0.8,
        "hgb_deep_max_iter": 400,
        "hgb_deep_lr": 0.025,
        "hgb_deep_max_leaf_nodes": 63,
        "hgb_deep_min_samples_leaf": 120,
        "hgb_deep_l2": 8.0,
        "hgb_deep_max_features": 0.7,
        "mlp_hidden_layers": "64,32",
        "mlp_alpha": 0.01,
        "mlp_max_iter": 40,
        "random_state": 42,
    },
}


def add_clinical_features(frame):
    """Append domain-informed cardiometabolic, health-burden and socioeconomic features."""
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame, columns=list(FEATURES))
    out = frame.loc[:, list(FEATURES)].astype("float64").copy()
    out["cardio_risk_count"] = (
        out["HighBP"] + out["HighChol"] + out["Stroke"] + out["HeartDiseaseorAttack"] + out["DiffWalk"]
    )
    out["unhealthy_days"] = out["PhysHlth"] + out["MentHlth"]
    out["phys_to_total_hlth"] = out["PhysHlth"] / (out["PhysHlth"] + out["MentHlth"] + 1.0)
    out["bmi_x_age"] = out["BMI"] * out["Age"]
    out["bmi_x_genhlth"] = out["BMI"] * out["GenHlth"]
    out["age_x_genhlth"] = out["Age"] * out["GenHlth"]
    out["bp_x_chol"] = out["HighBP"] * out["HighChol"]
    out["bmi_excess"] = np.maximum(out["BMI"] - 25.0, 0.0)
    out["lifestyle_score"] = (
        out["PhysActivity"] + out["Fruits"] + out["Veggies"] - out["Smoker"] - out["HvyAlcoholConsump"]
    )
    out["socioecon_score"] = out["Education"] + out["Income"]
    out["genhlth_x_cardio"] = out["GenHlth"] * (out["HighBP"] + out["HighChol"] + out["HeartDiseaseorAttack"])
    return out


def features(frame):
    return frame.loc[:, list(FEATURES)]


def labels(frame):
    return frame[LABEL].astype("int64")


def build_model(kind):
    params = HYPERPARAMETERS[kind]
    if kind == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(**params))
    if kind == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(**params)
    if kind == "clinical_ensemble":
        weights = [float(weight) for weight in params["weights"].split(",")]
        hidden_layers = tuple(int(units) for units in params["mlp_hidden_layers"].split(","))
        seed = params["random_state"]
        return Pipeline([
            ("features", FunctionTransformer(add_clinical_features, validate=False)),
            (
                "ensemble",
                VotingClassifier(
                    voting=params["voting"],
                    weights=weights,
                    estimators=[
                        (
                            "hgb_balanced",
                            HistGradientBoostingClassifier(
                                max_iter=params["hgb_balanced_max_iter"],
                                learning_rate=params["hgb_balanced_lr"],
                                max_leaf_nodes=params["hgb_balanced_max_leaf_nodes"],
                                min_samples_leaf=params["hgb_balanced_min_samples_leaf"],
                                l2_regularization=params["hgb_balanced_l2"],
                                max_features=params["hgb_balanced_max_features"],
                                early_stopping=False,
                                random_state=seed,
                            ),
                        ),
                        (
                            "hgb_deep_reg",
                            HistGradientBoostingClassifier(
                                max_iter=params["hgb_deep_max_iter"],
                                learning_rate=params["hgb_deep_lr"],
                                max_leaf_nodes=params["hgb_deep_max_leaf_nodes"],
                                min_samples_leaf=params["hgb_deep_min_samples_leaf"],
                                l2_regularization=params["hgb_deep_l2"],
                                max_features=params["hgb_deep_max_features"],
                                early_stopping=False,
                                random_state=seed + 1295,
                            ),
                        ),
                        (
                            "mlp",
                            make_pipeline(
                                StandardScaler(),
                                MLPClassifier(
                                    hidden_layer_sizes=hidden_layers,
                                    alpha=params["mlp_alpha"],
                                    batch_size="auto",
                                    learning_rate_init=0.001,
                                    max_iter=params["mlp_max_iter"],
                                    early_stopping=True,
                                    validation_fraction=0.1,
                                    n_iter_no_change=5,
                                    random_state=seed,
                                ),
                            ),
                        ),
                    ],
                ),
            ),
        ])
    raise ValueError(f"Unknown model kind: {kind}")


def train_model(train, kind):
    return build_model(kind).fit(features(train), labels(train))


def evaluate(model, frame):
    expected = labels(frame)
    scores = model.predict_proba(features(frame))[:, 1]
    return {
        "roc_auc": float(roc_auc_score(expected, scores)),
        "average_precision": float(average_precision_score(expected, scores)),
        "positive_rate": float(expected.mean()),
    }


def _distribution(values, cuts):
    if cuts is not None:
        values = pd.Series(np.searchsorted(cuts, values.to_numpy(), side="right"))
    return {str(key): float(value) for key, value in values.value_counts(normalize=True).items()}


def reference_profile(train):
    profile = {}
    for column in FEATURES:
        # Fixed reference deciles become the bins for later monitoring windows.
        cuts = (
            None if column in CATEGORICAL
            else np.unique(train[column].quantile(np.arange(1, 10) / 10)).tolist()
        )
        profile[column] = {"cuts": cuts, "proportions": _distribution(train[column], cuts)}
    return profile


def compare_distributions(profile, evaluation, threshold):
    drift = {}
    for column, reference in profile.items():
        expected = reference["proportions"]
        observed = _distribution(evaluation[column], reference["cuts"])
        distance = sum(abs(expected.get(key, 0) - observed.get(key, 0))
                       for key in expected.keys() | observed.keys()) / 2
        drift[column] = {"total_variation": distance, "flagged": distance >= threshold}
    return drift
