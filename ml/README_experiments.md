# Experiments and the production model

## Primary metric

**ROC-AUC on the held-out evaluation rows; higher is better.**

The app ranks people by risk and shows a probability with a risk band. ROC-AUC measures exactly
that ranking: how often a person with diabetes or prediabetes gets a higher score than one
without. It does not depend on a single cut-off, and it is not fooled by the imbalanced label:
13.9% of people are positive, so a model that always answers "no" would be 86% accurate but has
a ROC-AUC of 0.5. Average precision and the positive rate are logged alongside for context.

## Models

| Release | Model | Hyperparameters |
| --- | --- | --- |
| v1 (baseline) | `StandardScaler` + `LogisticRegression` | C = 1.0, max_iter = 1000 |
| v2 (candidate) | `HistGradientBoostingClassifier` | max_iter = 300, learning_rate = 0.05, max_leaf_nodes = 31, random_state = 42 |
| v3 (candidate) | `clinical_ensemble` (11 engineered clinical/socioeconomic features + soft `VotingClassifier`: 2 regularized HGBs + scaled `MLPClassifier`) | weights = (0.45, 0.35, 0.20); HGB balanced (350 trees, lr 0.03, 31 leaves, l2 2.0, max_features 0.8), HGB deep (400 trees, lr 0.025, 63 leaves, l2 8.0, max_features 0.7), MLP (64, 32), alpha 0.01 |

## Quality gates

Defined in `ml/policy.py` before any evaluation on `evaluation.csv`:

| Gate | Rule |
| --- | --- |
| Quality floor | A model is approved only if its ROC-AUC ≥ **0.80** |
| Minimum improvement | A candidate replaces the champion only if it beats it by ≥ **0.003** ROC-AUC on the same evaluation rows |
| Retraining rule | Retrain when the delivered dataset version is newer than the champion's, when the champion's ROC-AUC is below the floor, or when it dropped ≥ **0.02** from its approval score |
| Drift | A feature whose total variation distance to the champion's training profile is ≥ 0.20 is flagged and logged (`drift.json`); drift alone does not trigger retraining |

### Evidence for the gate values (dry run, training data only)

`python -m ml.dry_run` replays the v1 → v2 decision without touching `evaluation.csv`: a
validation slice of 16,000 rows is drawn from the 80,000 rows that v2 adds. The v1 baseline never
saw them, and the v2 candidate is trained without them.

| Model | Trained on | Validation ROC-AUC |
| --- | --- | --- |
| Logistic regression (v1 baseline) | v1, 20,000 rows | 0.8257 |
| Logistic regression | v2 minus validation, 84,000 rows | 0.8260 |
| Gradient boosting (v2 candidate) | v2 minus validation, 84,000 rows | **0.8320** |

- The baseline sits around 0.826, so a floor of 0.80 only rejects a broken model.
- The candidate is expected to gain about +0.006. More data alone barely helps logistic
  regression (+0.0003), so the gain comes from the model change. A margin of 0.003, half the
  expected gain, accepts a real improvement and rejects noise.

The v2 → v3 release (150,000 rows + `clinical_ensemble`) is replayed the same way with
`python -m ml.dry_run --transition v2-to-v3`: a 10,000-row validation slice is drawn from the
50,000 rows that v3 adds. The gates were not changed.

| Model | Trained on | Validation ROC-AUC |
| --- | --- | --- |
| Gradient boosting (v2 champion) | v2, 100,000 rows | 0.8355 |
| Gradient boosting | v3 minus validation, 140,000 rows | 0.8368 |
| Clinical ensemble (v3 candidate) | v3 minus validation, 140,000 rows | **0.8369** |

- The expected gain is only +0.0014, below the 0.003 margin, and almost all of it comes from the
  extra rows: the ensemble adds 0.0001 over plain gradient boosting on the same data. The dry run
  therefore predicted that v3 would not be promoted.

## Runs and decisions

Every CT run is an MLflow run in experiment `diabetes-risk-ct` with the Git commit SHA, dataset
version, DVC md5 of both files, hyperparameters, gate values, champion and candidate metrics,
the model, `training-profile.json`, `drift.json`, `decision.json`, and the tags `decision`,
`champion_before` and `champion_after`. Registered model: `diabetes-risk`; production follows
the alias `champion`, and only versions tagged `approval=approved` can carry it.

All runs below are GitHub Actions runs of **Continuous training** (`ct.yml`) on 2026-12-09, except
the v3 run on 2026-12-11.
Evaluation ROC-AUC is measured on the same 30,000 held-out rows.

| Actions run | Operation | Decision | Champion before → after | Evaluation ROC-AUC |
| --- | --- | --- | --- | --- |
| [48397184147](https://github.com/mhmdk0/diabetes-risk/actions/runs/48397184147) | Pipeline, v1 (initial release) | `bootstrapped` | none → **1** | candidate 0.8185 (≥ 0.80 floor) |
| [48397617473](https://github.com/mhmdk0/diabetes-risk/actions/runs/48397617473) | Pipeline, v2 (new data) | `promoted` | 1 → **2** | champion 0.8185, candidate 0.8269 (+0.0084 ≥ 0.003) |
| [48398013389](https://github.com/mhmdk0/diabetes-risk/actions/runs/48398013389) | Pipeline, v2 again | `retain_no_retraining` | 2 → 2 | same version, no drop: champion kept |
| [48398330437](https://github.com/mhmdk0/diabetes-risk/actions/runs/48398330437) | Rollback to 1 | `rolled_back` | 2 → **1** | live service verified on version 1 |
| [48398655745](https://github.com/mhmdk0/diabetes-risk/actions/runs/48398655745) | Rollback to 9 (does not exist) | `failed`, alias untouched | 1 → 1 | run fails on purpose |
| [48398992723](https://github.com/mhmdk0/diabetes-risk/actions/runs/48398992723) | Rollback to 2 | `rolled_back` | 1 → **2** | live service verified on version 2 |
| [48695874764](https://github.com/mhmdk0/diabetes-risk/actions/runs/48695874764) | Pipeline, v3 (new data + `clinical_ensemble`) | `retain_rejected` | 2 → 2 | champion 0.8269, candidate 0.8292 (+0.0023 < 0.003): trained, not promoted |

The v3 run shows a candidate failing a gate in production: it was retrained because v3 is newer
than the champion's data, scored above the 0.80 floor, but improved by less than the margin, so
no model version was registered and the service was not restarted. The same path is covered by
`tests/test_policy.py` and `tests/test_pipeline.py`. No feature was flagged for drift in any run
(training and evaluation rows come from the same population).

## Current production model

**`diabetes-risk` version 2**: `HistGradientBoostingClassifier` trained on dataset v2 (100,000
rows), evaluation ROC-AUC **0.8269**. It is above the 0.80 floor and beats the v1 baseline
(0.8185) by 0.0084 on the same held-out rows, more than the 0.003 margin set beforehand. The
dry run had predicted a gain of about +0.006, so the result is consistent with the evidence.

The v3 `clinical_ensemble` candidate (evaluation ROC-AUC 0.8292) did not replace it: its gain of
+0.0023 is below the 0.003 margin, as the v2 → v3 dry run (+0.0014) had predicted.
