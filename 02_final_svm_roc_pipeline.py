#!/usr/bin/env python3
"""Final SVM analysis used for the revised SLE manuscript.

Purpose
-------
1. Evaluate IFI44L, RSAD2, MX1 and ISG15 individually.
2. Evaluate the four-gene panel jointly.
3. Use GSE50772 only for model development / hyperparameter tuning.
4. Estimate discovery performance using repeated nested 5x5 CV.
5. Keep GSE24706, GSE49454, GSE81622 and GSE148601 as external validation cohorts.
6. Generate Table 4 and ROC curves from the same decision scores so AUC values match exactly.

Expected input CSV format
-------------------------
IFI44L,RSAD2,MX1,ISG15,State
...
State: 0 = healthy control, 1 = SLE

Place input CSV files in ./analysis_inputs/ using these names:
GSE50772.csv
GSE24706.csv
GSE49454.csv
GSE81622.csv
GSE148601.csv

Notes
-----
- SLE is the positive class.
- StandardScaler is inside the CV pipeline, preventing fold-level scaling leakage.
- External cohorts are never used for feature selection or hyperparameter tuning.
- To reduce cross-platform scale differences, each external cohort is standardized gene-wise
  without using class labels before applying the discovery-trained SVC decision function.
  This should be described as cohort-level cross-platform validation, not a single-sample
  deployment procedure.
- Because the four genes were selected upstream using the complete discovery cohort, the
  nested-CV estimate is conditional on the pre-specified feature set.
"""

from pathlib import Path
import csv
import json
import math
import zipfile
import numpy as np
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    roc_curve, roc_auc_score, confusion_matrix,
    accuracy_score, f1_score
)

SEED = 20260910
BASE = Path(__file__).resolve().parent
INPUT = BASE / "analysis_inputs"
OUT = BASE / "analysis_outputs" / "final_svm_roc"
OUT.mkdir(parents=True, exist_ok=True)

GENES = ["IFI44L", "RSAD2", "MX1", "ISG15"]
MODELS = [(g, [i]) for i, g in enumerate(GENES)] + [
    ("Four-gene panel", [0, 1, 2, 3])
]
EXTERNAL = ["GSE24706", "GSE49454", "GSE81622", "GSE148601"]

# Grid used in the final comparison.
PARAM_GRID = [
    {"svc__kernel": ["linear"], "svc__C": [0.1, 1, 10]},
    {"svc__kernel": ["rbf"], "svc__C": [0.1, 1, 10],
     "svc__gamma": ["scale", 0.1]},
    {"svc__kernel": ["poly"], "svc__C": [1, 10],
     "svc__gamma": ["scale"], "svc__degree": [2]},
]


def read_dataset(name):
    path = INPUT / f"{name}.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    rows = [r for r in rows[1:] if r and r[0] != ""]
    X = np.array([[float(r[i]) for i in range(4)] for r in rows], dtype=float)
    y = np.array([int(float(r[4])) for r in rows], dtype=int)
    return X, y


def make_pipeline():
    return Pipeline([
        ("scale", StandardScaler()),
        ("svc", SVC(
            class_weight="balanced",
            probability=False,
            random_state=SEED,
        )),
    ])


def cohort_z(X):
    """Label-free gene-wise z standardization within one external cohort."""
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


def metrics_from_scores(y, score):
    """Use SVC decision threshold 0; SLE=1 is the positive class."""
    pred = (np.asarray(score) >= 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "AUC": float(roc_auc_score(y, score)),
        "Accuracy": float(accuracy_score(y, pred)),
        "Sensitivity": float(tp / (tp + fn)),
        "Specificity": float(tn / (tn + fp)),
        "PPV": float(tp / (tp + fp)) if (tp + fp) else math.nan,
        "NPV": float(tn / (tn + fn)) if (tn + fn) else math.nan,
        "F1-score": float(f1_score(y, pred, pos_label=1)),
    }


def draw_roc(dataset, model_name, y, score):
    """ROC and displayed AUC are generated from the exact same score vector as Table 4."""
    fpr, tpr, _ = roc_curve(y, score)
    auc = roc_auc_score(y, score)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, linewidth=1.8, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{dataset} – {model_name}")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()

    safe = model_name.replace(" ", "_")
    path = OUT / f"{dataset}_{safe}_ROC.png"
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    return path.name, float(auc)


def write_csv(path, header, rows):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# -----------------------------------------------------------------------------
# Load discovery cohort
# -----------------------------------------------------------------------------
Xd, yd = read_dataset("GSE50772")

# -----------------------------------------------------------------------------
# A) Discovery performance: repeated nested 5x5 CV
# -----------------------------------------------------------------------------
# Each repeat creates one out-of-fold decision score per sample.
# For the manuscript's single discovery ROC/Table-4 row, the five OOF scores
# for each sample are averaged. Both the ROC/AUC and threshold metrics are then
# derived from this SAME final per-sample score vector.
discovery_scores = {}
repeat_auc_rows = []

for model_name, cols in MODELS:
    X = Xd[:, cols]
    scores_by_repeat = []

    for rep in range(5):
        outer = StratifiedKFold(
            n_splits=5, shuffle=True, random_state=SEED + rep
        )
        oof_score = np.full(len(yd), np.nan)

        for fold, (tr, te) in enumerate(outer.split(X, yd)):
            inner = StratifiedKFold(
                n_splits=5,
                shuffle=True,
                random_state=SEED + 1000 + rep * 10 + fold,
            )
            search = GridSearchCV(
                make_pipeline(),
                PARAM_GRID,
                scoring="roc_auc",
                cv=inner,
                refit=True,
                n_jobs=1,
            )
            search.fit(X[tr], yd[tr])
            oof_score[te] = search.decision_function(X[te])

        scores_by_repeat.append(oof_score)
        repeat_auc_rows.append([
            "GSE50772", model_name, rep + 1,
            float(roc_auc_score(yd, oof_score))
        ])

    discovery_scores[model_name] = np.vstack(scores_by_repeat).mean(axis=0)

# -----------------------------------------------------------------------------
# B) Final discovery-only tuning for models that will be frozen and externally tested
# -----------------------------------------------------------------------------
final_models = {}
hyper_rows = []

for model_name, cols in MODELS:
    inner_final = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(
        make_pipeline(),
        PARAM_GRID,
        scoring="roc_auc",
        cv=inner_final,
        refit=True,
        n_jobs=1,
    )
    search.fit(Xd[:, cols], yd)
    final_models[model_name] = search.best_estimator_
    hyper_rows.append([
        model_name,
        json.dumps(search.best_params_, sort_keys=True),
        float(search.best_score_),
    ])

# -----------------------------------------------------------------------------
# C) Table 4 + ROC curves: single source of truth
# -----------------------------------------------------------------------------
table_rows = []
roc_rows = []

# Discovery
for model_name, cols in MODELS:
    score = discovery_scores[model_name]
    m = metrics_from_scores(yd, score)
    fig_name, auc_from_fig = draw_roc("GSE50772", model_name, yd, score)

    table_rows.append([
        "GSE50772",
        "Repeated nested 5x5 CV",
        model_name,
        m["AUC"], m["Accuracy"], m["Sensitivity"], m["Specificity"],
        m["PPV"], m["NPV"], m["F1-score"],
    ])
    roc_rows.append(["GSE50772", model_name, auc_from_fig, fig_name])

    write_csv(
        OUT / f"GSE50772_{model_name.replace(' ', '_')}_predictions.csv",
        ["Sample_index", "True_class", "OOF_decision_score_mean_5_repeats", "Predicted_class"],
        [[i + 1, int(y), float(s), int(s >= 0)]
         for i, (y, s) in enumerate(zip(yd, score))],
    )

# External validation
for dataset in EXTERNAL:
    X, y = read_dataset(dataset)
    Xz = cohort_z(X)

    for model_name, cols in MODELS:
        # The SVC was trained on standardized discovery features. External target
        # features are standardized label-free within cohort and supplied to the
        # fitted SVC directly to implement the cross-platform cohort-level analysis.
        svc = final_models[model_name].named_steps["svc"]
        score = svc.decision_function(Xz[:, cols])
        m = metrics_from_scores(y, score)
        fig_name, auc_from_fig = draw_roc(dataset, model_name, y, score)

        table_rows.append([
            dataset,
            "Independent external validation",
            model_name,
            m["AUC"], m["Accuracy"], m["Sensitivity"], m["Specificity"],
            m["PPV"], m["NPV"], m["F1-score"],
        ])
        roc_rows.append([dataset, model_name, auc_from_fig, fig_name])

        write_csv(
            OUT / f"{dataset}_{model_name.replace(' ', '_')}_predictions.csv",
            ["Sample_index", "True_class", "Decision_score", "Predicted_class"],
            [[i + 1, int(yy), float(ss), int(ss >= 0)]
             for i, (yy, ss) in enumerate(zip(y, score))],
        )

# Exact table used in manuscript
write_csv(
    OUT / "Table4_FINAL.csv",
    ["Dataset", "Evaluation", "Model", "AUC", "Accuracy", "Sensitivity",
     "Specificity", "PPV", "NPV", "F1-score"],
    table_rows,
)

# Three-decimal manuscript table
write_csv(
    OUT / "Table4_MANUSCRIPT_3DECIMALS.csv",
    ["Dataset", "Model", "AUC", "Accuracy", "Sensitivity", "Specificity",
     "PPV", "NPV", "F1-score"],
    [[r[0], r[2]] + [f"{float(v):.3f}" for v in r[3:10]] for r in table_rows],
)

write_csv(
    OUT / "ROC_AUC_INDEX.csv",
    ["Dataset", "Model", "AUC", "ROC_figure"],
    roc_rows,
)

write_csv(
    OUT / "Final_hyperparameters_GSE50772_only.csv",
    ["Model", "Best_hyperparameters", "Inner_CV_AUC"],
    hyper_rows,
)

write_csv(
    OUT / "Discovery_repeat_AUCs_nested_5x5.csv",
    ["Dataset", "Model", "Repeat", "OOF_AUC"],
    repeat_auc_rows,
)

# -----------------------------------------------------------------------------
# D) Audit: Table 4 AUC must equal ROC AUC exactly
# -----------------------------------------------------------------------------
table_auc = {(r[0], r[2]): float(r[3]) for r in table_rows}
figure_auc = {(r[0], r[1]): float(r[2]) for r in roc_rows}

audit_rows = []
for key in table_auc:
    diff = abs(table_auc[key] - figure_auc[key])
    audit_rows.append([
        key[0], key[1], table_auc[key], figure_auc[key], diff
    ])

write_csv(
    OUT / "AUDIT_Table4_vs_ROC_AUC.csv",
    ["Dataset", "Model", "Table4_AUC", "ROC_AUC", "Absolute_difference"],
    audit_rows,
)

max_diff = max(r[-1] for r in audit_rows)
print(f"Maximum Table-4/ROC AUC difference = {max_diff:.12f}")
print(f"Outputs written to: {OUT}")
