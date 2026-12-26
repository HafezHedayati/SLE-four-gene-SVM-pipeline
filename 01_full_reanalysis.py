#!/usr/bin/env python3
"""Reanalysis supporting the SLE manuscript revision.

Inputs are CSV exports of the user-supplied 4-gene XLSX matrices. The script:
1) treats SLE as the positive class;
2) performs repeated nested stratified 5x5 CV (5 repeats) for model fitting/tuning on GSE50772 only, conditional on the four-gene signature selected upstream from the full discovery cohort;
3) tunes SVM kernel/C/gamma without using external cohorts;
4) evaluates independent cohorts using label-free, within-cohort per-gene z-standardization
   to reduce platform-scale shifts (cohort-level validation, not single-sample deployment);
5) reports a raw-scale transport sensitivity analysis;
6) compares the 4-gene SVM with each individual gene and a simple mean ISG z-score;
7) performs a GSE81622 LN subgroup analysis using the GEO sample ordering
   (25 controls, 15 SLE without LN, 15 SLE with LN);
8) evaluates lack of disease specificity in GSE84844 (30 pSS, 30 healthy controls);
9) regenerates high-resolution manuscript-ready figures and tables.

No probability calibration is used. ROC AUC uses SVM decision_function values; therefore
binary cross-entropy/log loss is intentionally not reported.
"""

from pathlib import Path
import csv
import json
import math
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    roc_auc_score, accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score
)

SEED = 20260910
GENES = ["IFI44L", "RSAD2", "MX1", "ISG15"]
BASE = Path(__file__).resolve().parent
INPUT = BASE / "analysis_inputs"
OUT = BASE / "analysis_outputs"
TABLES = OUT / "tables"
FIGS = OUT / "figures"
for d in (OUT, TABLES, FIGS):
    d.mkdir(parents=True, exist_ok=True)


def read_matrix(name, labels="binary"):
    path = INPUT / f"{name}.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    X = np.array([[float(r[i]) for i in range(4)] for r in rows[1:] if r and r[0] != ""], dtype=float)
    raw = [r[4].strip() for r in rows[1:] if r and r[0] != ""]
    if labels == "binary":
        y = np.array([int(float(v)) for v in raw], dtype=int)
    else:
        y = np.array(raw, dtype=object)
    return X, y


def bh_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    out = np.empty(n)
    prev = 1.0
    for pos in range(n - 1, -1, -1):
        idx = order[pos]
        rank = pos + 1
        val = min(prev, p[idx] * n / rank)
        out[idx] = val
        prev = val
    return out


def diagnostic_metrics(y, pred, score):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "AUC": float(roc_auc_score(y, score)),
        "Accuracy": float(accuracy_score(y, pred)),
        "BalancedAccuracy": float(balanced_accuracy_score(y, pred)),
        "Sensitivity": float(tp / (tp + fn)),
        "Specificity": float(tn / (tn + fp)),
        "PPV": float(tp / (tp + fp)) if tp + fp else math.nan,
        "NPV": float(tn / (tn + fn)) if tn + fn else math.nan,
        "F1": float(f1_score(y, pred, pos_label=1)),
    }


def auc_fast(y, score):
    y = np.asarray(y)
    s = np.asarray(score)
    pos, neg = s[y == 1], s[y == 0]
    dif = pos[:, None] - neg[None, :]
    return float((np.sum(dif > 0) + 0.5 * np.sum(dif == 0)) / dif.size)


def bootstrap_auc_ci(y, score, B=1500, seed=SEED):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    s = np.asarray(score)
    pos, neg = s[y == 1], s[y == 0]
    vals = np.empty(B)
    for b in range(B):
        p = pos[rng.integers(0, len(pos), len(pos))]
        n = neg[rng.integers(0, len(neg), len(neg))]
        dif = p[:, None] - n[None, :]
        vals[b] = (np.sum(dif > 0) + 0.5 * np.sum(dif == 0)) / dif.size
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return float(lo), float(hi)


def bootstrap_metric_ci(y, pred, score, B=1200, seed=SEED):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); pred = np.asarray(pred); score = np.asarray(score)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    store = {k: [] for k in ["AUC", "Accuracy", "Sensitivity", "Specificity", "F1"]}
    for _ in range(B):
        idx = np.concatenate([
            rng.choice(i0, len(i0), replace=True),
            rng.choice(i1, len(i1), replace=True),
        ])
        m = diagnostic_metrics(y[idx], pred[idx], score[idx])
        for k in store:
            store[k].append(m[k])
    return {k: tuple(float(x) for x in np.quantile(v, [0.025, 0.975])) for k, v in store.items()}


def write_csv(path, header, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---------- Load data ----------
X_disc, y_disc = read_matrix("GSE50772")
external_names = ["GSE24706", "GSE49454", "GSE81622", "GSE148601"]
external = {name: read_matrix(name) for name in external_names}

# ---------- Repeated nested CV for model fitting/tuning, conditional on the fixed four-gene signature ----------
base_pipeline = Pipeline([
    ("scale", StandardScaler()),
    ("svc", SVC(class_weight="balanced", probability=False, random_state=SEED)),
])
param_grid = [
    {"svc__kernel": ["linear"], "svc__C": [0.01, 0.1, 1, 10, 100]},
    {"svc__kernel": ["rbf"], "svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1, 1]},
    {"svc__kernel": ["poly"], "svc__C": [1, 10], "svc__gamma": ["scale", 0.1], "svc__degree": [2]},
]

repeat_metrics = []
repeat_oof_scores = []
fold_params = []
for rep in range(5):
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=100 + rep)
    oof_score = np.full(len(y_disc), np.nan)
    oof_pred = np.full(len(y_disc), -1, dtype=int)
    for fold, (tr, te) in enumerate(outer.split(X_disc, y_disc)):
        inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=1000 + rep * 10 + fold)
        gs = GridSearchCV(base_pipeline, param_grid, scoring="roc_auc", cv=inner, n_jobs=1, refit=True)
        gs.fit(X_disc[tr], y_disc[tr])
        oof_score[te] = gs.decision_function(X_disc[te])
        oof_pred[te] = gs.predict(X_disc[te])
        fold_params.append(gs.best_params_)
    repeat_oof_scores.append(oof_score)
    repeat_metrics.append(diagnostic_metrics(y_disc, oof_pred, oof_score))

nested_rows = []
for metric in ["AUC", "Accuracy", "BalancedAccuracy", "Sensitivity", "Specificity", "PPV", "NPV", "F1"]:
    arr = np.array([m[metric] for m in repeat_metrics], dtype=float)
    nested_rows.append([metric, float(np.mean(arr)), float(np.std(arr, ddof=1)), float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))])
write_csv(TABLES / "nested_cv_summary.csv", ["Metric", "Mean", "SD", "2.5th_percentile", "97.5th_percentile"], nested_rows)

param_counts = Counter(tuple(sorted(d.items())) for d in fold_params)
write_csv(TABLES / "nested_cv_selected_hyperparameters.csv", ["Hyperparameters", "Outer_folds_selected"], [[dict(k), v] for k, v in param_counts.most_common()])

# ---------- Final model: tuning only within discovery cohort ----------
inner_final = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
final_search = GridSearchCV(base_pipeline, param_grid, scoring="roc_auc", cv=inner_final, n_jobs=1, refit=True)
final_search.fit(X_disc, y_disc)
final_pipe = final_search.best_estimator_
final_svc = final_pipe.named_steps["svc"]

# ---------- External validation ----------
# Primary: label-free cohort-level z-standardization to align platform scales.
# The SVC itself is applied directly because it was trained on standardized discovery features.
external_rows = []
raw_rows = []
external_auc_for_figure = []
for i, name in enumerate(external_names):
    X, y = external[name]
    Xz = (X - X.mean(axis=0)) / X.std(axis=0, ddof=0)
    score = final_svc.decision_function(Xz)
    pred = final_svc.predict(Xz)
    m = diagnostic_metrics(y, pred, score)
    ci = bootstrap_metric_ci(y, pred, score, B=1200, seed=SEED + i)
    external_rows.append([
        name, int(np.sum(y == 1)), int(np.sum(y == 0)),
        m["AUC"], ci["AUC"][0], ci["AUC"][1],
        m["Accuracy"], m["BalancedAccuracy"], m["Sensitivity"], m["Specificity"], m["PPV"], m["NPV"], m["F1"],
    ])
    external_auc_for_figure.append((name, m["AUC"], ci["AUC"]))

    # Sensitivity analysis: direct transport with discovery scaler, no target-cohort standardization.
    raw_score = final_pipe.decision_function(X)
    raw_pred = final_pipe.predict(X)
    rm = diagnostic_metrics(y, raw_pred, raw_score)
    raw_rows.append([name] + [rm[k] for k in ["AUC", "Accuracy", "BalancedAccuracy", "Sensitivity", "Specificity", "PPV", "NPV", "F1"]])

write_csv(
    TABLES / "external_svm_metrics_primary_cohort_z.csv",
    ["Dataset", "SLE_n", "Control_n", "AUC", "AUC_CI_low", "AUC_CI_high", "Accuracy", "BalancedAccuracy", "Sensitivity", "Specificity", "PPV", "NPV", "F1"],
    external_rows,
)
write_csv(
    TABLES / "external_svm_metrics_raw_scale_sensitivity.csv",
    ["Dataset", "AUC", "Accuracy", "BalancedAccuracy", "Sensitivity", "Specificity", "PPV", "NPV", "F1"],
    raw_rows,
)

# ---------- Baseline comparison: mean ISG score and individual genes ----------
baseline_rows = []
for di, name in enumerate(["GSE50772"] + external_names):
    X, y = (X_disc, y_disc) if name == "GSE50772" else external[name]
    Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=0)
    scores = [("Mean_ISG_z", Z.mean(axis=1))] + [(g, X[:, j]) for j, g in enumerate(GENES)]
    for si, (label, score) in enumerate(scores):
        auc = auc_fast(y, score)
        lo, hi = bootstrap_auc_ci(y, score, B=1200, seed=SEED + di * 10 + si)
        baseline_rows.append([name, label, auc, lo, hi])
write_csv(TABLES / "baseline_auc_comparison.csv", ["Dataset", "Score", "AUC", "AUC_CI_low", "AUC_CI_high"], baseline_rows)

# ---------- GSE81622 subgroup analysis ----------
X816, y816 = external["GSE81622"]
Z816 = (X816 - X816.mean(axis=0)) / X816.std(axis=0, ddof=0)
score816 = final_svc.decision_function(Z816)
pred816 = final_svc.predict(Z816)
# GEO series ordering: 25 normal controls, 15 SLE without LN, 15 SLE with LN.
groups = np.array(["Control"] * 25 + ["SLE_without_LN"] * 15 + ["SLE_with_LN"] * 15)
subgroup_rows = []
for group in ["Control", "SLE_without_LN", "SLE_with_LN"]:
    idx = groups == group
    subgroup_rows.append([
        group, int(np.sum(idx)), float(np.mean(score816[idx])), float(np.median(score816[idx])), float(np.mean(pred816[idx]))
    ] + [float(np.mean(X816[idx, j])) for j in range(4)])
write_csv(
    TABLES / "GSE81622_subgroup_summary.csv",
    ["Group", "n", "Mean_SVM_score", "Median_SVM_score", "Predicted_SLE_fraction"] + [f"Mean_{g}" for g in GENES],
    subgroup_rows,
)

auc_sub_rows = []
for disease_group in ["SLE_without_LN", "SLE_with_LN"]:
    idx = (groups == "Control") | (groups == disease_group)
    yy = (groups[idx] == disease_group).astype(int)
    auc = auc_fast(yy, score816[idx])
    lo, hi = bootstrap_auc_ci(yy, score816[idx], B=1500, seed=SEED + (1 if disease_group.endswith("LN") else 2))
    auc_sub_rows.append([f"Control_vs_{disease_group}", auc, lo, hi])
write_csv(TABLES / "GSE81622_subgroup_auc.csv", ["Comparison", "AUC", "AUC_CI_low", "AUC_CI_high"], auc_sub_rows)

sub_tests = []
raw_p = []
idx_a, idx_b = groups == "SLE_without_LN", groups == "SLE_with_LN"
for j, g in enumerate(GENES):
    _, p = mannwhitneyu(X816[idx_a, j], X816[idx_b, j], alternative="two-sided")
    raw_p.append(p)
    sub_tests.append([g, float(np.mean(X816[idx_a, j])), float(np.mean(X816[idx_b, j])), float(p)])
_, p = mannwhitneyu(score816[idx_a], score816[idx_b], alternative="two-sided")
raw_p.append(p)
sub_tests.append(["SVM_decision_score", float(np.mean(score816[idx_a])), float(np.mean(score816[idx_b])), float(p)])
adj = bh_adjust(raw_p)
for r, q in zip(sub_tests, adj):
    r.append(float(q))
write_csv(TABLES / "GSE81622_LN_vs_nonLN_tests.csv", ["Variable", "Mean_nonLN", "Mean_LN", "P_MannWhitney", "BH_q"], sub_tests)

# ---------- Sjogren disease-control specificity analysis ----------
Xss, raw_ss = read_matrix("GSE84844", labels="raw")
yss = np.array([1 if "Sjogren" in str(v) else 0 for v in raw_ss], dtype=int)
Zss = (Xss - Xss.mean(axis=0)) / Xss.std(axis=0, ddof=0)
ss_svm_score = final_svc.decision_function(Zss)
ss_svm_pred = final_svc.predict(Zss)
ss_mean_score = Zss.mean(axis=1)
ss_rows = [
    ["Mean_ISG_z", auc_fast(yss, ss_mean_score), *bootstrap_auc_ci(yss, ss_mean_score, B=1500, seed=SEED + 90)],
    ["SLE_trained_SVM", auc_fast(yss, ss_svm_score), *bootstrap_auc_ci(yss, ss_svm_score, B=1500, seed=SEED + 91)],
]
for j, g in enumerate(GENES):
    ss_rows.append([g, auc_fast(yss, Xss[:, j]), *bootstrap_auc_ci(yss, Xss[:, j], B=1500, seed=SEED + 92 + j)])
write_csv(TABLES / "Sjogren_vs_healthy_auc.csv", ["Score", "AUC_pSS_vs_HC", "AUC_CI_low", "AUC_CI_high"], ss_rows)

ss_tests = []
ps = []
for j, g in enumerate(GENES):
    _, p = mannwhitneyu(Xss[yss == 0, j], Xss[yss == 1, j], alternative="two-sided")
    ps.append(p)
    ss_tests.append([g, float(np.median(Xss[yss == 0, j])), float(np.median(Xss[yss == 1, j])), float(p)])
qs = bh_adjust(ps)
for row, q in zip(ss_tests, qs):
    row.append(float(q))
write_csv(TABLES / "Sjogren_vs_healthy_gene_tests.csv", ["Gene", "Median_HC", "Median_pSS", "P_MannWhitney", "BH_q"], ss_tests)
ss_m = diagnostic_metrics(yss, ss_svm_pred, ss_svm_score)
write_csv(TABLES / "Sjogren_SLEtrained_SVM_threshold_metrics.csv", ["Metric", "Value"], [[k, v] for k, v in ss_m.items()])

# ---------- High-resolution figures ----------
# Figure 4 replacement: each gene is created as an independent chart (manuscript can arrange A-D).
# Note: these expression tests are descriptive/confirmatory on the discovery cohort and are not part of the nested-CV model performance estimate.
ps_disc = []
for j, g in enumerate(GENES):
    _, p = mannwhitneyu(X_disc[y_disc == 0, j], X_disc[y_disc == 1, j], alternative="two-sided")
    ps_disc.append(p)
qs_disc = bh_adjust(ps_disc)
write_csv(TABLES / "GSE50772_hub_gene_tests.csv", ["Gene", "P_MannWhitney", "BH_q"], [[g, float(pv), float(qv)] for g, pv, qv in zip(GENES, ps_disc, qs_disc)])
for j, g in enumerate(GENES):
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    parts = ax.violinplot([X_disc[y_disc == 0, j], X_disc[y_disc == 1, j]], positions=[1, 2], showmedians=True)
    ax.scatter(np.full(np.sum(y_disc == 0), 1.0) + np.linspace(-0.08, 0.08, np.sum(y_disc == 0)), X_disc[y_disc == 0, j], s=9, alpha=0.55)
    ax.scatter(np.full(np.sum(y_disc == 1), 2.0) + np.linspace(-0.08, 0.08, np.sum(y_disc == 1)), X_disc[y_disc == 1, j], s=9, alpha=0.55)
    ax.set_xticks([1, 2], ["Control", "SLE"])
    ax.set_ylabel("Log2 expression")
    ax.set_title(g)
    ax.text(0.5, 0.97, f"BH-adjusted q = {qs_disc[j]:.2e}", transform=ax.transAxes, ha="center", va="top")
    fig.tight_layout()
    fig.savefig(FIGS / f"Figure4_{chr(65+j)}_{g}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)

# Figure 8 replacement: forest plot, values exactly match Table 4 AUCs.
auc_repeat = np.array([m["AUC"] for m in repeat_metrics])
disc_auc = float(np.mean(auc_repeat))
disc_ci = (float(np.quantile(auc_repeat, 0.025)), float(np.quantile(auc_repeat, 0.975)))
forest = [("GSE50772 nested CV", disc_auc, disc_ci)] + external_auc_for_figure
labels = [x[0] for x in forest]
vals = np.array([x[1] for x in forest])
los = np.array([x[2][0] for x in forest])
his = np.array([x[2][1] for x in forest])
ypos = np.arange(len(forest))
fig, ax = plt.subplots(figsize=(7.2, 4.8))
ax.errorbar(vals, ypos, xerr=[vals - los, his - vals], fmt="o", capsize=4)
ax.axvline(0.5, linestyle="--", linewidth=1)
ax.set_yticks(ypos, labels)
ax.set_xlim(0.45, 1.02)
ax.set_xlabel("ROC AUC (95% bootstrap interval; discovery = repeated nested-CV interval)")
ax.set_title("Four-gene SVM discrimination across cohorts")
ax.invert_yaxis()
for yv, v in zip(ypos, vals):
    ax.text(min(v + 0.015, 0.98), yv, f"{v:.3f}", va="center")
fig.tight_layout()
fig.savefig(FIGS / "Figure8_AUC_forest.png", dpi=600, bbox_inches="tight")
plt.close(fig)

# Supplementary figure: comparison of SVM, simple mean ISG score, and IFI44L.
comp_datasets = external_names
svm_auc = {r[0]: r[3] for r in external_rows}
base_lookup = {(r[0], r[1]): r[2] for r in baseline_rows}
x = np.arange(len(comp_datasets))
width = 0.25
fig, ax = plt.subplots(figsize=(8.0, 4.8))
ax.bar(x - width, [svm_auc[d] for d in comp_datasets], width, label="4-gene SVM")
ax.bar(x, [base_lookup[(d, "Mean_ISG_z")] for d in comp_datasets], width, label="Mean ISG z-score")
ax.bar(x + width, [base_lookup[(d, "IFI44L")] for d in comp_datasets], width, label="IFI44L")
ax.axhline(0.5, linestyle="--", linewidth=1)
ax.set_xticks(x, comp_datasets, rotation=20)
ax.set_ylim(0.45, 1.02)
ax.set_ylabel("ROC AUC")
ax.set_title("No consistent AUC superiority of the four-gene SVM over simpler baselines")
ax.legend()
fig.tight_layout()
fig.savefig(FIGS / "FigureS4_model_vs_simple_baselines.png", dpi=600, bbox_inches="tight")
plt.close(fig)

# Disease specificity figure: pSS vs healthy using mean ISG score.
fig, ax = plt.subplots(figsize=(4.8, 4.4))
ax.boxplot([ss_mean_score[yss == 0], ss_mean_score[yss == 1]], labels=["Healthy control", "pSS"])
ax.set_ylabel("Mean four-gene z-score")
ax.set_title(f"GSE84844: four-gene IFN score in pSS (AUC={auc_fast(yss, ss_mean_score):.3f})")
fig.tight_layout()
fig.savefig(FIGS / "FigureS5_Sjogren_specificity.png", dpi=600, bbox_inches="tight")
plt.close(fig)

# GSE81622 subgroup figure.
fig, ax = plt.subplots(figsize=(5.8, 4.4))
ax.boxplot([score816[groups == g] for g in ["Control", "SLE_without_LN", "SLE_with_LN"]], labels=["Control", "SLE without LN", "SLE with LN"])
ax.set_ylabel("SVM decision score")
ax.set_title("GSE81622 subgroup analysis")
fig.tight_layout()
fig.savefig(FIGS / "FigureS6_GSE81622_subgroups.png", dpi=600, bbox_inches="tight")
plt.close(fig)

summary = {
    "discovery_n": int(len(y_disc)),
    "discovery_SLE": int(np.sum(y_disc == 1)),
    "discovery_control": int(np.sum(y_disc == 0)),
    "nested_cv": {r[0]: {"mean": r[1], "sd": r[2], "p2.5": r[3], "p97.5": r[4]} for r in nested_rows},
    "final_hyperparameters": final_search.best_params_,
    "final_inner_cv_auc": float(final_search.best_score_),
    "external_primary": {r[0]: {"AUC": r[3], "Sensitivity": r[8], "Specificity": r[9], "F1": r[12]} for r in external_rows},
    "gse81622_subgroup_auc": {r[0]: r[1] for r in auc_sub_rows},
    "sjogren_mean_isg_auc": float(auc_fast(yss, ss_mean_score)),
    "sjogren_sletrained_svm_auc": float(auc_fast(yss, ss_svm_score)),
}
with (OUT / "analysis_summary.json").open("w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
