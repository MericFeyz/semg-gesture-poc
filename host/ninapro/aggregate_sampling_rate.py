"""Aggregate the sampling-rate sweep from confusion matrices (consistent metrics for every run)."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

A = Path("/home/mfeyz/Work/semg-workspace/semg-gesture-poc/host/artifacts")
SEEDS = (1337, 1338, 1339)


def path(label, seed):
    if label.startswith("native"):
        w = label[-2:]
        return A / f"native148/w{w}/seed{seed}/metrics_model_fusion_native148w{w}_int8.json"
    k = {"k1": 1, "k5": 5, "k10": 10}[label]
    if seed == 1337:
        return A / f"metrics_model_fusion_k{k}_int8.json"
    return A / f"seed{seed}/metrics_model_fusion_k{k}_int8.json"


def metrics(cm):
    cm = np.array(cm, dtype=float)
    tp = np.diag(cm)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    return {
        "accuracy": tp.sum() / cm.sum() * 100,
        "macro_f1": f1.mean() * 100,
        "movement_class_acc": tp[1:].sum() / cm[1:].sum() * 100,   # true movement -> correct class
        "movement_detect": cm[1:, 1:].sum() / cm[1:].sum() * 100,  # previously reported "movement-only"
        "rest_recall": rec[0] * 100,
        "n": int(cm.sum()),
        "correct": int(tp.sum()),
    }


LABELS = ["k1", "k5", "k10", "native29", "native30"]
NAMES = {"k1": "2000 Hz (k=1)", "k5": "400 Hz (k=5)", "k10": "200 Hz (k=10)",
         "native29": "148 Hz native, 29", "native30": "148 Hz native, 30"}
M = {}
for l in LABELS:
    for s in SEEDS:
        M[(l, s)] = metrics(json.load(open(path(l, s)))["confusion_matrix"])

METRICS = ["accuracy", "macro_f1", "movement_class_acc", "movement_detect", "rest_recall"]
print("n test windows:", {M[(l, 1337)]["n"] for l in LABELS})
print("\n== per-config mean +- sd (n=3 seeds) ==")
hdr = f"{'config':20s}" + "".join(f"{m:>22s}" for m in METRICS)
print(hdr)
rows = []
for l in LABELS:
    cells = []
    for m in METRICS:
        v = np.array([M[(l, s)][m] for s in SEEDS])
        cells.append(f"{v.mean():6.2f} +- {v.std(ddof=1):4.2f}")
        rows.append({"label": NAMES[l], "metric": m, "mean": v.mean(), "sd": v.std(ddof=1),
                     **{f"seed{s}": M[(l, s)][m] for s in SEEDS}})
    print(f"{NAMES[l]:20s}" + "".join(f"{c:>22s}" for c in cells))

print("\n== per-seed accuracy (correct/1511) ==")
for l in LABELS:
    print(f"{NAMES[l]:20s}", "  ".join(f"{M[(l, s)]['accuracy']:.2f} ({M[(l, s)]['correct']})" for s in SEEDS))

tcrit = stats.t.ppf(0.975, 2)
print(f"\n== paired differences, 95% CI (t, df=2, tcrit={tcrit:.2f}) ==")
pairs = [("k5", "k1"), ("k10", "k1"), ("native29", "k1"), ("native30", "k1"),
         ("k10", "k5"), ("native29", "k5"), ("native29", "k10")]
diff_rows = []
for m in ("accuracy", "macro_f1", "movement_class_acc"):
    print(f"-- {m}")
    for a, b in pairs:
        d = np.array([M[(a, s)][m] - M[(b, s)][m] for s in SEEDS])
        sd = d.std(ddof=1)
        half = tcrit * sd / np.sqrt(3)
        t, p = stats.ttest_rel([M[(a, s)][m] for s in SEEDS], [M[(b, s)][m] for s in SEEDS])
        print(f"  {NAMES[a]:20s} - {NAMES[b]:16s} {d.mean():+6.2f} pp  CI [{d.mean()-half:+6.2f}, {d.mean()+half:+6.2f}]  p={p:.3f}")
        diff_rows.append({"metric": m, "a": NAMES[a], "b": NAMES[b], "diff_pp": d.mean(),
                          "ci_lo": d.mean() - half, "ci_hi": d.mean() + half, "p": p})

print("\n== seed-blocked repeated-measures ANOVA across the 4 distinct rates (k1,k5,k10,native29) ==")
rates = ["k1", "k5", "k10", "native29"]
for m in ("accuracy", "macro_f1", "movement_class_acc"):
    Y = np.array([[M[(l, s)][m] for l in rates] for s in SEEDS])  # seeds x rates
    n, k = Y.shape
    gm = Y.mean()
    ss_rate = n * ((Y.mean(0) - gm) ** 2).sum()
    ss_seed = k * ((Y.mean(1) - gm) ** 2).sum()
    ss_tot = ((Y - gm) ** 2).sum()
    ss_err = ss_tot - ss_rate - ss_seed
    df_rate, df_err = k - 1, (k - 1) * (n - 1)
    F = (ss_rate / df_rate) / (ss_err / df_err)
    p = 1 - stats.f.cdf(F, df_rate, df_err)
    print(f"  {m:20s} F({df_rate},{df_err})={F:5.2f} p={p:.3f}   seed-to-seed sd (within rate)="
          f"{np.sqrt(np.mean([Y[:, j].var(ddof=1) for j in range(k)])):.2f} pp; "
          f"spread of rate means={Y.mean(0).max()-Y.mean(0).min():.2f} pp")

p0 = 0.87
print(f"\nbinomial SE of one model's accuracy on 1511 windows ~ {np.sqrt(p0*(1-p0)/1511)*100:.2f} pp")

out = Path("/home/mfeyz/Work/semg-workspace/semg-gesture-poc/.claude/worktrees/fusion-cycles/host/artifacts")
with open(out / "sampling_rate_hypothesis_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
with open(out / "sampling_rate_hypothesis_paired.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(diff_rows[0].keys()))
    w.writeheader()
    w.writerows(diff_rows)
