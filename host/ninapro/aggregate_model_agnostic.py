"""Aggregate the model-agnostic sEMG-reduction study (CNN / TCN / RF, S1 + S2).

Test split, int8 for the NNs. Seeds 1337-1339 for every cell. Macro F1 is
recomputed from the confusion matrices so all families use the same formula.
Writes per-seed and summary CSVs plus a markdown summary to
artifacts/model_agnostic/.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .classical import macro_f1
from .utils import pkg_root

SEEDS = (1337, 1338, 1339)
SUBJECTS = (1, 2)
RATES = {1: 2000, 2: 1000, 4: 500}
MODS = ("semg", "fusion")
MAIN_ARTIFACTS = Path("/home/mfeyz/Work/semg-workspace/semg-gesture-poc/host/artifacts")


def _metrics_file(d: Path, prefix: str) -> Path:
    hits = [p for p in d.glob(f"{prefix}*.json") if not p.stem.endswith("_val")]
    if len(hits) != 1:
        raise FileNotFoundError(f"{d}: expected one {prefix}*.json, got {hits}")
    return hits[0]


def metrics_path(art: Path, family: str, subj: int, mod: str, ks: int, seed: int) -> Path:
    if family == "cnn":
        if subj == 1 and mod == "fusion" and ks == 1 and seed != 1340:
            # 2 kHz fusion CNN runs of S1 come from the IMU-rate sweep (same config, k=10).
            base = MAIN_ARTIFACTS if seed == 1337 else MAIN_ARTIFACTS / f"seed{seed}"
            return base / "metrics_model_fusion_k10_int8.json"
        root = art / ("emg_rate" if subj == 1 else "emg_rate_subj2")
        return _metrics_file(root / f"{mod}_s{ks}" / f"seed{seed}", "metrics_model_")
    d = art / "model_agnostic" / family / f"subj{subj}" / f"{mod}_s{ks}" / f"seed{seed}"
    return _metrics_file(d, "metrics_rf_" if family == "rf" else "metrics_model_")


def main() -> None:
    art = pkg_root() / "artifacts"
    out = art / "model_agnostic"
    rows = []
    for family in ("cnn", "tcn", "rf"):
        for subj in SUBJECTS:
            for mod in MODS:
                for ks in RATES:
                    for seed in SEEDS:
                        try:
                            p = metrics_path(art, family, subj, mod, ks, seed)
                            m = json.loads(p.read_text())
                        except (FileNotFoundError, OSError):
                            continue  # run not finished yet
                        cm = np.asarray(m["confusion_matrix"])
                        rows.append(dict(family=family, subject=subj, modality=mod, emg_fs=RATES[ks],
                                         seed=seed, accuracy=float(np.trace(cm) / cm.sum()),
                                         macro_f1=macro_f1(cm), n=int(cm.sum()), path=str(p)))
    with open(out / "per_seed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def get(fam, s, mod, fs, key):
        return {r["seed"]: r[key] * 100 for r in rows
                if (r["family"], r["subject"], r["modality"], r["emg_fs"]) == (fam, s, mod, fs)}

    def fmt(v):
        a = np.array(list(v.values()))
        if len(a) == 0:
            return "–"
        sd = f" ± {a.std(ddof=1):.2f}" if len(a) > 1 else ""
        n = f" (n={len(a)})" if len(a) < len(SEEDS) else ""
        return f"{a.mean():.2f}{sd}{n}"

    md = ["# Model-agnostic sEMG reduction (test, mean ± sd over 3 seeds)", ""]
    summary = []
    for key, label in (("accuracy", "Accuracy %"), ("macro_f1", "Macro F1 %")):
        md += [f"## {label}", "",
               "| Family | Subj | sEMG 2k | sEMG 1k | sEMG 500 | Fusion 2k | Fusion 1k | Fusion 500 | Δ F1k−S2k | Δ F500−S2k |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for fam in ("cnn", "tcn", "rf"):
            for s in SUBJECTS:
                cells = []
                ref = get(fam, s, "semg", 2000, key)
                for mod in MODS:
                    for fs in (2000, 1000, 500):
                        v = get(fam, s, mod, fs, key)
                        cells.append(fmt(v))
                        a = np.array(list(v.values()))
                        summary.append(dict(metric=key, family=fam, subject=s, modality=mod, emg_fs=fs, n=len(a),
                                            mean=a.mean() if len(a) else np.nan,
                                            sd=a.std(ddof=1) if len(a) > 1 else np.nan))
                deltas = []
                for fs in (1000, 500):
                    v = get(fam, s, "fusion", fs, key)
                    common = sorted(set(v) & set(ref))  # paired by seed
                    d = np.array([v[k] - ref[k] for k in common])
                    deltas.append(f"{d.mean():+.2f} ({(d > 0).sum()}/{len(d)} > 0)" if len(d) else "–")
                md.append(f"| {fam.upper()} | S{s} | " + " | ".join(cells + deltas) + " |")
        md.append("")
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
