"""Make the charts for the presentation from the logs and results of steps 2-5.

Usage (after RUN_IN_COLAB.ipynb has finished):  python make_figures.py
Writes PNG files to figures/. Charts whose inputs are missing are skipped.
"""
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
INK, ACC, GREY = "#1a1a1a", "#e4572e", "#9aa0a6"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=180)
    plt.close(fig)
    print("wrote figures/" + name)


# 1. Training curve of the baseline model
log = os.path.join(ROOT, "02_Small_MT_Model", "checkpoints", "baseline_log.csv")
if os.path.exists(log):
    rows = read_csv(log)
    ep = [int(r["epoch"]) for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(ep, [float(r["train_loss"]) for r in rows], color=GREY, label="training")
    ax[0].plot(ep, [float(r["valid_loss"]) for r in rows], color=INK, label="validation")
    ax[0].set(title="Loss (lower is better)", xlabel="epoch"); ax[0].legend(frameon=False)
    ax[1].plot(ep, [float(r["valid_chrF"]) for r in rows], color=ACC, marker="o")
    ax[1].set(title="Validation chrF (higher is better)", xlabel="epoch")
    save(fig, "1_training_curve.png")

# 2. Synthetic data experiment
results = {}
for path in glob.glob(os.path.join(ROOT, "02_Small_MT_Model", "results", "*.json")):
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    if "@" in r.get("name", ""):
        system, testset = r["name"].split("@")
        results.setdefault(system, {})[testset] = r["chrF"]
order = [s for s in ["baseline", "templates", "backtranslation", "both"] if s in results]
if order:
    labels = {"baseline": "Baseline", "templates": "+ templates", "backtranslation": "+ back-\ntranslation",
              "both": "+ both"}
    tests = [t for t in ["test", "templates"] if any(t in results[s] for s in order)]
    fig, axes = plt.subplots(1, len(tests), figsize=(5.2 * len(tests), 3.8), squeeze=False)
    for ax, t in zip(axes[0], tests):
        vals = [results[s].get(t, 0) for s in order]
        bars = ax.bar([labels[s] for s in order], vals, color=[GREY] + [ACC] * (len(order) - 1))
        ax.bar_label(bars, fmt="%.1f")
        ax.set(title={"test": "General test set", "templates": "Simple everyday sentences"}[t], ylabel="chrF")
    save(fig, "2_synthetic_data.png")

# 3. DPO: validation chrF and output length during training
runs = {"Pure DPO": "dpo_log.csv", "DPO + likelihood": "dpo_sft_log.csv"}
found = {k: os.path.join(ROOT, "04_RLHF_DPO", "checkpoints", v) for k, v in runs.items()}
found = {k: v for k, v in found.items() if os.path.exists(v)}
if found:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for (name, path), col in zip(found.items(), [ACC, INK]):
        rows = read_csv(path)
        st = [int(r["step"]) for r in rows]
        ax[0].plot(st, [float(r["valid_chrF"]) for r in rows], color=col, marker="o", label=name)
        ax[1].plot(st, [float(r["length_ratio"]) for r in rows], color=col, marker="o", label=name)
    ax[0].set(title="Validation chrF", xlabel="DPO step"); ax[0].legend(frameon=False)
    ax[1].axhline(1.0, color=GREY, ls="--", lw=1)
    ax[1].set(title="Output length / reference length", xlabel="DPO step")
    save(fig, "3_dpo_training.png")

# 4. Safety checks
summary = os.path.join(ROOT, "05_AI_Safety", "safety_report.json")
if os.path.exists(summary):
    with open(summary) as f:
        by_name = {r["name"].split("@")[0]: r for r in json.load(f) if r["split"] == "test"}
    names = {"baseline": "Baseline", "both": "+ synthetic data", "dpo": "+ DPO", "dpo_sft": "+ DPO + likelihood"}
    rows = [dict(by_name[k], label=v) for k, v in names.items() if k in by_name]
    colors = [GREY, INK, ACC, "#f2a541"]
    checks = ["repetition", "too_short", "too_long", "number_error", "untranslated"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = 0.8 / max(1, len(rows))
    for i, r in enumerate(rows):
        xs = [j + i * w for j in range(len(checks))]
        ax.bar(xs, [r[c] for c in checks], width=w, label=r["label"], color=colors[i % len(colors)])
    ax.set_xticks([j + w * (len(rows) - 1) / 2 for j in range(len(checks))], [c.replace("_", " ") for c in checks])
    ax.set(ylabel="% of test sentences", title="Safety problems per model (lower is better)")
    ax.legend(frameon=False, fontsize=10)
    save(fig, "4_safety.png")
