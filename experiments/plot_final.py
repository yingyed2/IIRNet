import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy import signal

from compare_myw_mlp import EPS, fit_myw
from experiments.refine_abcd import prepare
from iirnet.mlp import MLPModel

ROOT = Path("results/final/refinement/test1000")
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

assert EPS == 1e-8, "Check magnitude floor consistency"

families = list("ABCD")
methods = ["Plain MLP", "MYW", "Random best", "MLP best"]
labels = ["Plain MLP", "MYW", "Random + GD", "MLP + GD"]

with (ROOT / "summary.csv").open() as f:
    rows = list(csv.DictReader(f))

data = {(r["family"], r["method"]): r for r in rows}

# Figure 1: Final pooled RMSE comparison
x = np.arange(4)
width = 0.19

fig, ax = plt.subplots(figsize=(9, 5))

for i, method in enumerate(methods):
    values = [
        float(data[f, method]["pooled_rmse_db"])
        for f in families
    ]
    ax.bar(
        x + (i - 1.5) * width,
        values, width, label=labels[i]
    )

ax.set_xticks(x, families)
ax.set_xlabel("Filter family")
ax.set_ylabel("Pooled RMSE (dB)")
ax.set_yscale("log")
ax.set_title("Final Accuracy Comparison")
ax.legend()
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "accuracy_comparison.png", dpi=200)
plt.close(fig)

# Figure 2: Optimization step comparison
fig, ax = plt.subplots(figsize=(8, 5))

for i, method in enumerate(["MLP best", "Random best"]):
    values = [
        float(data[f, method]["median_steps"])
        for f in families
    ]
    bars = ax.bar(
        x + (i - 0.5) * 0.35,
        values, 0.35,
        label=["MLP start", "Random start"][i]
    )
    ax.bar_label(bars, fmt="%.0f")

ax.set_xticks(x, families)
ax.set_xlabel("Filter family")
ax.set_ylabel("Median gradient steps")
ax.set_title("Optimization Cost by Initialization")
ax.legend()
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "optimization_steps.png", dpi=200)
plt.close(fig)

# Figure 3: Representative frequency responses
with (ROOT / "per_filter.csv").open() as f:
    filters = list(csv.DictReader(f))

config = json.loads((ROOT / "run.json").read_text())
batch_size = config["batch_size"]

model = MLPModel.load_from_checkpoint(
    config["checkpoint"], map_location="cpu"
)
model.eval().requires_grad_(False)

points = model.hparams.num_points
floor = 20 * np.log10(np.sqrt(EPS) + EPS)

fig, axes = plt.subplots(
    2, 2, figsize=(11, 7), sharex=True
)

def response(sos):
    w, h = signal.sosfreqz(sos, worN=points)
    db = 20 * np.log10(np.abs(h) + EPS)
    return w / np.pi, np.maximum(db, floor)

with np.load(config["filters"]) as targets:
    for j, family in enumerate(families):
        ax = axes.flat[j]

        # Select a target near the median hybrid error
        group = [
            r for r in filters
            if r["family"] == family
            and r["start"] == "MLP"
        ]
        median = np.median([
            float(r["best_db"]) for r in group
        ])
        chosen = min(
            group,
            key=lambda r: abs(float(r["best_db"]) - median)
        )
        i = int(chosen["example"])
        target = targets[family][i].astype(np.float64)

        # Retrieve saved optimized coefficients
        index = 4 * i + j
        batch_start = index // batch_size * batch_size
        local = index - batch_start

        with np.load(
            ROOT / "batches" / f"{batch_start:06d}.npz"
        ) as batch:
            hybrid = batch["MLP_sos"][local]
            random = batch["random_sos"][local]

        # Recover plain MLP and MYW predictions
        _, starts = prepare(model, target, 14 + j*1000000 + i)

        with torch.no_grad():
            plain, _ = model.decode_filter(starts["MLP"])
            plain = plain[0].cpu().numpy()

        _, h = signal.sosfreqz(target, worN=points)
        myw, _, _ = fit_myw(
            target, np.abs(h), points,
            model.hparams.model_order
        )

        for name, sos in [
            ("Plain MLP", plain),
            ("MYW", myw),
            ("Random + GD", random),
            ("MLP + GD", hybrid),
        ]:
            w, db = response(sos)
            ax.plot(w, db, label=name, alpha=0.85)

        w, db = response(target)
        ax.plot(w, db, "k--", label="Target", linewidth=1.8)

        ax.set_title(f"Family {family} | Example {i}")
        ax.grid(alpha=0.25)

handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=5)
fig.supxlabel("Normalized frequency (×π rad/sample)")
fig.supylabel("Magnitude (dB)")
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(OUT / "frequency_responses.png", dpi=200)
plt.close(fig)

print("Saved final figures to", OUT)
