import csv
import math
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.sweep_abcd import MODELS, ROOT


def flops(depth, width):
    # 512 inputs, depth layers of this width, 5 sections x 6 raw outputs.
    return 2 * (512 * width + (depth - 1) * width**2 + width * 30)


def main():
    costs = {f"{d}x{w}": flops(d, w) for d, w in MODELS}
    curves = {}
    print("Estimated dense-layer FLOPs per prediction")
    for model in sorted(costs, key=costs.get):
        print(f"{model:6} {costs[model]:,}")

    if "--watch" in sys.argv:
        print("Checking for completed models every 15 seconds...")

    while True:
        for model in costs:
            folder = ROOT / f"final_abcd_{model}"
            metrics = folder / "metrics.csv"

            if model in curves or not (folder / "best.ckpt").is_file() or not metrics.is_file():
                continue

            with metrics.open(newline="") as file:
                points = [(int(r["epoch"]) + 1, float(r["dB_MSE"]))
                          for r in csv.DictReader(file) if r["dB_MSE"]]

            if not points or not all(math.isfinite(y) for _, y in points):
                raise ValueError(f"Invalid validation history for {model}")

            curves[model] = points
            print(f"{len(curves)}/{len(costs)}  {model}  {len(points)} epochs  best MSE {min(y for _, y in points):.4f}")

        if len(curves) == len(costs):
            break

        if "--watch" not in sys.argv:
            print(f"{len(curves)}/{len(costs)} finished. Use --watch to wait.")
            return

        time.sleep(15)

    # Identify the Pareto frontier.
    rows = []
    best = math.inf

    for model in sorted(costs, key=costs.get):
        epoch, mse = min(curves[model], key=lambda p: p[1])
        rows.append(dict(model=model, flops=costs[model], epochs=len(curves[model]),
                         best_epoch=epoch, mse_db2=mse, pareto=mse < best))
        best = min(best, mse)

    with (ROOT / "pareto.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Figure 1: FLOPs vs. MSE.
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")

    front = [r for r in rows if r["pareto"]]
    ax.plot([r["flops"] for r in front], [r["mse_db2"] for r in front],
            "o--", color="#00796b", ms=9, label="Pareto frontier")

    other = [r for r in rows if not r["pareto"]]
    if other:
        ax.scatter([r["flops"] for r in other], [r["mse_db2"] for r in other],
                   color="#67758a", marker="x", s=85, linewidths=2, label="Dominated")

    for r in rows:
        point = (r["flops"], r["mse_db2"])
        ax.annotate(r["model"], point, xytext=(0, 11), textcoords="offset points",
                    ha="center", weight="bold", backgroundcolor="white")

    ax.set(title="MLP inference cost and accuracy on families A–D",
           xlabel="Estimated dense-layer FLOPs per prediction",
           ylabel="Best validation MSE (dB²)")

    ax.xaxis.set_major_formatter("{x:,.0f}")
    ax.margins(x=0.07, y=0.14)
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(ROOT / "pareto.png", dpi=180)
    plt.close(fig)

    # Figure 2: Validation convergence.
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")

    for r in rows:
        x, y = zip(*curves[r["model"]])
        line, = ax.plot(x, y, label=r["model"])
        ax.plot(r["best_epoch"], r["mse_db2"], "o", color=line.get_color())

    ax.set(title="Validation error by epoch • dots mark best checkpoints",
           xlabel="Training epoch", ylabel="Validation MSE (dB², log scale)",
           yscale="log")

    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(ROOT / "validation_curves.png", dpi=180)
    plt.close(fig)

    print("Pareto frontier:", ", ".join(r["model"] for r in front))
    print("Lowest validation MSE:", min(rows, key=lambda r: r["mse_db2"])["model"])
    print("Saved figures and CSV in", ROOT)


if __name__ == "__main__":
    main()
