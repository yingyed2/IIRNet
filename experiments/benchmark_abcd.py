import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import signal

from compare_myw_mlp import EPS, fit_myw, magnitude_mse, response_db
from experiments.refine_abcd import prepare
from experiments.sweep_abcd import MODELS, ROOT
from iirnet import signal as dsp
from iirnet.mlp import MLPModel


def refine_batch(model, initial, target, cap=4000, tol=0.01):
    """One Adam fit per row. Record each row's own best filter and stopping step."""
    if cap < 100 or tol < 0:
        raise ValueError("Need at least 100 updates and a nonnegative tolerance")
    raw = initial.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([raw], lr=0.01)
    n, device = len(raw), raw.device
    curve = torch.empty((cap + 1, n), device=device, dtype=torch.float64)
    best = curve.new_full((n,), float("inf"))
    best_raw = raw.detach().clone()
    stops = torch.full((n,), cap + 1, dtype=torch.long, device=device)
    valid = torch.ones(n, dtype=torch.bool, device=device)
    if raw.is_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(cap + 1):
        sos, (_, poles, _) = model.decode_filter(raw)
        _, h = dsp.sosfreqz(sos, worN=target.shape[1])
        db = 20 * torch.log10(dsp.mag(h) + EPS)
        mse = (db - target).square().mean(dim=1)
        with torch.no_grad():
            err = mse.double().sqrt()
            valid &= torch.isfinite(err) & (poles.abs().amax(1) < 1)
            valid &= torch.isfinite(sos).all(dim=(1, 2))
            if step == 50:
                at50 = err.clone()
            better = (stops > step) & (err < best)
            best_raw = torch.where(better[:, None], raw, best_raw)
            best = torch.where(better, err, best)
            curve[step] = best
            if step >= 100:
                hit = (stops > step) & (curve[step - 50] - best < tol)
                stops = torch.where(hit, step, stops)
            live = stops > step
            if step == cap or (step >= 100 and step % 10 == 0 and not live.any()):
                curve[step + 1:] = best
                break
        opt.zero_grad()
        (mse * live).sum().backward()
        opt.step()
        with torch.no_grad():
            # Adam has momentum even when a gradient is zero.
            raw.copy_(torch.where(live[:, None], raw, best_raw))

    if raw.is_cuda:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if not valid.all():
        raise ValueError("Invalid error or unstable filter in batch")
    sos, (_, poles, _) = model.decode_filter(best_raw)
    return dict(curve=curve.T.cpu().numpy(), at50=at50.cpu().numpy(),
                steps=stops.clamp(max=cap).cpu().numpy(), capped=(stops > cap).cpu().numpy(),
                radius=poles.abs().amax(1).cpu().numpy(), sos=sos.cpu().numpy(), seconds=seconds)


def myw(model, sos):
    points = model.hparams.num_points
    w, h = signal.sosfreqz(sos, worN=points)
    try:
        fit, ms, radius = fit_myw(sos, np.abs(h), points, model.hparams.model_order)
        floor = 20 * np.log10(np.sqrt(EPS) + EPS)
        error = magnitude_mse(response_db(fit, w), response_db(sos, w), floor)
        return np.sqrt(error), radius, ms
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        print("MYW failed:", exc)
        return np.nan, np.nan, np.nan


def run_batch(model, data, keys, device):
    # The CPU initializer and random seeds match the single-filter experiment.
    items, baseline = [], []
    for family, i in keys:
        sos = data[family][i].astype(np.float64)
        items.append(prepare(model, sos, 14 + 1_000_000 * "ABCD".index(family) + i))
        baseline.append(myw(model, sos))
    result = {"myw": np.asarray(baseline)}
    target = torch.cat([t for t, _ in items]).to(device)
    for name in ("MLP", "random"):
        raw = torch.cat([starts[name] for _, starts in items]).to(device)
        fit = refine_batch(model, raw, target)
        result.update({name + "_" + key: value for key, value in fit.items()})
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def report(out, keys, batches):
    data = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]
            if not k.endswith(("_seconds", "_sos"))}
    methods = ("MLP", "random")
    rows, summary = [], []
    for j, (family, i) in enumerate(keys):
        err, radius, ms = data["myw"][j]
        for m in methods:
            curve = data[m + "_curve"][j]
            rows.append(dict(family=family, example=i, start=m, step0_db=curve[0],
                             step50_db=data[m + "_at50"][j], best_through50_db=curve[50],
                             best_db=curve[-1],
                             best_step=curve.argmin(), stop_step=data[m + "_steps"][j],
                             reason="cap" if data[m + "_capped"][j] else "plateau",
                             max_pole_radius=data[m + "_radius"][j],
                             myw_db=err, myw_radius=radius, myw_ms=ms))
    write_csv(out / "per_filter.csv", rows)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True, layout="constrained")
    valid = np.isfinite(data["myw"][:, 0]) & (data["myw"][:, 1] < 1)
    for family, ax in zip("ABCD", axes.flat):
        group = np.array([f == family for f, _ in keys])
        use = group & valid
        print(f"\nFamily {family} | {use.sum()}/{group.sum()} paired stable MYW fits")
        ax.set_title(f"Family {family} (n={use.sum()})")
        if not use.any():
            ax.text(0.5, 0.5, "No stable MYW fits", ha="center")
            continue
        errors = {"Plain MLP": data["MLP_curve"][use, 0],
                  "MLP at 50": data["MLP_at50"][use], "Random at 50": data["random_at50"][use],
                  "MLP best thru 50": data["MLP_curve"][use, 50],
                  "Random best thru 50": data["random_curve"][use, 50],
                  "MLP best": data["MLP_curve"][use, -1],
                  "Random best": data["random_curve"][use, -1], "MYW": data["myw"][use, 0]}
        print("Method                Pooled dB   Median dB   p95 dB")
        for label, values in errors.items():
            pooled = np.sqrt(np.mean(values**2))
            median, p95 = np.percentile(values, [50, 95])
            print(f"{label:20} {pooled:10.4f} {median:11.4f} {p95:8.4f}")
            summary.append(dict(family=family, method=label, paired=len(values),
                                mse_db2=np.mean(values**2), pooled_rmse_db=pooled,
                                median_rmse_db=median, p95_rmse_db=p95,
                                wins_vs_myw=(values < errors["MYW"]).sum() if label != "MYW" else "",
                                median_steps="", capped=""))
            if label in ("MLP best", "Random best"):
                m = "MLP" if label == "MLP best" else "random"
                summary[-1].update(median_steps=np.median(data[m + "_steps"][use]),
                                   capped=data[m + "_capped"][use].sum())
        for m in methods:
            stops = data[m + "_steps"][use]
            caps = data[m + "_capped"][use].sum()
            print(f"{m} start: median {np.median(stops):g} steps, {caps}/{len(stops)} capped")
            ax.plot(np.median(data[m + "_curve"][use], axis=0),
                    label="MLP start" if m == "MLP" else "Random start", lw=2.2)
        ax.axhline(np.median(errors["MYW"]), color="black", ls="--", label="Modified Yule-Walker")
        ax.axvline(50, color="0.45", ls=":", label="Previous 50-step limit")
        ax.set_xscale("symlog", linthresh=50)
        ax.set(xlim=(0, 4000), yscale="log")
        ticks = [0, 25, 50, 100, 200, 500, 1000, 2000, 4000]
        ax.set_xticks(ticks, list(map(str, ticks)))
        ax.grid(alpha=0.2, which="both")
    if summary:
        write_csv(out / "summary.csv", summary)
        handles, labels = next(ax for ax in axes.flat if ax.lines).get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncols=4, frameon=False)
    fig.supxlabel("Gradient steps (log scale after 50, best result retained after stopping)")
    fig.supylabel("Median best-so-far RMSE (dB, log scale)")
    fig.savefig(out / "convergence.png", dpi=180)
    plt.close(fig)
    for m in methods:
        seconds = sum(float(b[m + "_seconds"]) for b in batches)
        print(f"{m} refinement: {seconds:.2f} s for {len(keys)} targets in batches")
    print("Saved results in", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, help="Default: best A-D validation model")
    parser.add_argument("--filters", type=Path, default=Path("results/final/validation/cd_3x64/filters.npz"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--limit", type=int, default=1, help="Targets per family")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check your virtual environment.")
    if args.checkpoint is None:
        if not (ROOT / "pareto.csv").is_file():
            parser.error("Wait for pareto.csv or specify --checkpoint")
        with (ROOT / "pareto.csv").open(newline="") as f:
            ranks = {r["model"]: float(r["mse_db2"]) for r in csv.DictReader(f)}
        if set(ranks) != {f"{d}x{w}" for d, w in MODELS} or not np.isfinite(list(ranks.values())).all():
            parser.error("Incomplete architecture sweep")
        args.checkpoint = ROOT / ("final_abcd_" + min(ranks, key=ranks.get)) / "best.ckpt"
    print(f"Checkpoint: {args.checkpoint} | refinement: {args.device}")
    torch.set_num_threads(1)
    model = MLPModel.load_from_checkpoint(str(args.checkpoint), map_location="cpu")
    model.eval().requires_grad_(False)
    with np.load(args.filters) as saved:
        data = {f: saved[f] for f in "ABCD"}
    if args.batch_size < 1 or not 1 <= args.limit <= min(map(len, data.values())):
        parser.error("Check --batch-size and --limit against the saved filters")
    keys = [(f, i) for i in range(args.limit) for f in "ABCD"]
    out = args.output
    cache = out / "batches"
    cache.mkdir(parents=True, exist_ok=True)
    settings = dict(vars(args), cap=4000, tol_db=0.01, window=50, min_steps=100, lr=0.01)
    for name, path in [("checkpoint", args.checkpoint), ("filters", args.filters)]:
        settings[name + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    config = json.dumps(settings, default=str, indent=2)
    manifest = out / "run.json"
    if manifest.exists() and manifest.read_text() != config:
        parser.error("This output has different settings. Use a fresh --output folder.")
    manifest.write_text(config)
    batches = []
    for start in range(0, len(keys), args.batch_size):
        path = cache / f"{start:06d}.npz"
        block = keys[start:start + args.batch_size]
        if not path.exists():
            print(f"Fitting targets {start+1}-{start+len(block)} of {len(keys)}")
            result = run_batch(model, data, block, args.device)
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **result)
            temp.replace(path)
        with np.load(path) as saved:
            batches.append(dict(saved))
        print(f"Complete: {start + len(block)}/{len(keys)}", flush=True)
    report(out, keys, batches)


if __name__ == "__main__":
    main()
