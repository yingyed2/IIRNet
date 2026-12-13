import csv
import os
import subprocess
import sys
from pathlib import Path


MODELS = [(1, 32), (3, 32), (5, 32), (3, 16), (3, 64)]
ROOT = Path("results/final/sweep")


def main():
    scores = {}
    for depth, width in MODELS:
        name = f"final_abcd_{depth}x{width}"
        out = ROOT / name
        if not ((out / "best.ckpt").is_file() and (out / "metrics.csv").is_file()):
            print(f"Training {name}", flush=True)
            subprocess.run([
                sys.executable, "-u", "train.py", "--experiment_name", name,
                "--model_name", "mlp", "--filter_method", "abcd",
                "--val_filters", "results/final/validation/cd_3x64/filters.npz",
                "--num_layers", str(depth), "--hidden_dim", str(width),
                "--num_points", "512", "--model_order", "10", "--max_train_order", "10",
                "--max_root_radius", "0.9", "--num_train_examples", "1000",
                "--batch_size", "32", "--lr", "0.001", "--shuffle", "--seed", "14",
                "--max_epochs", "80", "--early_stop_patience", "10", "--min_delta", "0.01",
                "--num_workers", "0", "--log_every_n_steps", "10",
                "--accelerator", os.environ.get("ACCELERATOR", "gpu"), "--devices", "1",
            ], check=True)

        with (out / "metrics.csv").open(newline="") as file:
            values = [(float(r["dB_MSE"]), int(r["epoch"]) + 1)
                      for r in csv.DictReader(file) if r["dB_MSE"]]
        mse, epoch = min(values)
        scores[name] = (mse, epoch, len(values))

    print("\nModel                Epochs   Best epoch   Validation MSE (dB^2)")
    for name, (mse, epoch, count) in scores.items():
        print(f"{name:20} {count:6} {epoch:12} {mse:20.5f}")
    winner = min(scores, key=lambda name: scores[name][0])
    print(f"Best checkpoint: {ROOT / winner / 'best.ckpt'}")


if __name__ == "__main__":
    main()
