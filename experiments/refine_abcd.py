import argparse
import math
import time

import numpy as np
import torch
from scipy import signal

from compare_myw_mlp import EPS
from iirnet.loss import LogMagTargetFrequencyLoss
from iirnet.mlp import MLPModel


def prepare(model, sos, seed):
    _, h = signal.sosfreqz(
        sos.astype(np.float64),
        worN=model.hparams.num_points
    )

    db = 20 * np.log10(np.abs(h) + EPS)
    x = torch.tensor(
        np.clip(db, -128, 128) / 128,
        dtype=torch.float32
    )[None]

    # MLP initialization
    with torch.no_grad():
        mlp = model.predict_raw(x)

    # Random initialization with unit gain
    rng = torch.Generator().manual_seed(seed)
    random = torch.randn(mlp.shape, generator=rng)
    random[0, 0] = -math.log(99)

    # Match the evaluation floor used in the ABCD comparison
    floor = 20 * np.log10(np.sqrt(EPS) + EPS)
    target = torch.tensor(
        np.maximum(db, floor),
        dtype=mlp.dtype
    )[None]

    return target, {"MLP": mlp, "random": random}


def refine(model, initial, target, max_steps=2000, tol_db=0.01):
    """Fit one target and retain the best filter encountered."""

    if max_steps < 100 or tol_db < 0:
        raise ValueError("Need at least 100 updates and a nonnegative tolerance")

    raw = initial.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([raw], lr=0.01)
    loss_fn = LogMagTargetFrequencyLoss()

    errors = []
    best_curve = []
    best = math.inf

    start = time.perf_counter()

    for step in range(max_steps + 1):

        # Convert raw parameters into filter coefficients
        sos, (_, poles, _) = model.decode_filter(raw)

        # Calculate frequency response error
        loss = loss_fn(sos, target)
        rmse = math.sqrt(loss.item())
        radius = poles.detach().abs().max().item()

        if not (math.isfinite(rmse) and radius < 1
                and torch.isfinite(sos).all()):
            raise ValueError(f"Invalid filter or error at step {step}")

        errors.append(rmse)

        # Retain the best filter encountered
        if rmse < best:
            best = rmse
            best_step = step
            best_radius = radius
            best_sos = sos.detach().clone()

        best_curve.append(best)

        # Stop when improvement becomes negligible
        if step >= 100 and best_curve[step - 50] - best < tol_db:
            reason = "plateau"
            break

        # Maximum iteration limit
        if step == max_steps:
            reason = "cap"
            break

        # Update the filter parameters
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    elapsed = 1000 * (time.perf_counter() - start)

    info = dict(
        steps=step,
        reason=reason,
        best_step=best_step,
        best_rmse_db=best,
        max_pole_radius=best_radius,
        refine_ms=elapsed
    )

    return info, errors, best_sos


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/update3_cd_3x64.ckpt"
    )

    parser.add_argument(
        "--filters",
        default="results/final/validation/cd_3x64/filters.npz"
    )

    args = parser.parse_args()

    torch.set_num_threads(1)

    model = MLPModel.load_from_checkpoint(
        args.checkpoint, map_location="cpu"
    )

    model.eval().requires_grad_(False)

    print("Target 0 per family | RMSE in dB | refinement time in ms")
    print("Fam Start      Step0   Step50     Best  Best@  Stop@  Reason    |p|max      ms")

    with np.load(args.filters) as saved:
        for i, family in enumerate("ABCD"):

            target, starts = prepare(
                model,
                saved[family][0],
                14 + i * 1_000_000
            )

            for name, initial in starts.items():
                r, e, _ = refine(model, initial, target)

                print(
                    f"{family:3} {name:6} {e[0]:8.4f} {e[50]:8.4f} "
                    f"{r['best_rmse_db']:8.4f} {r['best_step']:6} "
                    f"{r['steps']:6}  {r['reason']:8} "
                    f"{r['max_pole_radius']:7.4f} {r['refine_ms']:7.0f}"
                )


if __name__ == "__main__":
    main()
