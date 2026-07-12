from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .models import PhysicsInformedMLP, SpectralOperator, physics_loss
from .solver import dataset, step


def train(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, epochs: int = 120) -> float:
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    start = time.perf_counter()
    for _ in range(epochs):
        opt.zero_grad()
        loss = physics_loss(model, x, y)
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
    return time.perf_counter() - start


def run(output: Path, epochs: int = 120) -> dict[str, dict[str, float]]:
    torch.manual_seed(11)
    np.random.seed(11)
    output.mkdir(parents=True, exist_ok=True)
    x, y = dataset()
    split = int(0.8 * len(x))
    xt = torch.tensor(x, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    results = {}
    for name, model in {
        "pinn": PhysicsInformedMLP(),
        "spectral_operator": SpectralOperator(),
    }.items():
        elapsed = train(model, xt[:split], yt[:split], epochs)
        with torch.no_grad():
            pred = model(xt[split:])
            error = float(
                torch.linalg.vector_norm(pred - yt[split:]) / torch.linalg.vector_norm(yt[split:])
            )
        start = time.perf_counter()
        model(xt[split:])
        latency = (time.perf_counter() - start) * 1000 / len(xt[split:])
        results[name] = {
            "relative_l2": error,
            "training_seconds": elapsed,
            "latency_ms_per_sample": latency,
        }
    reference = y[split]
    start = time.perf_counter()
    step(reference, float(x[split, -2]), float(x[split, -1]))
    reference_latency = (time.perf_counter() - start) * 1000
    results["finite_difference"] = {
        "relative_l2": 0.0,
        "training_seconds": 0.0,
        "latency_ms_per_sample": reference_latency,
    }
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    names = ["PINN", "Spectral operator"]
    vals = [results["pinn"]["relative_l2"], results["spectral_operator"]["relative_l2"]]
    ax.bar(names, vals, color=["#62d6ad", "#f4b860"])
    ax.set_ylabel("one-step relative L2 error")
    ax.set_title("Learned solver accuracy (held-out parameters)", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(output / "comparison.png", dpi=170)
    plt.close(fig)
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("artifacts"))
    p.add_argument("--epochs", type=int, default=120)
    a = p.parse_args()
    print(json.dumps(run(a.output, a.epochs), indent=2))


if __name__ == "__main__":
    main()
