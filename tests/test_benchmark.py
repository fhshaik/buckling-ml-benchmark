from pathlib import Path

import numpy as np
import torch

from buckling_ml.benchmark import run
from buckling_ml.models import PhysicsInformedMLP, SpectralOperator, physics_loss
from buckling_ml.solver import dataset, initial_condition, step, trajectory


def test_solver_is_stable() -> None:
    u = initial_condition(64)
    nxt = step(u, 1.0, 0.2)
    assert np.isfinite(nxt).all() and nxt.shape == (64,)
    assert trajectory(1.0, 0.2, steps=3).shape == (4, 64)


def test_dataset_is_reproducible() -> None:
    a, b = dataset(samples=2, steps=2)
    c, d = dataset(samples=2, steps=2)
    assert np.array_equal(a, c) and np.array_equal(b, d)


def test_models_and_physics_loss() -> None:
    x, y = dataset(samples=1, steps=2)
    xt = torch.tensor(x, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    for model in (PhysicsInformedMLP(), SpectralOperator()):
        assert model(xt).shape == yt.shape
        assert float(physics_loss(model, xt, yt).detach()) >= 0


def test_smoke_benchmark_writes_real_artifacts(tmp_path: Path) -> None:
    result = run(tmp_path, epochs=2)
    assert result["pinn"]["relative_l2"] > 0
    assert (tmp_path / "results.json").exists()
    assert (tmp_path / "comparison.png").stat().st_size > 5000
