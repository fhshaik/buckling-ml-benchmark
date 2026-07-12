from __future__ import annotations

from typing import cast

import torch
from torch import nn


class PhysicsInformedMLP(nn.Module):
    """One-step predictor trained with data and discrete PDE residual losses."""

    def __init__(self, points: int = 64) -> None:
        super().__init__()
        self.points = points
        self.net = nn.Sequential(
            nn.Linear(points + 2, 96),
            nn.Tanh(),
            nn.Linear(96, 96),
            nn.Tanh(),
            nn.Linear(96, points),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.net(x))


class SpectralOperator(nn.Module):
    """Resolution-aware Fourier operator with learned complex mode multipliers."""

    def __init__(self, points: int = 64, modes: int = 12) -> None:
        super().__init__()
        self.points = points
        self.modes = modes
        self.weights = nn.Parameter(torch.randn(modes, dtype=torch.cfloat) * 0.02)
        self.bias_net = nn.Linear(2, points)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        state = x[:, : self.points]
        params = x[:, self.points :]
        spectrum = torch.fft.rfft(state)
        out = torch.zeros_like(spectrum)
        out[:, : self.modes] = spectrum[:, : self.modes] * self.weights
        return cast(
            torch.Tensor, state + torch.fft.irfft(out, n=self.points) + self.bias_net(params)
        )


def physics_loss(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, weight: float = 0.2
) -> torch.Tensor:
    pred = model(x)
    data = torch.mean((pred - y) ** 2)
    state = x[:, :-2]
    d = x[:, -2, None]
    h = x[:, -1, None]
    dx = 20 / (state.shape[1] - 1)
    dt = 0.002
    lap = (state[:, 2:] - 2 * state[:, 1:-1] + state[:, :-2]) / dx**2
    target = state[:, 1:-1] + dt * (d * lap + state[:, 1:-1] - state[:, 1:-1] ** 3 + h)
    residual = torch.mean((pred[:, 1:-1] - target) ** 2)
    return data + weight * residual
