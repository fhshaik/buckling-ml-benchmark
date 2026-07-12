from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def initial_condition(points: int) -> Array:
    x = np.linspace(-10, 10, points)
    return -np.tanh(x / 1.5)


def step(u: Array, diffusion: float, bias: float, dt: float = 0.002) -> Array:
    dx = 20 / (len(u) - 1)
    out = u.copy()
    lap = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
    out[1:-1] = u[1:-1] + dt * (diffusion * lap + u[1:-1] - u[1:-1] ** 3 + bias)
    out[0], out[-1] = 1.0, -1.0
    return out


def trajectory(diffusion: float, bias: float, points: int = 64, steps: int = 100) -> Array:
    states = [initial_condition(points)]
    for _ in range(steps):
        states.append(step(states[-1], diffusion, bias))
    return np.asarray(states)


def dataset(
    samples: int = 24, points: int = 64, steps: int = 20, seed: int = 7
) -> tuple[Array, Array]:
    rng = np.random.default_rng(seed)
    xs = []
    ys = []
    for _ in range(samples):
        d = float(rng.uniform(0.4, 1.6))
        h = float(rng.uniform(0.1, 0.3))
        states = trajectory(d, h, points, steps)
        for state, next_state in zip(states[:-1], states[1:], strict=True):
            xs.append(np.concatenate([state, [d, h]]))
            ys.append(next_state)
    return np.asarray(xs), np.asarray(ys)
