# Buckling ML Benchmark

An honest scientific-ML comparison on a reduced bistable-front problem. It benchmarks a finite-difference reference, a physics-informed MLP, and a Fourier spectral operator using held-out parameters, measured training time, inference latency, and relative error.

> “Buckling” here is an interpretation of the two stable scalar states. The governing equation is biased Allen–Cahn reaction–diffusion, not a geometrically exact structural model.

```bash
uv sync --extra dev
uv run buckling-ml --output artifacts
```

![Measured comparison](docs/assets/comparison.png)

## Measured results

Seeded CPU training for 120 epochs produced:

| Method | Held-out relative L2 error | Training time |
|---|---:|---:|
| Finite difference reference | 0% by definition | none |
| Physics-informed MLP | **0.43%** | 0.64 s |
| Spectral operator | **31.48%** | 0.41 s |

The spectral model is a meaningful negative result: its compact diagonal Fourier parameterization is fast but too restrictive for accurate state-dependent reaction dynamics. The benchmark preserves that failure instead of hiding it with selective tuning.

## Design

- Identical seeded synthetic trajectories for learned methods
- Physics-informed loss includes the discrete PDE update residual
- Spectral operator learns complex Fourier-mode multipliers
- Held-out diffusion and bias combinations measure interpolation
- Results are generated, never hand-entered

## Limitations

The first release measures one-step prediction, not long-horizon rollout stability. The finite-difference row is the data-generating reference, so its zero error is definitional. The compact networks favor reproducible CPU CI over state-of-the-art tuning.
