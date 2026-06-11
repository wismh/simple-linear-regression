# Simple Linear Regression

A minimal Rust implementation of simple linear regression trained with stochastic gradient descent (SGD). The program generates a synthetic dataset, fits a line `y = w·x + b` by minimizing squared error, and compares the learned weights to the closed-form least-squares solution.

![Training output](docs/screenshot.png)

## How it works

1. **Synthetic data** — `DATASET_SIZE` points are sampled with `x` drawn uniformly from `MINVALUE..MAXVALUE`. Each `y` is computed from a ground-truth line plus random noise.
2. **SGD training** — The model starts with random `w` and `b` (also from `MINVALUE..MAXVALUE`), then updates them each step using the gradient of squared error `(ŷ − y)²`. Step size is controlled by `LR`.
3. **Analytic baseline** — The same dataset is solved in closed form (normal equations) so you can verify how close SGD gets.

Training runs in epochs over the full dataset. Each step logs the current error, an exponentially smoothed loss, and the model parameters. The loop stops when the smoothed loss falls below `EXIT_THRESHOLD`.

## Configuration

| Constant | Role |
|---|---|
| `MINVALUE`, `MAXVALUE` | Range for random `x` values and initial `w`, `b` |
| `DATASET_SIZE` | Number of training points |
| `LR` | Learning rate for gradient updates |
| `EXIT_THRESHOLD` | Stop training when smoothed loss drops below this |

## Requirements

- [Rust](https://www.rust-lang.org/tools/install) (edition 2024)

## Usage

```bash
cargo run
```

At the end of a run, two lines are printed — the analytic least-squares solution and the weights learned by SGD. Exact values differ between runs because of random initialization and data sampling.

## Project layout

```
src/main.rs   — Model, dataset, training loop
docs/         — Documentation assets
```
