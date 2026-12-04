# shoplearn

A Q-learning manager for the one-product shop of Lab 07 (Reinforcement Learning, Narxoz
University). It learns an ordering policy, saves everything it needs to a file, and continues in a
later session exactly where it stopped. The shop and its data are synthetic. The discount factor
is 0.95 everywhere.

## Requirements

git and [uv](https://docs.astral.sh/uv/getting-started/installation/). uv installs Python 3.12 and
the pinned versions from `uv.lock`.

## Quick start

From a fresh clone, in the repository root:

```
uv sync
uv run python -m shoplearn train --fee 200 --days 30000 --seed 0 --out shop.ckpt
uv run python -m shoplearn train --fee 200 --days 70000 --seed 0 --resume shop.ckpt --out shop.ckpt
uv run python -m shoplearn evaluate shop.ckpt
```

The two training sessions give the same table, bit for bit, as one session of 100000 days. The
second session does not replay the first.

## Commands

### train

```
uv run python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                                 [--alpha A] [--half-life H] [--epsilon E]
```

| argument | meaning | allowed |
|---|---|---|
| `--fee` | delivery fee per order | integer >= 0 |
| `--days` | days to train in this run | integer >= 1 |
| `--seed` | seed of the run | integer >= 0 |
| `--out` | checkpoint to write | file in an existing directory |
| `--resume` | checkpoint to continue from; may equal `--out` | |
| `--alpha` | first step size, default 0.5 | (0, 1] |
| `--half-life` | step-size half-life in visits, default 50 | > 0, `inf` allowed |
| `--epsilon` | exploration rate, default 0.2 | [0, 1] |

With `--resume`, `--fee` and `--seed` must match the file. The other three settings are optional,
and must match if given.

### evaluate

```
uv run python -m shoplearn evaluate FILE
```

Prints one JSON object: `days_trained`, `fee`, `seed`, `score` (expected discounted return of the
greedy policy from the starting stock), `optimum` (value iteration), `regret`, `policy` (order for
stock 0 to 10) and `q_sha256` (digest of the table).

### compare

```
uv run python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

Runs the order-up-to sweep, value iteration and Q-learning on the same shop and prints mean regret
and the spread of the score for each. Seeds are 0 to K-1, K >= 2.

## Errors

A bad argument exits with code 2; a missing, damaged or mismatching checkpoint, or a file that
cannot be written, exits with code 1. Each prints a message on standard error, with no traceback,
and leaves `--out` untouched.

## Tests

```
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

GitHub Actions runs the same three commands on every push.

## Layout

| path | contents |
|---|---|
| `lab08_core.py` | the supplied shop and harness, unchanged |
| `shoplearn/learners.py` | the three functions from Lab 07 |
| `shoplearn/training.py` | Q-learning that can stop after any day |
| `shoplearn/checkpoint.py` | the checkpoint file |
| `shoplearn/evaluation.py` | the `evaluate` and `compare` reports |
| `shoplearn/cli.py` | arguments and error messages |
| `tests/` | tests |

Design decisions are in [DESIGN.md](DESIGN.md).
