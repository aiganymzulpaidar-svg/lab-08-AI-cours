"""The command line: argument checking, the commands and the error messages."""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from shoplearn import checkpoint
from shoplearn.errors import ShoplearnError
from shoplearn.evaluation import compare, evaluate
from shoplearn.training import Learner, Settings

OPTIONAL_SETTINGS = ("alpha", "half_life", "epsilon")


def _checked(convert: Callable, allowed: Callable, description: str) -> Callable:
    """An argparse ``type`` that converts a string and checks its range."""

    def parse(text: str):
        try:
            value = convert(text)
        except ValueError:
            value = None
        if value is None or not allowed(value):
            raise argparse.ArgumentTypeError(f"must be {description}, got {text!r}")
        return value

    return parse


def _integer_from(minimum: int) -> Callable:
    return _checked(int, lambda n: n >= minimum, f"an integer >= {minimum}")


# Every comparison with nan is False, so these ranges reject it too.
STEP_SIZE = _checked(float, lambda x: 0 < x <= 1, "in (0, 1]")
HALF_LIFE = _checked(float, lambda x: x > 0, "> 0 (or inf)")
PROBABILITY = _checked(float, lambda x: 0 <= x <= 1, "in [0, 1]")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m shoplearn", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    train = commands.add_parser("train", help="learn and save a checkpoint", allow_abbrev=False)
    train.add_argument("--fee", type=_integer_from(0), required=True, help="delivery fee")
    train.add_argument("--days", type=_integer_from(1), required=True, help="days in this run")
    train.add_argument("--seed", type=_integer_from(0), required=True)
    train.add_argument("--out", type=Path, required=True, help="checkpoint to write")
    train.add_argument("--resume", type=Path, help="checkpoint to continue from")
    train.add_argument("--alpha", type=STEP_SIZE, help="first step size (default 0.5)")
    train.add_argument("--half-life", type=HALF_LIFE, help="in visits (default 50)")
    train.add_argument("--epsilon", type=PROBABILITY, help="exploration (default 0.2)")
    train.set_defaults(run=_train)

    report = commands.add_parser("evaluate", help="score the saved policy", allow_abbrev=False)
    report.add_argument("file", type=Path, help="checkpoint to evaluate")
    report.set_defaults(run=_evaluate)

    routes = commands.add_parser("compare", help="run the three routes", allow_abbrev=False)
    routes.add_argument("--fee", type=_integer_from(0), required=True)
    routes.add_argument("--days", type=_integer_from(1), required=True, help="for Q-learning")
    routes.add_argument("--n-seeds", type=_integer_from(2), required=True)
    routes.set_defaults(run=_compare)

    return parser


def _resume(args: argparse.Namespace) -> Learner:
    learner = checkpoint.load(args.resume)
    for name in ("fee", "seed", *OPTIONAL_SETTINGS):
        given, saved = getattr(args, name), getattr(learner.settings, name)
        if given is not None and given != saved:
            option = "--" + name.replace("_", "-")
            raise ShoplearnError(f"{option} {given} does not match the checkpoint ({saved})")
    return learner


def _train(args: argparse.Namespace) -> None:
    if args.out.is_dir() or not args.out.parent.is_dir():
        # Found now, not after a long training run.
        raise ShoplearnError(f"cannot write {args.out}: not a file path in an existing directory")
    if args.resume is None:
        chosen = {name: getattr(args, name) for name in OPTIONAL_SETTINGS}
        chosen = {name: value for name, value in chosen.items() if value is not None}
        learner = Learner.new(Settings(args.fee, args.seed, **chosen))
    else:
        learner = _resume(args)
    learner.train(args.days)
    checkpoint.save(learner, args.out)
    print(f"trained {args.days} days ({learner.days_trained} in total), saved {args.out}")


def _print_json(document: dict) -> None:
    print(json.dumps(document, allow_nan=False))


def _evaluate(args: argparse.Namespace) -> None:
    _print_json(evaluate(checkpoint.load(args.file)))


def _compare(args: argparse.Namespace) -> None:
    _print_json(compare(args.fee, args.days, args.n_seeds))


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and return the exit code. Bad arguments exit with code 2 via argparse."""
    args = _build_parser().parse_args(argv)
    try:
        args.run(args)
    except ShoplearnError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # the contract: a short message, never a traceback
        print(f"error: unexpected {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0
