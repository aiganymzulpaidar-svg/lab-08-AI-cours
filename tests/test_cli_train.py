import pytest

from shoplearn import checkpoint
from tests.helpers import reference_q


def train(shoplearn, out, *extra, fee=200, days=150, seed=1):
    return shoplearn("train", "--fee", fee, "--days", days, "--seed", seed, "--out", out, *extra)


def assert_clean_failure(result, message):
    assert result.returncode != 0
    assert message in result.stderr
    assert "Traceback" not in result.stderr


def test_resume_in_new_processes_into_the_same_file(shoplearn, tmp_path):
    path = tmp_path / "shop.ckpt"
    assert train(shoplearn, path, "--half-life", "inf", days=130).returncode == 0
    for days in (1, 269):
        result = train(shoplearn, path, "--resume", path, days=days)
        assert result.returncode == 0, result.stderr
    learner = checkpoint.load(path)
    assert learner.days_trained == 400
    expected = reference_q(200, 400, 1, half_life=float("inf"))
    assert learner.q.tobytes() == expected.tobytes()


def test_matching_settings_are_accepted_on_resume(shoplearn, tmp_path):
    first, second = tmp_path / "a.ckpt", tmp_path / "b.ckpt"
    train(shoplearn, first, "--half-life", "inf", "--alpha", "0.3", "--epsilon", "0")
    result = train(
        shoplearn,
        second,
        "--resume",
        first,
        "--half-life",
        "inf",
        "--alpha",
        "0.30",
        "--epsilon",
        "0.0",
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "overrides, extra, message",
    [
        ({"fee": 100}, (), "--fee"),
        ({"seed": 2}, (), "--seed"),
        ({}, ("--alpha", "0.4"), "--alpha"),
        ({}, ("--half-life", "inf"), "--half-life"),
        ({}, ("--epsilon", "0.1"), "--epsilon"),
    ],
)
def test_mismatched_resume_writes_nothing(shoplearn, tmp_path, overrides, extra, message):
    saved, out = tmp_path / "a.ckpt", tmp_path / "b.ckpt"
    train(shoplearn, saved)
    result = train(shoplearn, out, "--resume", saved, *extra, **overrides)
    assert_clean_failure(result, message)
    assert not out.exists()


@pytest.mark.parametrize(
    "option, value",
    [
        ("--fee", "-1"),
        ("--fee", "2.5"),
        ("--days", "0"),
        ("--days", "ten"),
        ("--seed", "-1"),
        ("--alpha", "0"),
        ("--alpha", "1.5"),
        ("--alpha", "nan"),
        ("--half-life", "0"),
        ("--half-life", "nan"),
        ("--epsilon", "-0.1"),
        ("--epsilon", "1.1"),
    ],
)
def test_argument_out_of_range(shoplearn, tmp_path, option, value):
    out = tmp_path / "shop.ckpt"
    args = {"--fee": "0", "--days": "10", "--seed": "0", "--out": out, option: value}
    result = shoplearn("train", *[item for pair in args.items() for item in pair])
    assert_clean_failure(result, option)
    assert not out.exists()


def test_missing_argument(shoplearn):
    assert_clean_failure(shoplearn("train", "--fee", "0"), "required")


def test_missing_checkpoint(shoplearn, tmp_path):
    out = tmp_path / "out.ckpt"
    result = train(shoplearn, out, "--resume", tmp_path / "none.ckpt")
    assert_clean_failure(result, "not found")
    assert not out.exists()


def test_out_in_a_missing_directory(shoplearn, tmp_path):
    result = train(shoplearn, tmp_path / "no" / "shop.ckpt")
    assert_clean_failure(result, "cannot write")


def test_unforeseen_failure_has_no_traceback(shoplearn, tmp_path):
    out = tmp_path / "shop.ckpt"
    result = train(shoplearn, out, fee=10**400)  # allowed by the contract, too big for a float
    assert_clean_failure(result, "error:")
    assert not out.exists()
