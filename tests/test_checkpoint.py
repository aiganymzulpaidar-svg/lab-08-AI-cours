import json

import numpy as np
import pytest

from shoplearn import checkpoint
from shoplearn.errors import ShoplearnError
from shoplearn.training import Learner, Settings


def trained(days: int, **settings) -> Learner:
    learner = Learner.new(Settings(fee=200, seed=11, **settings))
    learner.train(days)
    return learner


def assert_same_learner(a: Learner, b: Learner) -> None:
    assert a.settings == b.settings
    assert a.days_trained == b.days_trained
    assert a.q.tobytes() == b.q.tobytes()
    np.testing.assert_array_equal(a.visits, b.visits)
    assert a.random_state() == b.random_state()


# Splits inside an episode, exactly on its 100-day end, and one day on either side of it.
@pytest.mark.parametrize(
    "sessions", [(1, 1), (37, 463), (99, 1, 1), (100, 100), (101, 99), (250, 1, 249)]
)
@pytest.mark.parametrize("half_life", [50.0, float("inf")])
def test_several_sessions_equal_one(tmp_path, sessions, half_life):
    path = tmp_path / "shop.ckpt"
    checkpoint.save(trained(sessions[0], half_life=half_life), path)
    for days in sessions[1:]:
        learner = checkpoint.load(path)
        learner.train(days)
        checkpoint.save(learner, path)
    assert_same_learner(checkpoint.load(path), trained(sum(sessions), half_life=half_life))


def test_resuming_does_not_replay_earlier_days(tmp_path, monkeypatch):
    path = tmp_path / "shop.ckpt"
    checkpoint.save(trained(300), path)
    learner = checkpoint.load(path)
    days_lived = []
    real_step = learner.env.step
    monkeypatch.setattr(learner.env, "step", lambda a: days_lived.append(a) or real_step(a))
    learner.train(5)
    assert len(days_lived) == 5


def test_missing_file(tmp_path):
    with pytest.raises(ShoplearnError, match="not found"):
        checkpoint.load(tmp_path / "nothing.ckpt")


@pytest.mark.parametrize(
    "content", [b"", b"hello", b"\xff\xfe\x00", b"[1, 2]", b"{}", b"[" * 100_000]
)
def test_file_that_is_not_a_checkpoint(tmp_path, content):
    path = tmp_path / "bad.ckpt"
    path.write_bytes(content)
    with pytest.raises(ShoplearnError):
        checkpoint.load(path)


@pytest.mark.parametrize("fraction", [0.1, 0.5, 0.99])
def test_truncated_file(tmp_path, fraction):
    path = tmp_path / "shop.ckpt"
    checkpoint.save(trained(10), path)
    data = path.read_bytes()
    path.write_bytes(data[: int(len(data) * fraction)])
    with pytest.raises(ShoplearnError, match="damaged"):
        checkpoint.load(path)


def edit(path, change):
    document = json.loads(path.read_text())
    change(document)
    path.write_text(json.dumps(document))


def test_altered_value_is_detected(tmp_path):
    path = tmp_path / "shop.ckpt"
    checkpoint.save(trained(10), path)
    edit(path, lambda d: d["payload"].update(days_trained=11))
    with pytest.raises(ShoplearnError, match="checksum"):
        checkpoint.load(path)


def test_other_format_version_is_refused(tmp_path):
    path = tmp_path / "shop.ckpt"
    checkpoint.save(trained(10), path)
    edit(path, lambda d: d.update(version=2))
    with pytest.raises(ShoplearnError, match="version 2"):
        checkpoint.load(path)


def test_failed_save_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "shop.ckpt"
    checkpoint.save(trained(10), path)
    before = path.read_bytes()

    def disk_full(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(checkpoint.os, "replace", disk_full)
    with pytest.raises(ShoplearnError, match="disk full"):
        checkpoint.save(trained(20), path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
