import json

from lab08_core import ShopParams, run_q_learning, run_value_iteration
from shoplearn import GAMMA
from shoplearn.evaluation import q_digest
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from tests.helpers import reference_q


def test_report_matches_the_course_harness(shoplearn, tmp_path):
    path = tmp_path / "shop.ckpt"
    shoplearn("train", "--fee", 200, "--days", 2000, "--seed", 4, "--out", path)
    result = shoplearn("evaluate", path)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)  # fails if anything but one JSON object is printed

    params = ShopParams(order_fixed_cost=200)
    run = run_q_learning(params, GAMMA, 2000, 4, epsilon_greedy, q_update)
    assert (report["days_trained"], report["fee"], report["seed"]) == (2000, 200, 4)
    assert report["score"] == run.score
    assert report["policy"] == run.policy.probs.argmax(axis=1).tolist()
    assert report["optimum"] == run_value_iteration(params, GAMMA, bellman_backup).score
    assert report["regret"] == report["optimum"] - report["score"]
    assert report["q_sha256"] == q_digest(reference_q(200, 2000, 4))


def test_damaged_checkpoint(shoplearn, tmp_path):
    path = tmp_path / "shop.ckpt"
    path.write_text('{"format": "shoplearn-check')
    result = shoplearn("evaluate", path)
    assert result.returncode != 0
    assert result.stdout == ""
    assert "damaged" in result.stderr
    assert "Traceback" not in result.stderr
