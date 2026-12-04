import json

import pytest


def test_report_has_three_routes_and_repeats_exactly(shoplearn):
    args = ("compare", "--fee", 200, "--days", 500, "--n-seeds", 2)
    first, second = shoplearn(*args), shoplearn(*args)
    assert first.returncode == 0, first.stderr
    assert first.stdout == second.stdout
    report = json.loads(first.stdout)
    assert (report["fee"], report["days"], report["n_seeds"]) == (200, 500, 2)
    routes = {route["route"]: route for route in report["routes"]}
    assert set(routes) == {"order-up-to sweep", "value iteration", "Q-learning"}
    assert routes["value iteration"]["regret_mean"] == 0
    assert routes["Q-learning"]["runs"] == 2


@pytest.mark.parametrize("option, value", [("--n-seeds", 1), ("--days", 0), ("--fee", -5)])
def test_argument_out_of_range(shoplearn, option, value):
    args = {"--fee": 0, "--days": 10, "--n-seeds": 2, option: value}
    result = shoplearn("compare", *[item for pair in args.items() for item in pair])
    assert result.returncode != 0
    assert option in result.stderr
    assert "Traceback" not in result.stderr
