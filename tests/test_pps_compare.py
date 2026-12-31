"""Synthetic fixtures only. No pilot budget or claim about real cascades."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from quantum_zoo.experiments.pps.compare import (
    _decision,
    compare,
    topology_delta,
)

PLAN = dict(
    topology_id="bridge",
    horizon=3,
    target=0.3,
    band_pp=2,
    epsilon_pp=1,
    min_bases=2,
    min_retained=0.5,
    max_failure=0.25,
    systematic_failure=False,
    limits={"D": 0.2, "loss_pp": 5, "delay": 1},
    alpha=0.05,
    draws=2000,
    family=4,
    seed=123,
)


def case(base, loss=1, repeat=1, condition="a"):
    return dict(
        base=base,
        condition=condition,
        repeat=repeat,
        completed=True,
        full=dict(reach=[0, 0.3, 0.5, 1], calls=100),
        threshold=dict(reach=[0, 0.3, 0.4, 1 - loss / 100], calls=70),
        random=dict(reach=[0, 0.3, 0.3, 1], calls=71),
    )


def test_hierarchy_and_bootstrap_multiplicity():
    rows = [case("G1", repeat=i) for i in range(10)] + [case("G2", 2), case("G3", 9)]
    report = compare(PLAN, rows)
    main = report["main"]
    assert main["bases"] == 3 and main["n"] == 12
    loss = main["stats"]["threshold_loss_pp"]
    assert loss["mean"] == pytest.approx(4)
    assert loss["interval"] == pytest.approx([1, 9])
    assert main["stats"]["threshold_delay"]["mean"] == 1
    assert main["stats"]["threshold_D"]["mean"] == pytest.approx(0.035)
    assert main["stats"]["delta"]["mean"] == pytest.approx(-0.015)
    assert main["checks"]["threshold"]["tests"]["loss_pp"] == "insufficient"
    assert not main["checks"]["threshold"]["eligible"]
    assert main["checks"]["random"]["eligible"]
    assert report["conditional"] == main
    assert compare(PLAN, rows[::-1])["main"] == main
    rows.append(case("G1", 5, condition="b"))
    stat = compare(PLAN, rows)["main"]["stats"]["threshold_loss_pp"]
    assert stat["bases"]["G1"] == pytest.approx(3)


def test_selection_can_reverse_sign_and_costs_use_their_own_support():
    rows = [case(i) for i in range(3)]
    rows[-1]["threshold"] = dict(reach=[0, 0.3, 0.3, 0.3], calls=20)
    report = compare(PLAN, rows)
    assert report["main"]["stats"]["delta"]["mean"] > 0
    assert report["conditional"]["stats"]["delta"]["mean"] < 0
    assert report["conditional"]["bases"] == 2
    assert report["audit"][-1]["half_step"]["threshold"] is None
    assert report["audit"][-1]["excluded_from_matched"] == "outside_band"
    assert report["main"]["stats"]["threshold_delay"]["n"] == 2
    assert not report["main"]["checks"]["threshold"]["eligible"]
    for cost, reason in [(None, "unknown_cost"), (0, "zero_reference")]:
        rows[-1]["full"]["calls"] = cost
        report = compare(PLAN, rows)
        assert report["audit"][-1]["excluded_from_matched"] == reason
        stats = report["main"]["stats"]
        assert stats["delta"]["n"] == 3
        assert stats["full"]["n"] == (2 if cost is None else 3)
        assert stats["threshold_saving"]["mean"] == pytest.approx(0.3)


def test_cost_gap_and_empty_subset():
    rows = [case(1), case(2)]
    for row in rows:
        row["threshold"]["calls"] = 69
    report = compare(PLAN, rows)
    assert report["audit"][0]["excluded_from_matched"] == "cost_gap"
    assert report["main"]["n"] == 2
    assert report["conditional"]["stats"]["delta"]["mean"] is None
    assert not report["conditional"]["checks"]["random"]["eligible"]


def test_gates_and_bounds():
    assert _decision([1, 5], 5) == "within"
    assert _decision([1, 7], 5) == "insufficient"
    assert _decision([6, 7], 5) == "exceeded"
    rows = [case(1), case(2)]
    for config in [dict(systematic_failure=True), dict(min_bases=3)]:
        report = compare(PLAN | config, rows)
        assert report["main"]["stats"]["delta"]["interval"] is None
    rows += [case(3) | dict(completed=False), case(4) | dict(failure="timeout")]
    report = compare(PLAN, rows)
    assert report["planned"] == 4 and report["completed"] == 3
    assert report["failure_rate"] == 0.5
    assert report["main"]["stats"]["delta"]["interval"] is None
    assert report["main"]["stats"]["delta"]["mean"] is not None


def test_pair_before_averaging():
    left = compare(PLAN, [case(1, 20), case(1, 3, 2), case(2, 3)])
    other = [case(1) | dict(completed=False), case(1, 1, 2), case(2, 1)]
    right = compare(PLAN | dict(topology_id="mesh"), other)
    contrast = topology_delta(left, right)
    assert contrast["n"] == 2
    assert contrast["mean"] == pytest.approx(0.005)
    assert contrast["interval"] is None


def test_reject_duplicates_and_short_logs():
    with pytest.raises(ValueError, match="duplicate"):
        compare(PLAN, [case(1), case(1)])
    with pytest.raises(ValueError, match="trajectory"):
        compare(PLAN | dict(horizon=4), [case(1)])


def test_cli():
    path = Path(__file__).parents[1] / "src/quantum_zoo/experiments/pps/compare.py"
    data = dict(plan=PLAN, rows=[case("G1"), case("G2")])
    payload = json.dumps(data).encode()
    output = subprocess.check_output([sys.executable, path], input=payload)
    assert json.loads(output)["main"]["bases"] == 2


@pytest.mark.parametrize("loss, status", [(5, "within"), (5.000001, "exceeded")])
def test_inclusive_limit_after_percentage_conversion(loss, status):
    main = compare(PLAN, [case(1, loss), case(2, loss)])["main"]
    assert main["checks"]["threshold"]["tests"]["loss_pp"] == status


def test_retention_gate_is_subset_specific():
    rows = [case(i) for i in range(3)]
    rows[0]["threshold"]["calls"] = 69
    report = compare(PLAN | dict(min_retained=0.8), rows)
    assert report["main"]["stats"]["delta"]["interval"] is not None
    assert report["conditional"]["retained"] == 2 / 3
    assert report["conditional"]["stats"]["delta"]["interval"] is None


def test_zero_net_saving_is_not_eligible():
    rows = [case(i) for i in range(3)]
    for row, n in zip(rows, [90, 80, 130], strict=True):
        row["threshold"]["calls"] = n
    main = compare(PLAN, rows)["main"]
    assert main["stats"]["threshold_saving"]["mean"] == 0
    assert not main["checks"]["threshold"]["eligible"]


def test_one_bootstrap_draw_cannot_confirm_fidelity():
    rows = [case(1, 1), case(2, 20)]
    report = compare(PLAN | dict(draws=1, seed=11), rows)
    for group in ("main", "conditional"):
        loss = report[group]["stats"]["threshold_loss_pp"]
        assert loss["mean"] == pytest.approx(10.5)
        assert loss["interval"] is None
        check = report[group]["checks"]["threshold"]
        assert check["tests"]["loss_pp"] == "insufficient"
        assert not check["eligible"]


def test_bootstrap_tail_resolution():
    rows = [case(1), case(2)]
    for alpha, family, required in [(0.05, 4, 1600), (0.1, 2, 400)]:
        plan = PLAN | dict(alpha=alpha, family=family)
        for n in (required - 1, required):
            report = compare(plan | dict(draws=n), rows)
            assert report["min_draws"] == required
            assert report["main"]["checks"]["threshold"]["eligible"] == (n == required)


def test_extra_plan_metadata_is_incompatible_in_both_directions():
    rows = [case(1), case(2)]
    a = compare(PLAN, rows)
    b = compare(PLAN | dict(topology_id="mesh", predictor_version="v1"), rows)
    for left, right in [(a, b), (b, a)]:
        with pytest.raises(ValueError, match="incompatible plans"):
            topology_delta(left, right)


def test_partial_cost_audit_preserves_common_support():
    row = case(1)
    row["random"]["calls"] = None
    report = compare(PLAN, [row, case(2)])
    assert report["audit"][0]["calls"] == dict(full=100, threshold=70, random=None)
    for mode in ("full", "threshold", "random"):
        assert report["main"]["stats"][mode]["n"] == 1


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None])
def test_completion_requires_json_boolean(value):
    rows = [case(i) | {"completed": value} for i in (1, 2)]
    with pytest.raises(ValueError, match="completed"):
        compare(PLAN, json.loads(json.dumps(rows)))


def test_systematic_failure_requires_json_boolean():
    with pytest.raises(ValueError, match="systematic_failure"):
        compare(PLAN | {"systematic_failure": 0}, [case(1), case(2)])
