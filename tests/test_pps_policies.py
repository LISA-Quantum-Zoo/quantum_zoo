import json

import pytest

from quantum_zoo.experiments.pps.policies import Costs, Policy, tune


def test_boundaries_and_disabled_prediction():
    for p in (0, 0.5, 1):
        for tau in (0, 0.5, 1):
            result = Policy("threshold", tau).decide(extract=lambda: p, predict=float)
            assert result["call"] == (p >= tau)
            assert result["selection_ns"] >= result["feature_ns"] >= 0
    assert Policy("full").decide()["call"]
    for u in (0, 0.5, 0.999):
        assert Policy("random", 0).decide(draw=u)["call"]
        assert not Policy("random", 1).decide(draw=u)["call"]
    with pytest.raises(ValueError):
        Policy("random", 0).decide(draw=1)
    with pytest.raises(ValueError):
        Policy("threshold", float("nan"))


def test_bridge_skip_preserves_external_plan():
    plan = [(1, "B"), (1, "C"), (2, "C"), (2, "D")]
    draws = {"B": 0.1, "C": 0.9, "D": 0.5}

    def cascade(policy):
        available = {"B": 1, "D": 2}
        visited, calls = [], []
        for step, node in plan:
            visited.append((step, node))
            if node not in available or available[node] > step:
                continue
            del available[node]
            if policy.decide(draw=draws[node])["call"]:
                calls.append((step, node))
                if node == "B":
                    available["C"] = step + 1
        assert visited == plan
        return calls

    assert cascade(Policy("full")) == [(1, "B"), (2, "C"), (2, "D")]
    assert cascade(Policy("random", 0.5)) == [(2, "D")]
    assert cascade(Policy("random", 1)) == []


def registry(rows, **options):
    config = dict(
        topology_id="bridge",
        tuning={"G1", "G2"},
        held_out={"G3"},
        taus=[0.25],
        qs=[0.25, 0.18],
        targets=[0.3],
        band_pp=1,
        epsilon_pp=1,
        predictor_version="synthetic-v1",
    )
    return tune(rows, **(config | options))


def test_exact_gap_and_duplicate_pairs():
    row = Costs("G1", "a", "1", 100, {0.25: 70}, {0.25: 59, 0.18: 71})
    report = json.loads(json.dumps(registry([row], targets=[0.3, 0.29, 0.8])))
    assert [r["saving"] for r in report["table"]] == [0.3, 0.41, 0.29]
    assert report["matched_pairs"] == [[0.25, 0.18]]
    assert report["reachable_pairs"] == report["matched_pairs"]
    assert report["levels"][0]["gap_pp"] == 1
    assert report["levels"][2]["status"] == "outside_band"
    assert registry([row], epsilon_pp=0.5)["levels"][0]["status"] == "unmatched"


def test_common_support_and_equal_graph_weights():
    def sample(base, condition, repeat, n):
        return Costs(base, condition, repeat, 100, {0.25: n}, {0.25: 71, 0.18: 69})

    rows = [
        sample("G1", "a", "1", 100),
        sample("G1", "a", "2", 100),
        sample("G1", "b", "1", 60),
        sample("G2", "a", "1", 60),
        sample("G2", "a", "2", None),
    ]
    report = registry(rows)
    assert report["table"][0]["saving"] == 0.3
    assert report["matched_pairs"] == [[0.25, 0.18]]
    assert len(report["included"]) == 4
    with pytest.raises(ValueError, match="common"):
        registry(rows[-1:])
    with pytest.raises(ValueError, match="duplicate"):
        registry(rows * 2)
    with pytest.raises(ValueError, match="non-tuning"):
        registry([sample("G3", "a", "1", 0)])
    with pytest.raises(ValueError, match="split"):
        registry(rows, held_out={"G1"})


def test_reachable_pair_survives_unmatched_tuning_means():
    row = Costs("G1", "a", "1", 100, {0.2: 69}, {0.1: 71, 0.2: 68})
    report = registry([row], taus=[0.2], qs=[0.1, 0.2], band_pp=2)
    assert report["reachable_pairs"] == [[0.2, 0.1]]
    assert report["matched_pairs"] == []
    assert report["levels"][0]["status"] == "unmatched"
    assert report["levels"][0]["gap_pp"] == 2


def test_registry_round_trip():
    row = Costs("G1", "a", "1", 100, {0.25: 70}, {0.25: 59, 0.18: 71})
    report = registry([row], targets=[0.8])
    assert report["reachable_pairs"] == report["matched_pairs"] == []
    saved = json.loads(json.dumps(report))
    assert saved["topology_id"] == "bridge"
    assert registry([Costs.from_dict(saved["runs"][0])], targets=[0.8]) == report
    with pytest.raises(ValueError, match="topology_id"):
        registry([row], topology_id=" ")
