import json
from itertools import combinations
from types import SimpleNamespace

import pytest

from quantum_zoo.experiments.pps.features import (
    Decision,
    Features,
    Predictor,
    before_call,
    compare,
)


def delivery(key, step, sender="A", recipient="B", news="n"):
    return SimpleNamespace(
        delivery_id=key,
        available_step=step,
        recipient=recipient,
        message=SimpleNamespace(sender=sender, news_id=news),
    )


def snapshot(log, closed=-1):
    return before_call(log, recipient="B", news_id="n", step=3, closed_through=closed)


def test_pending_and_closed_deliveries():
    first = delivery("a", 1)
    assert snapshot([first]) == (0, 1, 1)
    log = [
        first,
        first,
        delivery("b", 2),
        delivery("c", 3),
        delivery("d", 3, "C"),
        delivery("e", 2, recipient="A"),
        delivery("f", 2, news="other"),
    ]
    assert snapshot(reversed(log), closed=1) == (1, 3, 2)
    assert snapshot(log, closed=2) == (2, 2, 2)
    with pytest.raises(ValueError, match="empty"):
        snapshot([first], closed=1)
    with pytest.raises(ValueError, match="conflict"):
        snapshot([first, delivery("a", 1, "C")])


def pilot():
    # Two variants of each base share a base_graph_id.
    rows = []
    for base in ("G1", "G2"):
        for size in (1, 2):
            for prior, label in enumerate(("forward", "silent", "forward")):
                rows.append(Decision(base, Features(prior, size, 1), label))
    return rows


def run(rows, **options):
    defaults = dict(
        train={"G1"}, validation={"G2"}, held_out={"G3"}, min_group=2, max_ns=1e12
    )
    return compare(rows, **(defaults | options))


def test_future_and_current_answer_do_not_affect_prediction():
    prefix = [delivery("a", 1), delivery("b", 3)]
    x = snapshot(prefix + [delivery("c", 4)], closed=1)
    y = snapshot(prefix + [delivery("d", 5, "D")], closed=1)
    assert x == y == (1, 1, 1)
    rows = pilot()
    models, _ = run(rows + [Decision("G2", x, "forward")])
    changed, _ = run(rows + [Decision("G2", y, "silent")])
    assert models == changed
    for name, model in models.items():
        assert 0 <= model.predict(x) == changed[name].predict(y) <= 1
        assert Predictor.loads(model.dumps()).predict(x) == model.predict(x)


def test_graph_split_and_fallback():
    rows = pilot()
    new = Features(0, 1, 1)
    rows += [Decision("G1", new, outcome) for outcome in ("failed", "skipped")]
    models, report = run(rows + [Decision("G3", Features(999, 999, 999), "forward")])
    assert report["counts"]["train"] == dict(forward=4, silent=2, failed=1, skipped=1)
    assert report["counts"]["validation"] == dict(forward=4, silent=2)
    assert models["constant"].predict(new) == 4 / 6
    assert models["frequency"].predict(new) == 1
    assert models["frequency"].predict(Features(9, 1, 1)) == 4 / 6
    assert run(rows, min_group=3)[0]["frequency"].predict(new) == 4 / 6
    assert report["scores"]["constant"]["brier"] == pytest.approx(2 / 9)
    assert report["selected"] == "frequency"
    assert json.loads(json.dumps(report))["scores"]["frequency"]["brier"] == 0
    changed = [r for r in rows if r.base_graph_id == "G1"]
    changed += [Decision("G2", Features(15, 50, 8), y) for y in ("forward", "silent")]
    assert run(changed)[0] == models


@pytest.mark.parametrize(
    "options", [dict(train=set()), dict(validation={"G1"}), dict(held_out={"G2"})]
)
def test_invalid_partitions(options):
    with pytest.raises(ValueError, match="independent"):
        run(pilot(), **options)


def test_insufficient_labels_and_budget(monkeypatch):
    for rows in ([], pilot()[:6], [r for r in pilot() if r.outcome == "forward"]):
        models, report = run(rows)
        assert not models and report["selected"] is None
        assert report["reason"] == "insufficient labels"
    ticks = iter(range(0, 10000, 60))
    monkeypatch.setattr(
        "quantum_zoo.experiments.pps.features.perf_counter_ns", lambda: next(ticks)
    )
    assert run(pilot(), max_ns=1e-6)[1]["selected"] is None


def test_logistic_learns_signal_and_ties_favor_constant():
    rows = [
        Decision(g, Features(0, size, 1), label)
        for g in ("G1", "G2")
        for size, label in [(1, "silent"), (2, "forward")]
    ]
    models, report = run(rows)
    assert report["selected"] == "logistic"
    assert models["logistic"].predict(Features(0, 1, 1)) < 0.5
    assert models["logistic"].predict(Features(0, 2, 1)) > 0.5
    tied = [Decision(r.base_graph_id, Features(0, 1, 1), r.outcome) for r in rows]
    assert run(tied)[1]["selected"] == "constant"


def test_only_full_pilot_contributes_labels():
    x = Features(0, 1, 1)
    with pytest.raises(ValueError, match="full-activation"):
        run([Decision("G1", x, "forward", "threshold")])
    with pytest.raises(ValueError, match="unassigned"):
        run([Decision("G4", x, "forward")])
    with pytest.raises(ValueError, match="unknown"):
        run([Decision("G1", x, "timeout")])
    assert run(pilot())[1]["scores"]["frequency"]["skill"] == 1


def test_three_fifths_no_signal():
    x = Features(0, 1, 1)
    train = [Decision("G1", x, "forward" if i < 3 else "silent") for i in range(5)]
    for positives in combinations(range(5), 3):
        rows = train + [
            Decision("G2", x, "forward" if i in positives else "silent")
            for i in range(5)
        ]
        models, report = run(rows)
        assert models["constant"].predict(x) == 3 / 5
        assert report["selected"] == "constant"


def test_logistic_json_preserves_exact_threshold():
    inputs = [Features(0, 1, 1), Features(0, 2, 2), Features(1, 4, 4)]
    rows = [Decision("G1", x, "forward" if x[0] else "silent") for x in inputs]
    model = run(rows + pilot()[6:])[0]["logistic"]
    restored = Predictor.loads(model.dumps())
    for x in inputs:
        assert restored.predict(x) == model.predict(x)


def test_full_log_warnings_survive_insufficient_labels():
    x = Features(0, 1, 1)
    rows = [Decision("G1", x, "skipped"), Decision("G2", x, "silent")]
    _, report = run(rows, train={"G1", "missing"})
    assert report["observed"] == ["G1", "G2"]
    assert report["labeled"] == ["G2"]
    assert report["warnings"] == {
        "missing_graphs": ["missing"],
        "no_valid_labels": ["G1"],
        "check_full_skips": ["G1"],
    }


def test_first_regression_ignores_sender_count_but_keeps_it_in_snapshot():
    rows = pilot()
    model = run(rows)[0]["logistic"]
    changed = [
        Decision(
            r.base_graph_id, Features(*r.features[:2], r.features.batch_size), r.outcome
        )
        for r in rows
    ]
    assert model == run(changed)[0]["logistic"]
    assert model.predict(Features(0, 2, 1)) == model.predict(Features(0, 2, 2))
    params = json.loads(model.dumps())
    assert params["order"] == ["prior_deliveries", "batch_size", "distinct_senders"]
    assert params.pop("regression_order") == ["prior_deliveries", "batch_size"]
    with pytest.raises(ValueError, match="regression feature order"):
        Predictor.loads(json.dumps(params))
