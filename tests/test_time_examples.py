"""Executable examples for docs/decisions/time.md, independent of the simulator."""

import pytest


def _record_delivery(pending, deliveries, target, available_at):
    """The examples support only one unread delivery per recipient."""
    if target in pending:
        raise ValueError(f"unread delivery for {target}")
    deliveries.append((target, available_at))
    pending[target] = available_at


def trace(plans, delay, *, publish=None, edges=None):
    """One external publication or one initial action by A, then relay on read."""
    if edges is None:
        edges = {"A": "B", "B": "C"}
    deliveries = []
    reads = []
    pending = {}

    def send(node, step):
        if node in edges:
            _record_delivery(pending, deliveries, edges[node], step + delay)

    for step, plan in enumerate(plans):
        if len(plan) != len(set(plan)):
            raise ValueError("duplicate activation")
        if step == publish:
            send("A", step)
        for node in plan:
            if node in pending and pending[node] <= step:
                reads.append((node, pending.pop(node), step))
                send(node, step)
            elif publish is None and step == 0 and node == "A":
                send(node, step)
    return deliveries, reads, pending


@pytest.mark.parametrize(
    ("order", "delay", "expected"),
    [
        ("ABC", 1, [("B", 1, 1), ("C", 2, 2)]),
        ("CBA", 1, [("B", 1, 1), ("C", 2, 2)]),
        ("ABC", 0, [("B", 0, 0), ("C", 0, 0)]),
        ("CBA", 0, [("B", 0, 1), ("C", 1, 2)]),
    ],
)
def test_chain(order, delay, expected):
    _, reads, pending = trace([order] * 3, delay)
    assert reads == expected
    assert not pending


def test_horizon_and_unscheduled_recipient():
    plans = ["", "C", "B"]
    deliveries, reads, pending = trace(plans, 1, publish=0)
    assert deliveries == [("B", 1), ("C", 3)]
    assert reads == [("B", 1, 2)]
    assert pending == {"C": 3}
    for horizon, expected in [(2, 0.5), (3, 1.0)]:
        reached = {node for node, at in deliveries if at <= horizon}
        assert len(reached) / 2 == expected
    assert trace(plans + [""], 1, publish=0) == (deliveries, reads, pending)
    assert trace(plans + ["C"], 1, publish=0)[1] == reads + [("C", 3, 3)]


def test_future_publication_survives_empty_steps():
    assert trace(["", "", "", "B"], 1, publish=2)[1] == [("B", 3, 3)]


def test_cycle_stops_at_horizon():
    _, reads, pending = trace(["AB"] * 3, 1, edges={"A": "B", "B": "A"})
    assert reads == [("B", 1, 1), ("A", 2, 2)]
    assert pending == {"B": 3}


def test_unread_delivery_cannot_be_overwritten():
    pending = {"B": 1}
    deliveries = [("B", 1)]
    with pytest.raises(ValueError, match="unread delivery for B"):
        _record_delivery(pending, deliveries, "B", 2)
    assert pending == {"B": 1}
    assert deliveries == [("B", 1)]


def test_duplicate_slot_is_invalid():
    with pytest.raises(ValueError, match="duplicate activation"):
        trace(["ABB"], 1)


@pytest.mark.parametrize("completion", ["AD", "DA"])
def test_commit_order_and_inbox_order(completion):
    # Same logical results, different physical completion order.
    replies = {"D": ["d2"], "A": ["d3", "d1"]}
    ready = {node: replies[node] for node in completion}
    committed = [(1, node, key) for node in "DA" for key in ready[node]]
    assert committed == [(1, "D", "d2"), (1, "A", "d3"), (1, "A", "d1")]
    inbox = sorted([*committed, (0, "D", "d0")])
    assert [key for _, _, key in inbox] == ["d0", "d1", "d3", "d2"]
