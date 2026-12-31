"""QZ-37. Synthetic transfer report. Run pytest -qs tests/test_transfer.py
with #6, #10, #11, #15, #16 and #17 on PYTHONPATH. No service or fitted pilot.

Fixed B packets: prior 0/1/2, threshold .30, skip/call/call. The altered
third packet is a history difference even if both scores still agree.
Free cascade: 2 -> 0 scripted LLM calls, 2/2 full forwards missed, final
reach 5/5 -> 3/5 excluding A. Keep full as default. No real savings claim
until QZ-59, approved budget and a verified QZ-22 model artifact.
"""

import asyncio
from math import nextafter
from unittest.mock import Mock

import pytest

cli = pytest.importorskip("quantum_zoo.cli")
contract = pytest.importorskip("quantum_zoo.contracts.message")
engine = pytest.importorskip("quantum_zoo.engine.step")
policy = pytest.importorskip("quantum_zoo.engine.policy")
features = pytest.importorskip("quantum_zoo.experiments.pps.features")
policies = pytest.importorskip("quantum_zoo.experiments.pps.policies")

TAU = 0.3
MODEL = features.Predictor(
    "frequency", 0.8, {"0": nextafter(TAU, 0), "1": TAU}, 1
).dumps()


def selector(kinds):
    return policy.from_registry(
        dict(topology_id="demo", reachable_pairs=[[TAU, 0.2]], predictor_version="v1"),
        topology_id="demo",
        pair=(TAU, 0.2),
        mode="threshold",
        kinds=kinds,
        model=MODEL,
        version="v1",
        supported={"B", "E"},
    )


def delivery(node, sender, step):
    message = dict(
        news_id="n",
        sender=sender,
        sent_step=step - 1,
        message_id=f"m{sender}{step}",
        parent_message_id=None if sender == "A" else "mA1",
        body=dict(text="News", emotion="neutral"),
    )
    return dict(
        delivery_id=f"d{sender}{step}{node}",
        recipient=node,
        message=message,
        available_step=step,
    )


def simulate(kinds, graph, inputs, choose):
    calls = []

    async def client(req):
        assert req["state"]["seen"] == req["state_rev"] == 0 or (
            req["step"] == 3 and req["agent_id"] == "B" and req["state_rev"] == 1
        )
        calls.append((req["step"], req["agent_id"]))
        return await cli.react(req)

    plan = {t: [engine.Slot(a, "n", t) for a in kinds] for t in range(1, 4)}
    states = {a: dict(seen=0, profile="demo") for a in kinds}
    sim = engine.Simulation("demo", states, graph, inputs, plan, selector=choose)
    return asyncio.run(sim.advance(4, client)), calls


@pytest.mark.parametrize("extra", [False, True])
def test_fixed(extra):
    kinds = {"B": "llm"}
    inputs = [delivery("B", a, t) for t, a in enumerate("ACD", 1)]
    choose = selector(kinds)
    choose.predict = Mock(wraps=choose.predict)
    changed = [delivery("B", "E", 3)] if extra else []
    # Validate the upstream trace too. Only B is replayed in the fixed probe.
    upstream = [delivery(a, "A", 1) for a in ("CDE" if extra else "CD")]
    trace = upstream + inputs + changed
    items = contract.unique_deliveries(
        contract.DeliveryRecord(version="0.1", run_id="demo", delivery=d) for d in trace
    )
    assert len(items) == len(trace)
    for item in items:
        msg = item.message
        if msg.sender != "A":
            contract.check_forward(msg, [d for d in items if d.recipient == msg.sender])
    view, calls = simulate(kinds, {}, inputs + changed, choose)
    pilot = features.Predictor.loads(MODEL)
    assert calls == [(2, "B"), (3, "B")]
    assert choose.predict.call_count == 3
    common = 0
    for t, item in enumerate(inputs, 1):
        (row,) = view.log[t]["decisions"]
        assert (row["step"], row["agent_id"], row["activation_id"]) == (
            t,
            "B",
            f"s{t}.0",
        )
        assert row["predictor_version"] == "v1" and row["threshold"] == TAU
        if row["delivery_ids"] != [item["delivery_id"]]:
            assert extra and t == 3
            assert row["delivery_ids"] == [
                item["delivery_id"],
                changed[0]["delivery_id"],
            ]
            print(t, "different history", row["delivery_ids"])
            assert choose.predict.call_args_list[t - 1].args == (
                features.Features(2, 2, 2),
            )
            continue
        common += 1
        vector = features.Features(t - 1, 1, 1)
        assert choose.predict.call_args_list[t - 1].args == (vector,)
        ref = policies.Policy("threshold", TAU).decide(
            extract=lambda: vector, predict=pilot.predict
        )
        assert row["score"] == ref["score"]
        assert row["action"] == ("call" if ref["call"] else "skip")
        print(t, vector, ref["score"], row["score"], row["action"])
    assert common == 3 - extra


def test_bypass():
    kinds = dict(C="classical", D="quantum")
    choose = selector(kinds)
    choose.predict = pytest.fail
    view, calls = simulate(kinds, {}, [delivery(a, "A", 1) for a in kinds], choose)
    assert calls == [(1, "C"), (1, "D")]
    assert not any(s.get("decisions") for s in view.log)


def test_free():
    kinds = dict(B="llm", C="classical", D="quantum", E="llm", F="classical")
    graph = {"B": ["D"], "C": ["E"], "E": ["F"]}
    inputs = [delivery(a, "A", 1) for a in "BC"]
    full, baseline = simulate(kinds, graph, inputs, None)
    selected, actual = simulate(kinds, graph, inputs, selector(kinds))
    assert baseline == [(1, "B"), (1, "C"), (2, "D"), (2, "E"), (3, "F")]
    assert actual == [(1, "C")]
    skipped = {
        (r["step"], r["agent_id"])
        for s in selected.log
        for r in s.get("decisions", [])
        if r["action"] == "skip"
    }
    forwards = {
        (s["step"], a)
        for s in full.log
        for a, _, outcome, _ in s["slots"]
        if kinds[a] == "llm" and outcome == "forward"
    }
    assert skipped == forwards == {(1, "B"), (2, "E")}
    for view, expected in [(full, [0, 2, 4, 5]), (selected, [0, 2, 3, 3])]:
        reached = set()
        for step, count in zip(view.log, expected, strict=True):
            reached.update(d["recipient"] for d in step["arrivals"])
            assert len(reached) == count
        print("reach / 5", expected)
