"""Synthetic scenario. Run with PRs #10, #11 and #15 for integration checks."""

import asyncio
from math import inf, nextafter
from types import SimpleNamespace

import pytest

from quantum_zoo.engine.policy import Selection, from_registry

KINDS = {"B": "llm", "C": "classical", "D": "quantum"}


def delivery(step, node="B"):
    return dict(
        delivery_id=f"d{step}{node}",
        recipient=node,
        available_step=step,
        message=dict(
            news_id="n",
            message_id=f"m{step}",
            parent_message_id=None,
            sender="A",
            sent_step=step - 1,
            body=dict(text="News", emotion="neutral"),
        ),
    )


def fixed(call=False):
    def decide(*, extract, predict, draw):
        score = predict(extract())
        return dict(score=score, call=call, draw=None, feature_ns=1, selection_ns=2)

    return SimpleNamespace(mode="threshold", parameter=0.3, decide=decide)


def bind(policy, extract, predict):
    return Selection(policy, KINDS, extract=extract, predict=predict, supported={"B"})


def test_reject_invalid_setup():
    with pytest.raises(ValueError, match="missing predictor"):
        Selection(fixed(), KINDS)
    with pytest.raises(ValueError, match="profile"):
        Selection(fixed(), KINDS, extract=tuple, predict=float)
    with pytest.raises(ValueError, match="kind"):
        Selection(fixed(), {"B": "other"})
    with pytest.raises(ValueError, match="draw"):
        Selection(SimpleNamespace(mode="random"), KINDS).validate(
            KINDS, {1: [SimpleNamespace(agent="B", skip=False)]}
        )


@pytest.mark.parametrize("features", [(0, 1), (0, inf, 1), (None, 1, 1)])
def test_bad_features_never_reach_predictor(features):
    selector = bind(fixed(), lambda *a, **kw: features, pytest.fail)
    with pytest.raises(ValueError, match="features"):
        selector.decide(agent="B", step=1, inbox=[delivery(1)], history=list)


def test_bypass_and_empty_slots():
    selector = bind(fixed(), pytest.fail, pytest.fail)
    for agent in ("C", "D"):
        assert (
            selector.decide(
                agent=agent, step=1, inbox=[delivery(1, agent)], history=list
            )
            is None
        )
    assert selector.decide(agent="B", step=1, inbox=[], history=list) is None


def test_decision_uses_supplied_policy_and_records_unrounded_score():
    score = nextafter(0.3, 0)
    selector = bind(fixed(), lambda *a, **kw: (0, 1, 1), lambda x: score)
    result = selector.decide(agent="B", step=1, inbox=[delivery(1)], history=list)
    assert result["score"] == score and result["threshold"] == 0.3
    assert result["action"] == "skip" and result["reason"] == "below_threshold"


@pytest.fixture
def components():
    engine = pytest.importorskip("quantum_zoo.engine.step")
    policies = pytest.importorskip("quantum_zoo.experiments.pps.policies")
    features = pytest.importorskip("quantum_zoo.experiments.pps.features")
    return engine, policies, features


def scenario(engine, selector=None):
    plan = {t: [engine.Slot("B", "n", t)] for t in range(1, 6)}
    return engine.Simulation(
        "pilot",
        {a: {"profile": "shared"} for a in KINDS},
        {},
        [delivery(t) for t in (1, 3, 5)],
        plan,
        selector=selector,
    )


def client(calls):
    async def react(req):
        calls.append((req["step"], req["state_rev"], req["attempt"]))
        keys = (
            "version",
            "run_id",
            "activation_id",
            "agent_id",
            "attempt",
            "state_rev",
        )
        reply = {k: req[k] for k in keys}
        if req["step"] == 5:
            return reply | dict(outcome="error")
        return reply | dict(outcome="silent", next_state={"read": req["step"]})

    return react


def test_three_opportunities_and_two_empty_slots(components):
    engine, policies, features = components
    seen, calls = [], []

    def predict(x):
        seen.append(x)
        return [0.29, 0.30, 0.31][x.prior_deliveries]

    policy = policies.Policy("threshold", 0.3)
    sim = scenario(engine, bind(policy, features.before_call, predict))
    result = asyncio.run(sim.advance(6, client(calls)))
    assert seen == [(0, 1, 1), (1, 1, 1), (2, 1, 1)]
    assert calls == [(3, 0, 1), (5, 1, 1)]
    assert result.states["B"] == {"read": 3} and not result.pending
    assert result.revisions["B"] == 1
    outcomes = [row["slots"][0][2] for row in result.log[1:]]
    assert outcomes == ["skipped", "empty", "silent", "empty", "failed"]
    decisions = [d for row in result.log for d in row.get("decisions", [])]
    assert [d["score"] for d in decisions] == [0.29, 0.3, 0.31]
    assert decisions[1]["reason"] == "equal_threshold"
    assert len(sim.timings) == 3
    print(decisions, outcomes)

    full_calls = []
    full = Selection(policies.Policy("full"), KINDS)
    reference = asyncio.run(scenario(engine).advance(6, client(full_calls)))
    assert len(full_calls) == 3
    assert asyncio.run(scenario(engine, full).advance(6, client([]))) == reference


@pytest.mark.parametrize("score", [0, nextafter(0.3, 0), 0.3, 1, inf])
def test_pilot_parity(components, score):
    engine, policies, features = components
    policy = policies.Policy("threshold", 0.3)
    selector = bind(policy, features.before_call, lambda x: score)
    calls = []
    sim = scenario(engine, selector)
    if score == inf:
        with pytest.raises(ValueError):
            asyncio.run(sim.advance(2, client(calls)))
        assert not calls
        return
    asyncio.run(sim.advance(2, client(calls)))
    assert bool(calls) == policy.decide(extract=lambda: score, predict=float)["call"]


def test_saved_pair_and_random_control(components):
    engine, _, features = components
    config = dict(
        report=dict(
            topology_id="t", reachable_pairs=[[0.3, 0.5]], predictor_version="v"
        ),
        topology_id="t",
        pair=(0.3, 0.5),
        kinds=KINDS,
    )
    model = features.Predictor("constant", 0.3).dumps()
    with pytest.raises(ValueError, match="version"):
        from_registry(**config, mode="threshold", version="wrong", model=model)
    selector = from_registry(
        **config, mode="threshold", version="v", model=model, supported={"B"}
    )
    calls = []
    asyncio.run(scenario(engine, selector).advance(6, client(calls)))
    assert len(calls) == 3
    draws = {(t, "B"): 0.5 if t == 3 else 0.1 for t in range(1, 6)}
    random = from_registry(**config, mode="random", draws=draws)
    calls.clear()
    asyncio.run(scenario(engine, random).advance(6, client(calls)))
    assert calls == [(3, 0, 1)]


def test_bridge_skip_prevents_downstream_delivery(components):
    engine, policies, features = components
    plan = {1: [engine.Slot("B", "n", 1)], 2: [engine.Slot("C", "n", 2)]}

    def run(selector):
        sim = engine.Simulation(
            "r",
            {a: {} for a in KINDS},
            {"B": ["C"]},
            [delivery(1)],
            plan,
            selector=selector,
        )
        calls = []

        async def react(req):
            reply = await client(calls)(req)
            if req["agent_id"] == "B":
                reply.update(
                    outcome="forward",
                    parent_message_id="m1",
                    body=req["inbox"][0]["message"]["body"],
                )
            return reply

        return asyncio.run(sim.advance(3, react)), calls

    policy = policies.Policy("threshold", 0.3)
    skipped, calls = run(bind(policy, features.before_call, lambda x: 0.29))
    assert not calls and skipped.log[2]["slots"] == [("C", [], "empty", 0)]
    assert "decisions" not in skipped.log[2]
    called, calls = run(bind(policy, features.before_call, lambda x: 0.3))
    assert len(calls) == 2 and called.log[2]["slots"][0][2] == "silent"
    assert "decisions" not in called.log[2]
