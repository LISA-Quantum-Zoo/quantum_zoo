"""QZ-28. Reproduce both traces with python -m pytest -s tests/test_step.py."""

import asyncio

import pytest

from quantum_zoo.engine.step import Simulation, Slot

BODY = {"text": "News", "emotion": "neutral"}


def external(node, step=1):
    return dict(
        delivery_id=f"d{node}.{step}",
        recipient=node,
        available_step=step,
        message=dict(
            message_id=f"m{step}",
            news_id="n",
            parent_message_id=None,
            sender="A",
            sent_step=step - 1,
            body=BODY.copy(),
        ),
    )


def simulation(plan=None, deliveries=None):
    return Simulation(
        "run",
        {a: {"old": []} for a in "BCD"},
        {"B": ["D"], "C": ["D"]},
        [external("B"), external("C")] if deliveries is None else deliveries,
        {
            1: [Slot("C", "n", 13), Slot("B", "n", 42), Slot("D", "n", 9)],
            2: [Slot("D", "n", 10)],
        }
        if plan is None
        else plan,
    )


def test_duplicate_target_rejected_before_dispatch():
    original = external("B")
    duplicate = dict(original, delivery_id="new-id")
    with pytest.raises(ValueError, match="^duplicate_target$"):
        simulation(deliveries=[original, external("C"), duplicate])


def proposal(req, outcome="forward"):
    keys = ("version", "run_id", "activation_id", "agent_id", "attempt", "state_rev")
    reply = {k: req[k] for k in keys}
    reply["outcome"] = outcome
    if outcome != "error":
        reply["next_state"] = {"seed": req["seed"]}
    if outcome == "forward":
        reply["parent_message_id"] = req["inbox"][0]["message"]["message_id"]
        reply["body"] = BODY.copy()
    return reply


async def trace(order):
    sim = simulation()
    started = {a: asyncio.Event() for a in order}
    release = {a: asyncio.Event() for a in order}
    finished = {a: asyncio.Event() for a in order}
    completed = []

    async def react(req):
        agent = req["agent_id"]
        if agent == "D":
            assert req["step"] == 2
            return proposal(req, "silent")
        started[agent].set()
        await release[agent].wait()
        completed.append(agent)
        finished[agent].set()
        return proposal(req)

    async with asyncio.timeout(5):
        before = await sim.advance(1, react)
        task = asyncio.create_task(sim.advance(1, react, parallel=True))
        for signal in started.values():
            await signal.wait()
        for agent in order:
            assert sim.snapshot() == before
            release[agent].set()
            await finished[agent].wait()
        boundary = await task
        assert completed == list(order)
        assert boundary.log[1]["slots"][-1] == ("D", [], "empty", 0)
        assert not boundary.pending
        sent = boundary.log[1]["sent"]
        assert [d["message"]["sender"] for d in sent] == ["C", "B"]
        assert all(d["message"]["parent_message_id"] == "m1" for d in sent)
        assert all(d["recipient"] == "D" and d["available_step"] == 2 for d in sent)
        result = await sim.advance(1, react)
        packet = ["loop.s1.1.0", "loop.s1.0.0"]
        assert result.log[2]["slots"] == [("D", packet, "silent", 1)]
        assert result.revisions == {"B": 1, "C": 1, "D": 1}
        assert result.states == {
            "B": {"seed": 42},
            "C": {"seed": 13},
            "D": {"seed": 10},
        }
        print(order, result.log, result.revisions)
        return result


def test_completion_order_is_not_logical_order():
    assert asyncio.run(trace("BC")) == asyncio.run(trace("CB"))


def test_zero_idle_future_source_and_limit():
    sim = simulation({4: [Slot("B", "n", 1)]}, [external("B", 3)] * 2)
    initial = sim.snapshot()

    async def react(req):
        assert len(req["inbox"]) == 1
        return proposal(req)

    assert asyncio.run(sim.advance(0, react)) == initial
    idle = asyncio.run(sim.advance(4, react))
    assert idle.pending == [external("B", 3)]
    assert not any(row["arrivals"] for row in idle.log[:3])
    limit = asyncio.run(sim.advance(1, react))
    assert limit.step == 5 and not limit.pending
    assert limit.log[4]["sent"][0]["available_step"] == 5
    assert asyncio.run(sim.advance(1, react)).pending == limit.log[4]["sent"]


def test_expected_failure_and_skip_close_inputs_without_mutation():
    sim = simulation({1: [Slot("C", "n", 1, skip=True), Slot("B", "n", 2)]})

    async def react(req):
        assert req["agent_id"] == "B"
        req["state"]["old"].append(5)
        req["inbox"][0]["message"]["body"].clear()
        return proposal(req, "error")

    result = asyncio.run(sim.advance(2, react))
    assert result.states == simulation().snapshot().states
    assert result.log[1]["arrivals"][0] == external("B")
    assert [s[2] for s in result.log[1]["slots"]] == ["skipped", "failed"]
    assert not result.pending and not result.log[1]["sent"]


def test_duplicate_slot_before_any_call():
    sim = simulation({1: [Slot("B", "n", 1)] * 2})
    with pytest.raises(ValueError, match="duplicate"):
        asyncio.run(sim.advance(2, None))
    assert sim.snapshot().step == 1


@pytest.mark.parametrize(
    "field", ["version", "run_id", "activation_id", "attempt", "agent_id", "state_rev"]
)
def test_bad_second_proposal_rolls_back_whole_tick(field):
    sim = simulation()

    async def react(req):
        reply = proposal(req)
        if req["agent_id"] == "B":
            reply[field] = 999
        return reply

    before = asyncio.run(sim.advance(1, react))
    with pytest.raises(ValueError, match=field):
        asyncio.run(sim.advance(1, react))
    assert sim.snapshot() == before


def test_cancel_and_late_return_cannot_commit():
    async def run():
        sim = simulation()
        started, late, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def react(req):
            if req["agent_id"] == "B":
                started.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    late.set()
                    await release.wait()  # Simulate an uncooperative client.
            return proposal(req)

        async with asyncio.timeout(5):
            before = await sim.advance(1, react)
            task = asyncio.create_task(sim.advance(1, react, parallel=True))
            await started.wait()
            with pytest.raises(RuntimeError, match="already advancing"):
                await sim.advance(1, react)
            task.cancel()
            await late.wait()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert sim.snapshot() == before
            resumed = await sim.advance(1, react)
            assert len(resumed.log[1]["sent"]) == 2

    asyncio.run(run())


def test_unexpected_exception_joins_sibling():
    async def run():
        sim = simulation()
        ready, stopped = asyncio.Event(), asyncio.Event()

        async def react(req):
            if req["agent_id"] == "B":
                await ready.wait()
                raise RuntimeError("worker failed")
            ready.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        async with asyncio.timeout(5):
            before = await sim.advance(1, react)
            with pytest.raises(ExceptionGroup) as error:
                await sim.advance(1, react, parallel=True)
            assert isinstance(error.value.exceptions[0], RuntimeError)
            assert stopped.is_set() and sim.snapshot() == before

    asyncio.run(run())


def test_other_news_waits_and_serial_calls_follow_the_plan():
    extra = external("B", 2)
    extra["message"]["news_id"] = "other"
    plan = {
        2: [Slot("C", "n", 1), Slot("B", "n", 2)],
        3: [Slot("B", "other", 3)],
    }
    sim = simulation(plan, [external("B"), extra, external("C")])
    calls = []

    async def react(req):
        calls.append(
            (req["agent_id"], req["inbox"][0]["delivery_id"], req["state_rev"])
        )
        assert len(req["inbox"]) == 1
        return proposal(req, "silent")

    result = asyncio.run(sim.advance(4, react))
    assert calls == [("C", "dC.1", 0), ("B", "dB.1", 0), ("B", "dB.2", 1)]
    assert result.revisions["B"] == 2 and not result.pending


def test_parent_must_belong_to_reserved_packet():
    sim = simulation()

    async def react(req):
        return proposal(req) | {"parent_message_id": "foreign"}

    with pytest.raises(ValueError, match="parent"):
        asyncio.run(sim.advance(2, react))
    assert sim.snapshot().step == 1 and not sim.snapshot().pending


def test_serial_cancel_stops_dispatch_and_counts_only_started_calls():
    async def run():
        sim = simulation()
        started = asyncio.Event()
        calls = []

        async def react(req):
            calls.append((req["agent_id"], req["attempt"]))
            if len(calls) == 1:
                started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    return proposal(req)
            return proposal(req)

        async with asyncio.timeout(5):
            before = await sim.advance(1, react)
            task = asyncio.create_task(sim.advance(1, react))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert sim.snapshot() == before
            assert calls == [("C", 1)]
            await sim.advance(1, react)
            assert calls == [("C", 1), ("C", 2), ("B", 1)]

    asyncio.run(run())


@pytest.mark.parametrize("parallel", [False, True])
def test_replay_after_cancellation_cannot_commit_old_reply(parallel):
    async def run():
        sim = simulation({1: [Slot("C", "n", 13)]})
        ready = asyncio.Event()
        requests, cached = [], []

        async def react(req):
            requests.append(req)
            if len(requests) == 1:
                cached.append(proposal(req) | {"next_state": {"late": True}})
                ready.set()
                await asyncio.Event().wait()
            if len(requests) == 2:
                return cached[0]
            return proposal(req)

        async with asyncio.timeout(5):
            before = await sim.advance(1, react)
            task = asyncio.create_task(sim.advance(1, react, parallel=parallel))
            await ready.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            with pytest.raises(ValueError, match="attempt"):
                await sim.advance(1, react, parallel=parallel)
            assert sim.snapshot() == before
            result = await sim.advance(1, react, parallel=parallel)
            assert [r["attempt"] for r in requests] == [1, 2, 3]
            assert all(r | {"attempt": 1} == requests[0] for r in requests)
            assert result.states["C"] == {"seed": 13}
            assert result.revisions["C"] == 1
            assert len(result.log[1]["sent"]) == 1

    asyncio.run(run())


def test_sink_publication_and_snapshot_isolation():
    sim = simulation({1: [Slot("D", "n", 9)]}, [external("D")])

    async def react(req):
        return proposal(req)

    result = asyncio.run(sim.advance(2, react))
    assert result.log[1]["sent"] == []
    (message,) = result.log[1]["publications"]
    assert message["message_id"] == "loop.s1.0"
    assert message["parent_message_id"] == "m1"
    assert message["body"] == BODY
    result.log.clear()
    assert len(sim.snapshot().log) == 2


def test_selection_survives_rollback_without_repeated_scoring():
    class Selector:
        def validate(self, agents, plan):
            assert "C" in agents and 1 in plan

        def decide(self, *, agent, step, inbox, history):
            assert agent == "C" and step == 1 and not list(history())
            assert inbox == [external("C")]
            scores.append(agent)
            return dict(action="call", selection_ns=3, feature_ns=1)

    scores = []
    sim = Simulation(
        "r",
        {"C": {}},
        {},
        [external("C")],
        {1: [Slot("C", "n", 1)]},
        selector=Selector(),
    )

    async def react(req):
        if req["attempt"] == 1:
            return proposal(req) | {"state_rev": 999}
        return proposal(req, "silent")

    with pytest.raises(ValueError, match="state_rev"):
        asyncio.run(sim.advance(2, react))
    assert sim.snapshot().step == 1
    result = asyncio.run(sim.advance(1, react))
    assert scores == ["C"] and len(sim.timings) == 1
    (decision,) = result.log[1]["decisions"]
    assert decision["action"] == "call" and "selection_ns" not in decision


def test_cancel_coordinator_before_parallel_dispatch(monkeypatch):
    async def run():
        sim = simulation()
        calls, children = [], []
        create = asyncio.TaskGroup.create_task

        async def react(req):
            calls.append((req["agent_id"], req["attempt"]))
            return proposal(req)

        def cancel_before_start():
            assert len(children) == 2 and not calls
            coordinator.cancel()

        def schedule(group, coro, **kwargs):
            # Queue cancellation ahead of both workers, after synchronous setup.
            if not children:
                asyncio.get_running_loop().call_soon(cancel_before_start)
            child = create(group, coro, **kwargs)
            children.append(child)
            return child

        async with asyncio.timeout(5):
            before = await sim.advance(1, react)
            with monkeypatch.context() as patch:
                patch.setattr(asyncio.TaskGroup, "create_task", schedule)
                coordinator = asyncio.create_task(sim.advance(1, react, parallel=True))
                with pytest.raises(asyncio.CancelledError):
                    await coordinator
            assert not calls and all(child.done() for child in children)
            assert sim.snapshot() == before
            await sim.advance(1, react, parallel=True)
            assert sorted(calls) == [("B", 1), ("C", 1)]

    asyncio.run(run())


def test_history_is_scoped_frozen_and_isolated_after_skip():
    readers = []

    class Selector:
        def validate(self, agents, plan):
            pass

        def decide(self, *, history, **kwargs):
            readers.append(history)
            return {"action": "skip"}

    other = external("B", 2)
    other["message"]["news_id"] = "other"
    latest = external("B", 3)
    latest["message"].update(parent_message_id="m1", sender="D")
    sim = Simulation(
        "run",
        {"B": {}, "C": {}},
        {},
        [external("B"), external("C"), other, latest],
        {t: [Slot("B", "n", t)] for t in (1, 3)},
        selector=Selector(),
    )
    view = asyncio.run(sim.advance(4, None))
    assert list(readers[0]()) == []
    assert list(readers[1]()) == [external("B")]
    next(readers[1]())["message"]["body"]["text"] = "changed"
    assert list(readers[1]()) == [external("B")]
    assert sim.snapshot() == view
