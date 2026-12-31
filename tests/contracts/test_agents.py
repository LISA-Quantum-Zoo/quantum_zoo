"""QZ-23. Offline probes for adapters, independent of model mathematics.

Run from the repository root: python -m pytest -q tests/contracts/test_agents.py
For an optional external check, in a separate environment install the model and
put the following in local_agent.py outside tests (run explicitly with
python -m pytest -q local_agent.py):

    import sys
    sys.path.insert(0, "tests/contracts")
    from test_agents import check_agent
    from my_package import Agent, ProbeAdapter

    def test_local():
        check_agent(lambda: ProbeAdapter(Agent(memory={})), "llm")

Each factory call returns a fresh instrumented adapter. Record actual method
names in calls and generator/measurement counts in effects. Record the packet
at the model boundary in received. Normalize a successful proposal to outcome,
optional body and parent_message_id, and next_state. Only apply() commits it.
For LLMs expose the full proposed memory as next_state and the committed
memory in snapshot() when observable. Normalize failures to outcome=error
without next_state, body or parent. For scripted models pass expected_effects to check the activation count of
generations or measurements. Leave it unset for model-specific behavior.
Use a working copy for mutable models. Expose a stable public dict in snapshot()
or Unavailable(reason) when no observation is allowed. The latter cannot prove
private state isolation. Agree permitted observations with model authors first.
A failure such as 'llm / reply: body.emotion' identifies the adapter kind,
operation and offending field. Omit expected for a non-scripted response.
"""

from copy import deepcopy
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class Unavailable:
    reason: str


def packet(*, earlier=False):
    # Synthetic QZ-18 variant with C -> D. Both publications follow m1.
    if earlier:
        return [delivery("A", "m0", "d0", 0)]
    return [
        delivery(sender, mid, key, 1)
        for sender, mid, key in [("B", "m2", "d5"), ("C", "m3", "d3")]
    ]


def delivery(sender, mid, key, step):
    return {
        "delivery_id": key,
        "recipient": "D",
        "available_step": step + 1,
        "message": {
            "news_id": "n1" if step else "n0",
            "message_id": mid,
            "parent_message_id": "m1" if step else None,
            "sender": sender,
            "sent_step": step,
            "body": {"text": "Open at noon", "emotion": "neutral"},
        },
    }


def observe(agent, kind):
    before = deepcopy((agent.calls, agent.effects))
    first = deepcopy(agent.snapshot())
    second = agent.snapshot()
    assert before == (agent.calls, agent.effects), f"{kind} / snapshot: side effect"
    assert first == second, f"{kind} / snapshot: unstable observation"
    if isinstance(first, Unavailable):
        reason = first.reason
        assert isinstance(reason, str) and reason.strip(), (
            f"{kind} / snapshot: invalid reason"
        )
    else:
        assert isinstance(first, dict), f"{kind} / snapshot: expected mapping"
    return first


def validate(reply, inbox, kind):
    rule = f"{kind} / reply"
    assert isinstance(reply, dict), f"{rule}: expected mapping"
    outcome = reply.get("outcome")
    if kind == "llm" and outcome == "error":
        for field in ("next_state", "body", "parent_message_id", "text"):
            assert field not in reply, f"{rule}: error with {field}"
        return
    assert reply.get("next_state") is not None, f"{rule}: next_state"
    assert outcome in ("silent", "forward"), f"{rule}: outcome"
    if outcome == "silent":
        assert "text" not in reply, f"{rule}: silent with text"
        assert "body" not in reply, f"{rule}: silent with body"
        assert "parent_message_id" not in reply, f"{rule}: silent with parent"
        return
    parents = [item["message"]["message_id"] for item in inbox]
    assert reply.get("parent_message_id") in parents, f"{rule}: parent_message_id"
    body = reply.get("body")
    assert isinstance(body, dict), f"{rule}: body"
    # Mirror QZ-13 Body until it is available on main.
    for field in body:
        assert field in ("text", "emotion"), f"{rule}: body.{field} is forbidden"
    text = body.get("text")
    assert isinstance(text, str) and text.strip(), f"{rule}: body.text"
    colors = ("negative", "neutral", "positive")
    assert body.get("emotion") in colors, f"{rule}: body.emotion"


def slot(agent, inbox, kind, *, skip=False):
    if not inbox:
        return "empty"
    if skip:
        return "skipped"
    original = deepcopy(inbox)
    before = observe(agent, kind)
    reply = agent.propose(inbox)
    if not isinstance(before, Unavailable):
        after = observe(agent, kind)
        assert after == before, f"{kind} / propose: state changed before apply"
    assert hasattr(agent, "received"), f"{kind} / receive: missing received"
    assert inbox == original == agent.received, f"{kind} / receive: packet changed"
    validate(reply, original, kind)
    if reply["outcome"] == "error":
        return "error"
    check_memory = kind == "llm" and isinstance(before, dict)
    if check_memory:
        expected = deepcopy(reply["next_state"])
    agent.apply(reply["next_state"])
    if check_memory:
        assert observe(agent, kind) == expected, f"{kind} / apply: next_state"
    return reply["outcome"]


def check_agent(factory, kind, expected=None, *, expected_effects=None):
    agent, peer = factory(), factory()
    assert agent is not peer, f"{kind} / factory: reused instance"
    initial = observe(agent, kind)
    untouched = observe(peer, kind)
    assert slot(agent, [], kind) == "empty"
    assert slot(agent, packet(earlier=True), kind, skip=True) == "skipped"
    assert not agent.calls, f"{kind} / skip: unexpected call"
    assert observe(agent, kind) == initial, f"{kind} / skip: state changed"

    baseline = agent.effects
    result = slot(agent, packet(), kind)
    if expected_effects is not None:
        delta = agent.effects - baseline
        assert delta == expected_effects, (
            f"{kind} / activate: effects {delta} != {expected_effects}"
        )
    methods = ["react"] if kind == "llm" else ["receive_messages", "emit_message"]
    assert agent.calls == methods, f"{kind} / activate: {agent.calls} != {methods}"
    if expected is not None:
        assert result == expected, f"{kind} / reply: expected {expected}"
    final = observe(agent, kind)
    other = observe(peer, kind)
    if isinstance(untouched, dict) and isinstance(other, dict):
        for key in untouched.keys() | other.keys():
            assert untouched.get(key) == other.get(key), f"{kind} / isolation: {key}"
    assert other == untouched, f"{kind} / isolation: peer snapshot changed"
    assert not peer.calls, f"{kind} / isolation: peer called"
    return final


class Probe:
    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = []
        self.effects = 0

    def snapshot(self):
        return self.state

    def apply(self, state):
        self.state.clear()
        self.state.update(state)


class Physical(Probe):
    def __init__(self, outcome):
        super().__init__(outcome)
        self.state = {"sign": -1}

    def receive_messages(self, inbox):
        self.calls.append("receive_messages")
        self.received = deepcopy(inbox)

    def emit_message(self):
        self.calls.append("emit_message")
        return proposal(self.outcome, {"sign": 1})

    def propose(self, inbox):
        self.receive_messages(inbox)
        return self.emit_message()


class Quantum(Physical):
    def __init__(self, outcome):
        super().__init__(outcome)
        self.state = {"observation": 0.25}

    def emit_message(self):
        self.calls.append("emit_message")
        self.effects += 1
        return proposal(self.outcome, {"observation": 0.75})


class Language(Probe):
    def __init__(self, outcome):
        super().__init__(outcome)
        self.state = {"seen": []}

    def react(self, inbox):
        self.calls.append("react")
        self.effects += 1
        self.received = deepcopy(inbox)
        if self.outcome == "error":
            return {"outcome": "error", "code": "invalid_output"}
        return proposal(self.outcome, {"seen": ["n1"]})

    def propose(self, inbox):
        return self.react(inbox)


def proposal(outcome, state):
    reply = {"outcome": outcome, "next_state": state}
    if outcome == "forward":
        reply["parent_message_id"] = "m2"
        reply["body"] = {"text": "Open at noon", "emotion": "positive"}
    return reply


@pytest.mark.parametrize("outcome", ["forward", "silent"])
@pytest.mark.parametrize(
    ("kind", "model", "state"),
    [
        ("classical", Physical, {"sign": 1}),
        ("quantum", Quantum, {"observation": 0.75}),
        ("llm", Language, {"seen": ["n1"]}),
    ],
)
def test_interface(kind, model, state, outcome):
    effects = 0 if kind == "classical" else 1
    result = check_agent(
        lambda: model(outcome), kind, outcome, expected_effects=effects
    )
    assert result == state


def test_shared_memory():
    shared = {"seen": []}

    def factory():
        agent = Language("silent")
        agent.state = shared
        return agent

    with pytest.raises(AssertionError, match="llm / isolation: seen"):
        check_agent(factory, "llm")


def test_snapshot_cannot_generate():
    class Impure(Language):
        reads = 0

        def snapshot(self):
            self.reads += 1
            if self.reads == 2:
                self.react([])
            return self.state

    agent = Impure("forward")
    with pytest.raises(AssertionError, match="llm / snapshot: side effect"):
        observe(agent, "llm")
    assert agent.calls == ["react"]


def test_no_extra_measurement():
    class Hidden(Quantum):
        def snapshot(self):
            return Unavailable("No cached observation")

    result = check_agent(lambda: Hidden("silent"), "quantum", "silent")
    assert isinstance(result, Unavailable)


@pytest.mark.parametrize(
    ("outcome", "body", "rule"),
    [
        (
            "forward",
            {"text": "x", "emotion": "positive", "sender": "fake"},
            "body.sender",
        ),
        ("forward", {"text": "x"}, "body.emotion"),
        ("forward", {"text": "x", "emotion": "other"}, "body.emotion"),
        ("silent", {"text": "x", "emotion": "neutral"}, "silent with body"),
    ],
)
def test_reject_before_commit(outcome, body, rule):
    class Broken(Language):
        def react(self, inbox):
            return {**super().react(inbox), "body": body}

    agent = Broken(outcome)
    with pytest.raises(AssertionError, match=f"llm / reply: {rule}"):
        slot(agent, packet(), "llm")
    assert agent.state == {"seen": []}


def test_reordered_deliveries():
    class Reversed(Physical):
        def receive_messages(self, inbox):
            super().receive_messages(inbox[::-1])

    with pytest.raises(AssertionError, match="classical / receive: packet changed"):
        check_agent(lambda: Reversed("forward"), "classical")


@pytest.mark.parametrize("invalid", [False, True])
def test_reject_early_mutation(invalid):
    class Eager(Language):
        def react(self, inbox):
            reply = super().react(inbox)
            self.state["seen"].append("n1")
            if invalid:
                del reply["body"]["emotion"]
            return reply

        def apply(self, state):
            pytest.fail("apply must not run after premature mutation")

    with pytest.raises(AssertionError, match="llm / propose: state changed"):
        check_agent(lambda: Eager("forward"), "llm")


def test_double_measurement():
    class Twice(Quantum):
        def emit_message(self):
            self.effects += 1
            return super().emit_message()

    with pytest.raises(AssertionError, match="quantum / activate: effects 2 != 1"):
        check_agent(lambda: Twice("silent"), "quantum", expected_effects=1)


def test_missing_received():
    class Missing(Language):
        def react(self, inbox):
            reply = super().react(inbox)
            del self.received
            return reply

    with pytest.raises(AssertionError, match="llm / receive: missing received"):
        check_agent(lambda: Missing("silent"), "llm")


def test_invalid_reason():
    class Hidden(Quantum):
        def snapshot(self):
            return Unavailable(None)

    with pytest.raises(AssertionError, match="quantum / snapshot: invalid reason"):
        observe(Hidden("silent"), "quantum")


@pytest.mark.parametrize("outcome", ["silent", "forward"])
@pytest.mark.parametrize("merge", [False, True])
def test_llm_requires_full_replacement(outcome, merge):
    class Broken(Language):
        def __init__(self):
            super().__init__(outcome)
            self.state["obsolete"] = True

        def apply(self, state):
            if merge:
                self.state.update(state)

    with pytest.raises(AssertionError, match="llm / apply: next_state"):
        check_agent(Broken, "llm")


def test_llm_error_preserves_memory():
    class Failed(Language):
        def apply(self, state):
            pytest.fail("error must not commit")

    result = check_agent(lambda: Failed("error"), "llm", "error", expected_effects=1)
    assert result == {"seen": []}


def test_double_generation():
    class Twice(Language):
        def react(self, inbox):
            self.effects += 1
            return super().react(inbox)

    with pytest.raises(AssertionError, match="llm / activate: effects 2 != 1"):
        check_agent(lambda: Twice("silent"), "llm", expected_effects=1)
