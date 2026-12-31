"""Executable QZ-15 examples for one recipient and one news item per run."""

from dataclasses import dataclass, field

import pytest


@dataclass
class Probe:
    history: dict[str, int] = field(default_factory=dict)
    pending: list[str] = field(default_factory=list)
    events: list[tuple] = field(default_factory=list)
    attempts: list[tuple] = field(default_factory=list)
    generator_calls: list[int | None] = field(default_factory=list)
    usage: dict[tuple, dict] = field(default_factory=dict)
    active: tuple | None = None
    publications: list[str] = field(default_factory=list)
    diagnostics: list[tuple] = field(default_factory=list)
    memory: tuple = ()
    rev: int = 4

    def slot(self, step, arrivals=(), *, scheduled=True, skip=False, replies=()):
        # IDs arrive preordered by (available_step, sender, delivery_id).
        for key in arrivals:
            if key not in self.history:
                self.history[key] = step
                self.events.append(("received", step, key))
                if not self.publications:
                    self.pending.append(key)
        if not scheduled or not self.pending:
            self.events.append(("unscheduled" if not scheduled else "empty", step))
            return

        packet = tuple(self.pending)
        self.pending.clear()
        activation = f"s{step}-D-0"
        self.events.append(("reserved", activation, packet))
        if skip:
            self.events.append(("skipped", activation, None))
            return

        # Scripted replies also bound the attempts allowed by this example.
        assert replies
        for attempt, outcome in enumerate(replies, 1):
            self.attempts.append((activation, attempt, packet, self.rev, self.memory))
            self.active = (activation, attempt)
            count = {"budget_denied": 0, "timeout": None}.get(outcome, 1)
            self.generator_calls.append(count)
            if outcome == "timeout" and attempt < len(replies):
                self.events.append(("retry_pending", activation, attempt))
                continue
            if outcome in ("timeout", "invalid_output", "budget_denied"):
                self.active = None
                self.diagnostics.append((activation, packet, outcome))
                self.events.append(("failed", activation, None))
                return
            self.accept(activation, attempt, outcome)
            return

    def accept(self, activation, attempt, outcome, *, usage=None):
        key = (activation, attempt)
        if usage is not None:
            index = next(i for i, row in enumerate(self.attempts) if row[:2] == key)
            assert self.generator_calls[index] in (None, usage["calls"])
            previous = self.usage.setdefault(key, dict(usage))
            assert previous == usage
            self.generator_calls[index] = usage["calls"]
        if self.active != (activation, attempt):
            self.diagnostics.append((activation, attempt, "late_reply"))
            return
        assert outcome in ("silent", "forward")
        self.active = None
        self.memory = ("n1",)
        self.rev += 1
        if outcome == "forward":
            self.publications.append(activation)
        self.events.append((outcome, activation, int(outcome == "forward")))


def test_skip_exhausts_packet_but_new_delivery_allows_a_new_decision():
    d = Probe()
    d.slot(2, ("d3", "d5"), skip=True)
    assert d.events[-2:] == [
        ("reserved", "s2-D-0", ("d3", "d5")),
        ("skipped", "s2-D-0", None),
    ]
    d.slot(3)
    assert d.events[-1] == ("empty", 3)
    assert d.history == {"d3": 2, "d5": 2}
    assert not d.pending and not d.attempts
    assert (d.rev, d.memory) == (4, ())
    d.slot(4, ("d3", "d6"), replies=("forward",))
    assert d.history == {"d3": 2, "d5": 2, "d6": 4}
    assert d.attempts == [("s4-D-0", 1, ("d6",), 4, ())]
    assert d.events[-1] == ("forward", "s4-D-0", 1)
    assert (d.rev, d.memory) == (5, ("n1",))
    d.slot(5, ("d7",))
    assert d.history["d7"] == 5 and not d.pending
    assert d.publications == ["s4-D-0"] and len(d.attempts) == 1


@pytest.mark.parametrize(
    ("skip", "replies", "event", "label", "rev"),
    [
        (True, (), "skipped", None, 4),
        (False, ("silent",), "silent", 0, 5),
        (False, ("timeout",), "failed", None, 4),
        (False, ("invalid_output", "forward"), "failed", None, 4),
    ],
)
def test_no_publication_does_not_imply_silence(skip, replies, event, label, rev):
    d = Probe()
    d.slot(2, ("d3",), skip=skip, replies=replies)
    assert d.events[-1] == (event, "s2-D-0", label)
    assert d.rev == rev and d.memory == (("n1",) if event == "silent" else ())
    assert d.diagnostics == (
        [("s2-D-0", ("d3",), replies[0])] if event == "failed" else []
    )
    d.slot(3, ("d3",))
    assert d.events[-1] == ("empty", 3)
    assert len(d.attempts) == int(not skip) and not d.publications


def test_unscheduled_inputs_wait_and_retry_reuses_the_reserved_snapshot():
    d = Probe()
    d.slot(2, ("d3",), scheduled=False)
    assert d.events == [("received", 2, "d3"), ("unscheduled", 2)]
    assert d.pending == ["d3"] and not d.attempts
    d.slot(3, ("d5",), replies=("timeout", "forward"))
    assert d.attempts == [("s3-D-0", i, ("d3", "d5"), 4, ()) for i in (1, 2)]
    assert d.events[-2:] == [("retry_pending", "s3-D-0", 1), ("forward", "s3-D-0", 1)]
    assert not d.pending and not d.diagnostics
    assert d.generator_calls == [None, 1]
    assert d.rev == 5 and d.publications == ["s3-D-0"]
    d.accept("s3-D-0", 1, "forward")
    assert d.diagnostics == [("s3-D-0", 1, "late_reply")]
    assert d.rev == 5 and d.publications == ["s3-D-0"]


def test_silence_advances_revision_even_if_snapshot_is_unchanged():
    d = Probe(memory=("n1",))
    d.slot(2, ("d3",), replies=("silent",))
    assert (d.rev, d.memory) == (5, ("n1",))


def test_budget_denial_counts_as_an_attempt_without_generation():
    d = Probe()
    d.slot(2, ("d3",), replies=("budget_denied",))
    assert len(d.attempts) == 1 and d.generator_calls == [0]
    assert d.events[-1] == ("failed", "s2-D-0", None)
    assert d.rev == 4 and not d.publications


@pytest.mark.parametrize(
    ("first", "rev", "memory"), [("silent", 5, ("n1",)), ("timeout", 4, ())]
)
def test_new_delivery_uses_last_accepted_snapshot(first, rev, memory):
    d = Probe()
    d.slot(2, ("d3", "d5"), replies=(first,))
    d.slot(4, ("d6",), replies=("forward",))
    assert d.attempts[1:] == [("s4-D-0", 1, ("d6",), rev, memory)]
    assert d.rev == rev + 1 and d.publications == ["s4-D-0"]


def test_late_usage_counts_once_without_reopening_failed_activation():
    d = Probe()
    d.slot(2, ("d3",), replies=("timeout",))
    assert d.generator_calls == [None]
    usage = {"calls": 1, "prompt_tokens": 68, "completion_tokens": 19}
    for _ in range(2):
        d.accept("s2-D-0", 1, "forward", usage=usage)
    assert d.generator_calls == [1]
    assert d.usage == {("s2-D-0", 1): usage}
    assert (d.rev, d.memory, d.publications) == (4, (), [])
    assert d.events[-1] == ("failed", "s2-D-0", None)
