"""Executable QZ-15 examples for one recipient and one news item per run."""

from dataclasses import dataclass, field

import pytest


@dataclass
class Probe:
    history: dict[str, int] = field(default_factory=dict)
    pending: list[str] = field(default_factory=list)
    events: list[tuple] = field(default_factory=list)
    calls: list[tuple] = field(default_factory=list)
    publications: list[str] = field(default_factory=list)
    diagnostics: list[tuple] = field(default_factory=list)
    memory: tuple = ()
    rev: int = 4

    def slot(self, step, arrivals=(), *, scheduled=True, skip=False, replies=()):
        # Arrivals are already available, in the order fixed by the plan.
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
            self.calls.append((activation, attempt, packet, self.rev, self.memory))
            if outcome == "timeout" and attempt < len(replies):
                self.events.append(("retry_pending", activation, attempt))
                continue
            if outcome in ("timeout", "invalid_output"):
                self.diagnostics.append((activation, packet, outcome))
                self.events.append(("failed", activation, None))
                return
            assert outcome in ("silent", "forward")
            self.memory = ("n1",)
            self.rev += 1
            if outcome == "forward":
                self.publications.append(activation)
            self.events.append((outcome, activation, int(outcome == "forward")))
            return


def test_skip_exhausts_packet_but_new_delivery_allows_a_new_decision():
    d = Probe()
    d.slot(2, ("d3", "d5"), skip=True)
    assert d.events[-2:] == [
        ("reserved", "s2-D-0", ("d3", "d5")),
        ("skipped", "s2-D-0", None),
    ]
    d.slot(3)
    assert d.events[-1] == ("empty", 3)
    assert not d.pending and not d.calls
    assert (d.rev, d.memory) == (4, ())
    d.slot(4, ("d3", "d6"), replies=("forward",))
    assert d.history == {"d3": 2, "d5": 2, "d6": 4}
    assert d.calls == [("s4-D-0", 1, ("d6",), 4, ())]
    assert d.events[-1] == ("forward", "s4-D-0", 1)
    assert (d.rev, d.memory) == (5, ("n1",))
    d.slot(5, ("d7",))
    assert d.history["d7"] == 5 and not d.pending
    assert d.publications == ["s4-D-0"] and len(d.calls) == 1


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
    assert len(d.calls) == int(not skip) and not d.publications


def test_unscheduled_inputs_wait_and_retry_reuses_the_reserved_snapshot():
    d = Probe()
    d.slot(2, ("d3",), scheduled=False)
    assert d.events == [("received", 2, "d3"), ("unscheduled", 2)]
    assert d.pending == ["d3"] and not d.calls
    d.slot(3, ("d5",), replies=("timeout", "forward"))
    assert d.calls == [("s3-D-0", i, ("d3", "d5"), 4, ()) for i in (1, 2)]
    assert d.events[-2:] == [("retry_pending", "s3-D-0", 1), ("forward", "s3-D-0", 1)]
    assert not d.pending and not d.diagnostics
    assert d.rev == 5 and d.publications == ["s3-D-0"]


def test_silence_advances_revision_even_if_snapshot_is_unchanged():
    d = Probe(memory=("n1",))
    d.slot(2, ("d3",), replies=("silent",))
    assert (d.rev, d.memory) == (5, ("n1",))
