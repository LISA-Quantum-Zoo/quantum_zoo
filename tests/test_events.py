import json

import pytest
from examples.event_runs import CONFIG, generate, publish

from quantum_zoo.storage.events import Journal, read_run


def test_read_without_simulator(tmp_path):
    generate(tmp_path, "ok")
    run = read_run(tmp_path, "ok")
    assert run.status == "complete" and run.last_closed_step == 3
    assert run.open_activations == []
    assert [r["seq"] for r in run.rows] == list(range(len(run.rows)))
    path = run.select(news_id="n")
    assert [
        (r["step"], r["data"]["recipient"]) for r in path if r["kind"] == "delivered"
    ] == [(1, "B"), (2, "D"), (3, "E")]
    assert [
        r["data"]["parent_message_id"] for r in path if r["kind"] == "published"
    ] == [None, "mA", "mB"]
    assert [r["data"]["agent_id"] for r in path if r["kind"] == "decision"] == [
        "B",
        "D",
    ]
    assert run.costs()["calls"] == 3
    assert run.costs("slotB") == dict(
        attempts=2,
        confirmed_calls=2,
        unknown_calls=0,
        calls=2,
        input_tokens=64,
        output_tokens=8,
    )
    rows = run.select(activation_id="slotB")
    assert [r["kind"] for r in rows].count("committed") == 1
    assert [r["data"]["attempt"] for r in rows if r["kind"] == "attempt_finished"] == [
        1,
        2,
    ]
    with pytest.raises(KeyError):
        run.costs("not-a-slot")


def test_same_ids_are_local_and_skipping_changes_delivery(tmp_path):
    generate(tmp_path, "first")
    generate(tmp_path, "second", skip=True)
    with pytest.raises(FileExistsError):
        generate(tmp_path, "first")
    for name, reached in [("first", True), ("second", False)]:
        run = read_run(tmp_path, name)
        rows = run.select(news_id="n")
        assert {r["run_id"] for r in rows} == {name}
        assert (
            any(
                r["kind"] == "delivered" and r["data"]["recipient"] == "E" for r in rows
            )
            == reached
        )
        assert [r["kind"] for r in run.select(activation_id="slotE")] == ["slot"]
        assert run.costs("slotD")["calls"] == int(reached)
    assert run.select(activation_id="slotD")[-1]["data"]["outcome"] == "skipped"


def test_paid_reply_without_commit(tmp_path):
    generate(tmp_path, "cut", interrupt=True)
    run = read_run(tmp_path, "cut")
    assert (run.status, run.last_closed_step, run.open_activations) == (
        "incomplete",
        0,
        ["slotB"],
    )
    assert run.costs()["calls"] == 2
    assert not any(r["kind"] == "committed" for r in run.rows)
    assert [r["data"]["message_id"] for r in run.rows if r["kind"] == "published"] == [
        "mA"
    ]


KEY = dict(activation_id="a", agent_id="B", news_id="n")
CALL = dict(activation_id="a", attempt=1)


def begin(log, policy="full", **overrides):
    publish(log, "A", "B", 0)
    log.emit("slot", role="llm", **KEY)
    d = dict(
        **KEY,
        policy=policy,
        delivery_ids=["dB"],
        action="call",
        reason="full",
        score=None,
        threshold=None,
        q=None,
        draw=None,
        features=None,
        feature_ns=None,
        selection_ns=None,
    )
    d.update(overrides)
    log.emit("decision", **d)


def test_threshold_skip_is_not_silence(tmp_path):
    with Journal(tmp_path, "run", **(CONFIG | dict(policy="threshold"))) as log:
        begin(
            log,
            "threshold",
            action="skip",
            reason="below_threshold",
            score=0.12,
            threshold=0.2,
            features=dict(batch_size=1, distinct_senders=1, prior_deliveries=0),
            feature_ns=11,
            selection_ns=15,
        )
        with pytest.raises(ValueError):
            log.emit("attempt_started", **CALL)
        with pytest.raises(ValueError):
            log.emit("committed", activation_id="a", outcome="silent", state_rev=1)
        log.emit("committed", activation_id="a", outcome="skipped", state_rev=0)
        with pytest.raises(ValueError):
            log.emit("committed", activation_id="a", outcome="skipped", state_rev=0)
    assert read_run(tmp_path, "run").costs()["calls"] == 0


@pytest.mark.parametrize(
    "called,error,total",
    [(False, "budget", 0), (None, "transport", None), (True, "invalid_output", 1)],
)
def test_unknown_is_not_zero(tmp_path, called, error, total):
    with Journal(tmp_path, "run", **CONFIG) as log:
        begin(log)
        log.emit("attempt_started", **CALL)
        assert read_run(tmp_path, "run").costs()["calls"] is None
        log.emit(
            "attempt_finished",
            **CALL,
            called=called,
            error=error,
            elapsed_ms=None,
            usage=dict(input_tokens=None, output_tokens=None),
            outcome="error",
        )
        log.emit("committed", activation_id="a", outcome="failed", state_rev=0)
    cost = read_run(tmp_path, "run").costs()
    assert cost["calls"] == total and cost["attempts"] == 1
    assert cost["input_tokens"] == (0 if called is False else None)


def test_no_raw_errors_or_extra_metadata(tmp_path, monkeypatch):
    secret = "Bearer example-test-token"
    monkeypatch.setenv("MODEL_TOKEN", secret)
    with pytest.raises(ValueError):
        Journal(tmp_path, "bad", **CONFIG, api_key=secret)
    with Journal(tmp_path, "run", **CONFIG) as log:
        begin(log)
        log.emit("attempt_started", **CALL)
        log.emit(
            "attempt_finished",
            **CALL,
            called=None,
            error=secret,
            elapsed_ms=1,
            usage=dict(input_tokens=None, output_tokens=None),
            outcome="error",
        )
    assert secret not in (tmp_path / "run" / "events.jsonl").read_text()
    assert read_run(tmp_path, "run").rows[-1]["data"]["error"] == "other"


def test_reject_stale_response_and_wrong_parent(tmp_path):
    with Journal(tmp_path, "run", **CONFIG) as log:
        begin(log)
        with pytest.raises(ValueError):
            log.emit("step_closed", snapshot_id=None)
        with pytest.raises(ValueError):
            log.complete(1)
        for i in [1, 2]:
            log.emit("attempt_started", activation_id="a", attempt=i)
            reply = dict(
                activation_id="a",
                attempt=1,
                called=True,
                error=None,
                elapsed_ms=3,
                usage=dict(input_tokens=2, output_tokens=1),
                outcome="forward",
            )
            if i == 2:
                with pytest.raises(ValueError):
                    log.emit("attempt_finished", **reply)
            log.emit("attempt_finished", **(reply | dict(attempt=i)))
        log.emit("committed", activation_id="a", outcome="forward", state_rev=1)
        with pytest.raises(ValueError):
            log.emit(
                "published",
                activation_id="a",
                news_id="n",
                message_id="mB",
                sender="B",
                parent_message_id="mX",
            )
        with pytest.raises(ValueError):
            log.emit("step_closed", snapshot_id=None)


def test_availability_and_route_identity(tmp_path):
    with Journal(tmp_path, "run", **CONFIG) as log:
        log.emit(
            "published",
            activation_id=None,
            news_id="n",
            message_id="m",
            sender="A",
            parent_message_id=None,
        )
        d = dict(delivery_id="x", recipient="B", message_id="m")
        with pytest.raises(ValueError):
            log.emit("planned", **d, available_step=0)
        log.emit("planned", **d, available_step=1)
        with pytest.raises(ValueError):
            log.emit("planned", **(d | dict(delivery_id="y")), available_step=1)
        with pytest.raises(ValueError):
            log.emit("delivered", **d)
        log.emit("step_closed", snapshot_id=None)
        with pytest.raises(ValueError):
            log.emit("step_closed", snapshot_id=None)
        log.emit("delivered", **d)
        with pytest.raises(ValueError):
            log.emit("delivered", **d)


def test_unterminated_tail_and_corrupt_middle(tmp_path):
    generate(tmp_path, "run")
    file = tmp_path / "run" / "events.jsonl"
    original = file.read_bytes()
    file.write_bytes(original[:-4])
    run = read_run(tmp_path, "run")
    assert run.status == "truncated_tail" and run.last_closed_step == 3
    assert run.costs()["calls"] == 3
    lines = original.splitlines(keepends=True)
    for replacement in [
        b"oops\n",
        b'{"seq":1,"seq":1}\n',
        lines[2],
        json.dumps(json.loads(lines[1]) | {"run_id": "other"}).encode() + b"\n",
    ]:
        file.write_bytes(lines[0] + replacement + b"".join(lines[2:]))
        with pytest.raises(ValueError, match="line 2"):
            read_run(tmp_path, "run")


def test_random_call_at_boundary_and_missing_usage(tmp_path):
    with Journal(tmp_path, "run", **(CONFIG | dict(policy="random"))) as log:
        begin(log, "random", reason="random_call", draw=0.25, q=0.25)
        log.emit("attempt_started", **CALL)
        log.emit(
            "attempt_finished",
            **CALL,
            outcome="silent",
            called=True,
            usage=dict(input_tokens=8, output_tokens=None),
            error=None,
            elapsed_ms=1,
        )
        with pytest.raises(ValueError, match="revision"):
            log.emit("committed", activation_id="a", outcome="silent", state_rev=0)
        log.emit("committed", activation_id="a", outcome="silent", state_rev=1)
        log.emit("step_closed", snapshot_id=None)
    cost = read_run(tmp_path, "run").costs()
    assert (
        cost["calls"] == 1
        and cost["input_tokens"] == 8
        and cost["output_tokens"] is None
    )


def test_last_step_publication_is_not_delivery(tmp_path):
    with Journal(tmp_path, "zero", **(CONFIG | dict(horizon=0))) as log:
        log.emit(
            "published",
            activation_id=None,
            news_id="n",
            message_id="m",
            sender="A",
            parent_message_id=None,
        )
        log.emit(
            "planned", delivery_id="d", recipient="B", message_id="m", available_step=1
        )
        log.emit("step_closed", snapshot_id=None)
        log.complete(0)
        with pytest.raises(ValueError):
            log.complete(0)
    run = read_run(tmp_path, "zero")
    assert run.status == "complete"
    assert [r["kind"] for r in run.select(news_id="n")] == ["published", "planned"]


def test_full_slot_needs_decision_and_entire_packet(tmp_path):
    with Journal(tmp_path, "run", **CONFIG) as log:
        with pytest.raises(ValueError, match="inbox"):
            begin(log, delivery_ids=["missing"])
        with pytest.raises(ValueError, match="incomplete"):
            log.emit("step_closed", snapshot_id=None)
    assert read_run(tmp_path, "run").open_activations == ["a"]
