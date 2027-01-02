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


FEATURES = dict(prior_deliveries=0, batch_size=1, distinct_senders=1)
THRESHOLD = dict(features=FEATURES, score=0.2, threshold=0.2, reason="equal_threshold")
RANDOM = dict(q=0.25, draw=0.25, reason="random_call")
FORCED = dict(action="skip", reason="forced_skip")


@pytest.mark.parametrize(
    "policy,valid,extra",
    [
        ("full", {}, dict(threshold=0.9, q=0.7, draw=0.2)),
        ("full", {}, dict(draw=0)),
        ("full", {}, dict(q=0)),
        ("full", {}, dict(features=FEATURES)),
        ("full", {}, dict(selection_ns=0)),
        ("threshold", THRESHOLD, dict(draw=0)),
        ("threshold", THRESHOLD, dict(q=0)),
        ("random", RANDOM, dict(threshold=0)),
        ("random", RANDOM, dict(features=FEATURES)),
        ("random", RANDOM, dict(score=0)),
        ("random", RANDOM, dict(feature_ns=0)),
        ("threshold", FORCED, THRESHOLD | FORCED),
        ("random", FORCED, RANDOM | FORCED),
        ("full", FORCED, dict(selection_ns=0)),
    ],
)
def test_incompatible_decision_fields(tmp_path, policy, valid, extra):
    with Journal(tmp_path, "run", **(CONFIG | dict(policy=policy))) as log:
        with pytest.raises(ValueError, match="unused decision field"):
            begin(log, policy, **(valid | extra))


@pytest.mark.parametrize("policy", ["full", "threshold", "random"])
def test_forced_skip_bypasses_selection(tmp_path, policy):
    with Journal(tmp_path, "run", **(CONFIG | dict(policy=policy, horizon=1))) as log:
        begin(log, policy, **FORCED)
        log.emit("committed", activation_id="a", outcome="skipped", state_rev=0)
        log.emit("step_closed", snapshot_id=None)
        log.complete(1)
    run = read_run(tmp_path, "run")
    run.validate_pilot(last_step=1)
    assert run.costs("a")["calls"] == 0


def test_reader_rejects_mixed_policy_in_complete_file(tmp_path):
    generate(tmp_path, "run")
    path = tmp_path / "run" / "events.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    decision = next(row for row in rows if row["kind"] == "decision")
    decision["data"].update(threshold=0.9, q=0.7, draw=0.2)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match=f"line {decision['seq'] + 1}$"):
        read_run(tmp_path, "run")


def test_pilot_checks_last_included_step_and_completion(tmp_path):
    generate(tmp_path, "ok")
    generate(tmp_path, "cut", interrupt=True)
    run = read_run(tmp_path, "ok")
    run.validate_pilot(last_step=3)
    with pytest.raises(ValueError, match="horizon"):
        run.validate_pilot(last_step=4)
    with pytest.raises(ValueError, match="incomplete"):
        read_run(tmp_path, "cut").validate_pilot(last_step=3)


@pytest.mark.parametrize("target", ["A", "B"])
def test_pilot_rejects_decision_after_root_or_forward(tmp_path, target):
    # Reuse the valid prefix through D's publication. Route D back to A or B.
    generate(tmp_path, "source")
    rows = read_run(tmp_path, "source").rows
    with Journal(tmp_path, "cycle", **(CONFIG | dict(graph_id="cycle"))) as log:
        for row in rows[1:]:
            log.emit(row["kind"], **row["data"])
            if row["kind"] == "published" and row["data"]["sender"] == "D":
                break
        route = dict(message_id="mD", delivery_id="back", recipient=target)
        log.emit("planned", **route, available_step=3)
        log.emit("step_closed", snapshot_id=None)
        log.emit("delivered", **route)
        key = dict(activation_id="late", agent_id=target, news_id="n")
        log.emit("slot", **key, role="llm")
        log.emit(
            "decision",
            **key,
            delivery_ids=["back"],
            policy="full",
            **FORCED,
            score=None,
            threshold=None,
            q=None,
            draw=None,
            features=None,
            feature_ns=None,
            selection_ns=None,
        )
        log.emit(
            "committed",
            activation_id="late",
            outcome="skipped",
            state_rev=int(target == "B"),
        )
        log.emit("step_closed", snapshot_id=None)
        log.complete(10)
    run = read_run(tmp_path, "cycle")
    assert run.status == "complete"
    with pytest.raises(ValueError, match="decision after publication"):
        run.validate_pilot(last_step=3)


def test_activation_queries_scan_stream_once(tmp_path):
    class CountedRows(list):
        scans = 0

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

    generate(tmp_path, "run")
    run = read_run(tmp_path, "run")
    run.rows = CountedRows(run.rows)
    rows = run.select(activation_id="slotB")
    rows.clear()
    assert [
        run.costs(key)["calls"] for key in ("slotB", "slotD", "slotE", "slotB")
    ] == [2, 1, 0, 2]
    assert run.select(activation_id="unknown") == []
    assert run.rows.scans == 1
