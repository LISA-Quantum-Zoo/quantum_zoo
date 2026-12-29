"""Synthetic examples for QZ-13. No graph, model or external service required."""

import json
from pathlib import Path

import pytest

# Import from the repository root even without a pytest pythonpath setting.
from src.quantum_zoo.contracts.message import (
    Body,
    Delivery,
    DeliveryRecord,
    Message,
    check_forward,
    unique_deliveries,
)


def record(key="d1", recipient="B", *, run="r1", **changes):
    fields = {
        "message_id": "m1",
        "news_id": "n1",
        "parent_message_id": None,
        "sender": "A",
        "sent_step": 0,
        "body": Body(text="Библиотека откроется в полдень.", emotion="neutral"),
    }
    message = Message(**(fields | changes))
    delivery = Delivery(
        delivery_id=key,
        recipient=recipient,
        available_step=message.sent_step + 1,
        message=message,
    )
    return DeliveryRecord(version="0.1", run_id=run, delivery=delivery)


def forward(key="d3", recipient="D", **changes):
    fields = {
        "message_id": "m2",
        "parent_message_id": "m1",
        "sender": "B",
        "sent_step": 1,
    }
    return record(key, recipient, **(fields | changes))


def test_documented_example_and_schema():
    path = Path(__file__).resolve().parents[1] / "docs/contracts/message.md"
    example = path.read_text(encoding="utf-8").split("```json")[1].split("```")[0]
    assert DeliveryRecord.model_validate_json(example) == record()
    schema = DeliveryRecord.model_json_schema()
    assert schema["properties"]["version"]["const"] == "0.1"
    assert "emotion" in schema["$defs"]["Body"]["required"]
    assert json.loads(record().model_dump_json()) == json.loads(example)


def test_reconstruct_fanout_and_forward_without_text_matching():
    rows = [record(), record("d2", "C"), forward(), forward("d4", "E")]
    first, second, third, fourth = unique_deliveries(rows)
    assert first.message == second.message
    assert third.message == fourth.message
    check_forward(third.message, [first])
    assert [
        (d.message.sender, d.recipient) for d in (first, second, third, fourth)
    ] == [
        ("A", "B"),
        ("A", "C"),
        ("B", "D"),
        ("B", "E"),
    ]


def test_transport_retry_and_new_publication_to_same_recipient():
    first = record()
    other = forward("d5", "B", sender="C", message_id="m3")
    check_forward(other.delivery.message, [record("d2", "C").delivery])
    items = unique_deliveries([first, record(), other])
    assert [d.delivery_id for d in items] == ["d1", "d5"]
    assert {d.recipient for d in items} == {"B"}
    independent = record("d6", news_id="n2", message_id="m4")
    assert len(unique_deliveries([first, independent])) == 2


@pytest.mark.parametrize(
    ("second", "error"),
    [
        (
            record(body=Body(text="Изменено", emotion="negative")),
            "delivery_id_conflict",
        ),
        (record("d2", "C", sender="X"), "message_id_conflict"),
        (record("d2", message_id="m2"), "news_id_conflict"),
        (record("d2"), "duplicate_target"),
        (record(run="r2"), "mixed_runs"),
    ],
)
def test_conflicts_preserve_original(second, error):
    original = record()
    with pytest.raises(ValueError, match=error):
        unique_deliveries([original, second])
    assert original == record()


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"news_id": "n2"}, "foreign_news"),
        ({"sent_step": 0}, "parent_not_available"),
        ({"sender": "C"}, "parent_not_available"),
        ({"parent_message_id": "unknown"}, "parent_not_available"),
        ({"parent_message_id": None}, "missing_parent"),
    ],
)
def test_invalid_forward(changes, error):
    with pytest.raises(ValueError, match=error):
        check_forward(forward(**changes).delivery.message, [record().delivery])


@pytest.mark.parametrize(
    ("path", "value", "error"),
    [
        ("version", "0.2", "literal_error"),
        ("delivery.available_step", 0, "delivery_time"),
        ("delivery.message.body.emotion", None, "missing"),
        ("delivery.message.body.emotion", "happy", "literal_error"),
        ("delivery.message.body.text", "  ", "string_pattern_mismatch"),
        ("delivery.message.body.sender", "X", "extra_forbidden"),
        ("delivery.message.sent_step", True, "int_type"),
        ("delivery.message.sent_step", -1, "greater_than_equal"),
        ("delivery.message.parent_message_id", "m1", "self_parent"),
        ("delivery.recipient", "x" * 97, "string_pattern_mismatch"),
        ("delivery.recipient", "a/b", "string_pattern_mismatch"),
    ],
)
def test_rejected_records(path, value, error):
    data = record().model_dump()
    field = data
    *parents, key = path.split(".")
    for parent in parents:
        field = field[parent]
    if value is None:
        del field[key]
    else:
        field[key] = value
    with pytest.raises(ValueError, match=error):
        DeliveryRecord.model_validate(data)
