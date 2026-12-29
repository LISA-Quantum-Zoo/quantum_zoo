"""Version 0.1 of the Quantum Zoo message contract (QZ-13)."""

import json
from collections.abc import Iterable
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

ID = Annotated[str, Field(pattern=r"^[A-Za-z0-9_.:-]{1,96}$")]
Step = Annotated[int, Field(ge=0)]


class _Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class Body(_Record):
    """Public content supplied by an agent or an external source."""

    text: Annotated[str, Field(min_length=1, pattern=r"\S")]
    emotion: Literal["negative", "neutral", "positive"]


class Message(_Record):
    """One publication shared by all its recipients."""

    news_id: ID
    message_id: ID
    parent_message_id: ID | None
    sender: ID
    sent_step: Step
    body: Body

    @model_validator(mode="after")
    def distinct_parent(self) -> Self:
        if self.parent_message_id == self.message_id:
            raise ValueError("self_parent")
        return self


class Delivery(_Record):
    """A publication addressed to one node, visible at the next step."""

    delivery_id: ID
    recipient: ID
    available_step: Step
    message: Message

    @model_validator(mode="after")
    def check_time(self) -> Self:
        if self.available_step != self.message.sent_step + 1:
            raise ValueError("delivery_time")
        return self


class DeliveryRecord(_Record):
    """Standalone envelope. In an agent request only Delivery goes in the inbox."""

    version: Literal["0.1"]
    run_id: ID
    delivery: Delivery


def check_forward(message: Message, inbox: Iterable[Delivery]) -> None:
    """Check a forward against the exact inputs offered in this activation."""
    if message.parent_message_id is None:
        raise ValueError("missing_parent")
    for item in inbox:
        if (
            item.message.message_id == message.parent_message_id
            and item.recipient == message.sender
            and item.available_step <= message.sent_step
        ):
            if item.message.news_id != message.news_id:
                raise ValueError("foreign_news")
            return
    raise ValueError("parent_not_available")


def unique_deliveries(records: Iterable[DeliveryRecord]) -> list[Delivery]:
    """Validate identities within one run, retaining first occurrences in input order."""
    run_id = None
    deliveries: dict[str, Delivery] = {}
    publications: dict[str, Message] = {}
    roots: dict[str, str] = {}
    targets: set[tuple[str, str]] = set()
    for record in records:
        if run_id is None:
            run_id = record.run_id
        elif record.run_id != run_id:
            raise ValueError("mixed_runs")
        item = record.delivery
        msg = item.message
        previous = deliveries.get(item.delivery_id)
        if previous is not None:
            if previous != item:
                raise ValueError("delivery_id_conflict")
            continue
        if publications.setdefault(msg.message_id, msg) != msg:
            raise ValueError("message_id_conflict")
        if (
            msg.parent_message_id is None
            and roots.setdefault(msg.news_id, msg.message_id) != msg.message_id
        ):
            raise ValueError("news_id_conflict")
        target = (msg.message_id, item.recipient)
        if target in targets:
            raise ValueError("duplicate_target")
        targets.add(target)
        deliveries[item.delivery_id] = item
    return list(deliveries.values())


if __name__ == "__main__":
    print(json.dumps(DeliveryRecord.model_json_schema(), indent=2))
