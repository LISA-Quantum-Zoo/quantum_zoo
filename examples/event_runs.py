"""Generate two independent synthetic runs without a model or network access."""

import sys

from quantum_zoo.storage.events import Journal

CONFIG = dict(
    code_version="example-v1",
    model_version="scripted-v1",
    settings_id="full-v1",
    graph_id="A-B-D-E",
    scenario="single-news",
    repeat=0,
    policy="full",
    horizon=3,
    seeds={"schedule": 3, "generation": 42},
    nodes=list("ABDE"),
    groups={"A": "left", "B": "left", "D": "left", "E": "right"},
)


def publish(log, sender, recipient, step):
    message = "m" + sender
    log.emit(
        "published",
        news_id="n",
        message_id=message,
        sender=sender,
        parent_message_id={"A": None, "B": "mA", "D": "mB"}[sender],
        activation_id=None if sender == "A" else "slot" + sender,
    )
    log.emit(
        "planned",
        message_id=message,
        delivery_id="d" + recipient,
        recipient=recipient,
        available_step=step + 1,
    )
    log.emit("step_closed", snapshot_id=None)
    log.emit(
        "delivered",
        message_id=message,
        delivery_id="d" + recipient,
        recipient=recipient,
    )


def generate(root, run_id, *, interrupt=False, skip=False):
    config = CONFIG | {"settings_id": "skip-D-v1"} if skip else CONFIG
    with Journal(root, run_id, **config) as log:
        publish(log, "A", "B", 0)
        for node in "BD":
            key = dict(agent_id=node, news_id="n", activation_id="slot" + node)
            log.emit("slot", **key, role="llm")
            forced = skip and node == "D"
            log.emit(
                "decision",
                **key,
                delivery_ids=["d" + node],
                features=None,
                score=None,
                threshold=None,
                q=None,
                draw=None,
                policy="full",
                action="skip" if forced else "call",
                reason="forced_skip" if forced else "full",
                feature_ns=None,
                selection_ns=None,
            )
            if forced:
                log.emit(
                    "committed", activation_id="slotD", outcome="skipped", state_rev=0
                )
                log.emit("step_closed", snapshot_id=None)
                break
            for attempt in range(1, 3 if node == "B" else 2):
                call = dict(activation_id="slot" + node, attempt=attempt)
                log.emit("attempt_started", **call)
                retry = node == "B" and attempt == 1
                log.emit(
                    "attempt_finished",
                    **call,
                    called=True,
                    usage=dict(input_tokens=32, output_tokens=4),
                    elapsed_ms=20,
                    outcome="error" if retry else "forward",
                    error="invalid_output" if retry else None,
                )
            if interrupt:
                return
            log.emit(
                "committed", activation_id="slot" + node, outcome="forward", state_rev=1
            )
            publish(log, node, "D" if node == "B" else "E", 1 if node == "B" else 2)
        log.emit(
            "slot", agent_id="E", activation_id="slotE", news_id="n", role="read_only"
        )
        log.emit("step_closed", snapshot_id="state3")
        log.complete(elapsed_ms=80)


if __name__ == "__main__":
    generate(sys.argv[1], "complete")
    generate(sys.argv[1], "interrupted", interrupt=True)
    generate(sys.argv[1], "skip-D", skip=True)
