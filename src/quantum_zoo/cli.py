"""Offline QZ-36 demo. See docs/cli.md for dependencies and output layout."""

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path
from uuid import uuid4

FIELDS = {
    "scenario_id",
    "agent_mode",
    "allow_remote",
    "horizon",
    "graph",
    "source",
    "text",
    "forced_skip",
}


def identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,96}", value)


def unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate field {key}")
        result[key] = value
    return result


def nodes(values, graph, field):
    if (
        not isinstance(values, list)
        or any(not identifier(v) or v not in graph for v in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError(field)


def load(path, horizon):
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise ValueError("scenario")
    if set(data) != FIELDS:
        raise ValueError(f"missing or unknown fields: {sorted(FIELDS ^ data.keys())}")
    if horizon is not None:
        data["horizon"] = horizon
    if type(data["horizon"]) is not int or data["horizon"] < 1:
        raise ValueError("horizon")
    if data["allow_remote"] is not False:
        raise ValueError("allow_remote must be false")
    if data["agent_mode"] != "scripted":
        raise ValueError("agent_mode must be scripted")
    if not identifier(data["scenario_id"]):
        raise ValueError("scenario_id")
    if not isinstance(data["text"], str) or not data["text"].strip():
        raise ValueError("text")
    graph = data["graph"]
    if not isinstance(graph, dict) or not graph or not all(map(identifier, graph)):
        raise ValueError("graph")
    for agent, targets in graph.items():
        nodes(targets, graph, f"graph.{agent}")
    nodes([data["source"]], graph, "source")
    nodes(data["forced_skip"], graph, "forced_skip")
    return data


def save(folder, name, value):
    file = folder / (name + ".json")
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(file)


async def react(req):
    parent = req["inbox"][0]["message"]
    keys = ("version", "run_id", "activation_id", "agent_id", "attempt", "state_rev")
    reply = {k: req[k] for k in keys}
    reply.update(
        outcome="silent", next_state={"seen": req["state"]["seen"] + len(req["inbox"])}
    )
    if not req["state"]["seen"]:
        reply.update(
            outcome="forward",
            body=parent["body"],
            parent_message_id=parent["message_id"],
        )
    return reply


async def execute(data, run_id, engine, events, states):
    graph, source = data["graph"], data["source"]
    initial = dict(
        message_id="initial",
        news_id="news",
        sender=source,
        sent_step=0,
        parent_message_id=None,
        body=dict(text=data["text"], emotion="neutral"),
    )
    deliveries = [
        dict(delivery_id=f"d{i}", recipient=node, available_step=1, message=initial)
        for i, node in enumerate(graph[source])
    ]
    slots = [
        engine.Slot(node, "news", 0, node in data["forced_skip"]) for node in graph
    ]
    # The scripted source originates the story at t=0 and never republishes it.
    sim = engine.Simulation(
        run_id,
        {n: {"seen": int(n == source)} for n in graph},
        graph,
        deliveries,
        dict.fromkeys(range(data["horizon"]), slots),
    )
    for step in range(data["horizon"]):
        view = await sim.advance(1, react)
        record = view.log[-1]
        if step == 0:
            record.update(publications=[initial], sent=deliveries)
        if any(slot[2] == "failed" for slot in record["slots"]):
            raise RuntimeError("failed activation")
        events.append(record)
        states.append(dict(step=step, states=view.states, revisions=view.revisions))


def run(data, output):
    try:
        import quantum_zoo.engine.step as step
    except ModuleNotFoundError as exc:
        if exc.name not in {"quantum_zoo.engine", "quantum_zoo.engine.step"}:
            raise
        raise ValueError("run requires QZ-28 (#15), see docs/cli.md") from exc

    run_id = uuid4().hex
    folder = (output or Path("runs") / run_id).absolute()
    folder.mkdir(parents=True, exist_ok=False)
    print(folder, flush=True)
    events, states = [], []
    errors = []

    def persist(name, value):
        try:
            save(folder, name, value)
        except (OSError, ValueError, TypeError, KeyboardInterrupt) as exc:
            errors.append((name, exc))

    persist("summary", dict(status="incomplete", reason="interrupted", steps=0))
    if not errors:
        persist(
            "manifest",
            dict(
                run_id=run_id,
                scenario=data,
                version="scripted-v1",
                last_step=data["horizon"] - 1,
            ),
        )
    if not errors:
        try:
            asyncio.run(execute(data, run_id, step, events, states))
            if len(events) != data["horizon"] or len(states) != len(events):
                raise RuntimeError("incomplete history")
        except BaseException as exc:
            errors.append((None, exc))

    # Each artifact is independent. Never replace a failure with a cleanup error.
    persist("events", events)
    persist("states", states)
    if not errors:
        persist("summary", dict(status="complete", steps=len(events)))
    if errors:
        artifact, first = errors[0]
        summary = dict(
            status="incomplete", reason=type(first).__name__, steps=len(events)
        )
        if artifact:
            summary["artifact"] = artifact
        persist("summary", summary)
        for name, error in errors[1:]:
            print(f"Could not save {name}: {error}", file=sys.stderr)
        raise first


def main(argv=None):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("check", "run"):
        sub = commands.add_parser(action)
        sub.add_argument("--scenario", type=Path, required=True)
        sub.add_argument("--horizon", type=int)
        if action == "run":
            sub.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        data = load(args.scenario, args.horizon)
        if args.action == "check":
            print(json.dumps(data, indent=2))
        else:
            run(data, args.output)
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
