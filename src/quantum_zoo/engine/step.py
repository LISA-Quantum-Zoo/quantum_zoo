"""QZ-28. Single-writer simulation on one event loop, with a barrier per tick.

Pass validated QZ-13 delivery dictionaries (including future external inputs),
ordered adjacency lists and a plan indexed by absolute step starting at zero.
Each Slot selects one news item and carries its preassigned seed. Adapters
return normalized proposals, with expected client failures mapped to error.
One attempt per dispatched slot per advance. Use parallel=False for a shared external client.
Attempts survive rollback within this Simulation. Never reuse run_id after
losing these counters. A QZ-17 planner must omit slots for (agent, news)
already published, using committed publications including zero fan-out.
The internal request is not the wire API. Adapters own profile and budget data.
"""

import asyncio
from copy import deepcopy
from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class Slot:
    agent: str
    news: str
    seed: int
    skip: bool = False


@dataclass
class Snapshot:
    states: dict
    revisions: dict
    step: int = 0
    pending: list = field(default_factory=list)
    log: list = field(default_factory=list)


def _order(item):
    return item["available_step"], item["message"]["sender"], item["delivery_id"]


def _prepare(view, slots, run_id):
    agents = [s.agent for s in slots]
    if len(set(agents)) != len(agents) or not set(agents) <= view.states.keys():
        raise ValueError("duplicate or unknown agent")
    packets = {}
    for item in view.pending:
        key = (item["recipient"], item["message"]["news_id"])
        packets.setdefault(key, []).append(item)
    requests = []
    for i, slot in enumerate(slots):
        packet = packets.get((slot.agent, slot.news), ())
        request = dict(
            version="0.1",
            run_id=run_id,
            activation_id=f"s{view.step}.{i}",
            agent_id=slot.agent,
            state_rev=view.revisions[slot.agent],
            seed=slot.seed,
            step=view.step,
            state=view.states[slot.agent],
            inbox=sorted(packet, key=_order),
        )
        requests.append(request)
    return requests


async def _execute(requests, slots, react, parallel, attempts):
    coordinator = asyncio.current_task()

    async def invoke(request):
        if coordinator.cancelling() or asyncio.current_task().cancelling():
            raise asyncio.CancelledError
        # Reserve only when dispatch starts, before yielding to the adapter.
        key = request["activation_id"]
        attempts[key] = attempts.get(key, 0) + 1
        request["attempt"] = attempts[key]
        return deepcopy(await react(deepcopy(request)))

    work = {
        i: req for i, req in enumerate(requests) if req["inbox"] and not slots[i].skip
    }
    if not parallel:
        return {i: await invoke(req) for i, req in work.items()}
    async with asyncio.TaskGroup() as group:
        tasks = {i: group.create_task(invoke(req)) for i, req in work.items()}
    return {i: task.result() for i, task in tasks.items()}


def _validate(req, reply):
    keys = ("version", "run_id", "activation_id", "agent_id", "attempt", "state_rev")
    for key in keys:
        value = reply.get(key)
        if type(value) is not type(req[key]) or value != req[key]:
            raise ValueError(f"stale or foreign {key}")
    outcome = reply.get("outcome")
    if outcome not in ("silent", "forward", "error"):
        raise ValueError("unknown outcome")
    if outcome == "error":
        if "next_state" in reply:
            raise ValueError("state on error")
    elif not isinstance(reply.get("next_state"), dict):
        raise ValueError("missing next_state")
    if outcome != "forward":
        if "body" in reply or "parent_message_id" in reply:
            raise ValueError("unexpected publication")
        return
    parents = {d["message"]["message_id"] for d in req["inbox"]}
    if reply.get("parent_message_id") not in parents:
        raise ValueError("unavailable parent")
    body = reply.get("body")
    if not isinstance(body, dict) or set(body) != {"text", "emotion"}:
        raise ValueError("invalid body")
    if not isinstance(body["text"], str) or not body["text"].strip():
        raise ValueError("invalid text")
    if body["emotion"] not in ("negative", "neutral", "positive"):
        raise ValueError("invalid emotion")


class Simulation:
    def __init__(self, run_id, states, neighbors, deliveries, plan, *, selector=None):
        self._run = run_id
        self._plan = deepcopy(plan)
        self._neighbors = {a: tuple(neighbors.get(a, ())) for a in states}
        for targets in self._neighbors.values():
            if len(set(targets)) != len(targets) or not set(targets) <= states.keys():
                raise ValueError("duplicate or unknown recipient")
        self._future = {}
        unique = {}
        targets = set()
        for item in deepcopy(deliveries):
            message = item["message"]
            step = item["available_step"]
            key = item["delivery_id"]
            if key.startswith("loop.") or message["message_id"].startswith("loop."):
                raise ValueError("reserved loop namespace")
            if item["recipient"] not in states or step != message["sent_step"] + 1:
                raise ValueError("invalid external delivery")
            if key in unique:
                if unique[key] != item:
                    raise ValueError("delivery_id conflict")
                continue
            # A retry reuses its delivery ID. A new ID cannot repeat a route
            # for the same publication, even across separate input batches.
            target = (message["message_id"], item["recipient"])
            if target in targets:
                raise ValueError("duplicate_target")
            targets.add(target)
            unique[key] = item
            self._future.setdefault(step, []).append(item)
        if selector is not None:
            selector.validate(tuple(states), deepcopy(self._plan))
        self._selector = selector
        self._arrivals_by_key = {}
        self._decisions = {}
        self.timings = []  # Physical costs never enter the logical trace.
        self._attempts = {}
        self._view = Snapshot(deepcopy(states), dict.fromkeys(states, 0))
        self._busy = False

    def snapshot(self):
        return deepcopy(self._view)

    def _publish(self, req, reply):
        mid = "loop." + req["activation_id"]
        message = dict(
            message_id=mid,
            news_id=req["inbox"][0]["message"]["news_id"],
            parent_message_id=reply["parent_message_id"],
            sender=req["agent_id"],
            sent_step=req["step"],
            body=reply["body"],
        )
        return message, [
            dict(
                delivery_id=f"{mid}.{i}",
                recipient=target,
                available_step=req["step"] + 1,
                message=message,
            )
            for i, target in enumerate(self._neighbors[req["agent_id"]])
        ]

    async def advance(self, count, react, *, parallel=False):
        """Commit count steps. Cancellation preserves the last complete boundary."""
        if type(count) is not int or count < 0:
            raise ValueError("invalid step count")
        if self._busy:
            raise RuntimeError("already advancing")
        self._busy = True
        try:
            for _ in range(count):
                await asyncio.sleep(0)  # Cancellation point even on idle steps.
                await self._tick(react, parallel)
            return self.snapshot()
        finally:
            self._busy = False

    def _select(self, slots, requests):
        # The same logical slot can be dispatched again after a rollback.
        selected = list(slots)
        for i, req in enumerate(requests):
            if not req["inbox"]:
                continue
            if i not in self._decisions:
                slot = slots[i]

                prior = self._arrivals_by_key.get((slot.agent, slot.news), ())

                def history(items=prior, end=len(prior)):
                    for index in range(end):
                        yield deepcopy(items[index])

                result = self._selector.decide(
                    agent=slot.agent,
                    step=req["step"],
                    inbox=deepcopy(req["inbox"]),
                    history=history,
                )
                if result is None:
                    continue
                decision = dict(result)
                if decision["action"] not in ("call", "skip"):
                    raise ValueError("invalid selection")
                decision.update(
                    run_id=self._run,
                    step=req["step"],
                    activation_id=req["activation_id"],
                    agent_id=slot.agent,
                    delivery_ids=[d["delivery_id"] for d in req["inbox"]],
                )
                self.timings.append(
                    dict(
                        activation_id=req["activation_id"],
                        feature_ns=decision.pop("feature_ns", None),
                        selection_ns=decision.pop("selection_ns", None),
                    )
                )
                self._decisions[i] = decision
            if self._decisions[i]["action"] == "skip":
                selected[i] = replace(slots[i], skip=True)
        return selected

    async def _tick(self, react, parallel):
        current = self._view
        step = current.step
        slots = self._plan.get(step, ())
        view = Snapshot(current.states.copy(), current.revisions.copy(), step)
        arrivals = self._future.get(step, [])
        view.pending = current.pending + arrivals
        requests = _prepare(view, slots, self._run)
        if self._selector is not None:
            slots = self._select(slots, requests)
        replies = await _execute(requests, slots, react, parallel, self._attempts)
        if asyncio.current_task().cancelling():
            raise asyncio.CancelledError
        for i, reply in replies.items():
            _validate(requests[i], reply)

        publications = []
        outgoing, events, consumed = [], [], set()
        for i, req in enumerate(requests):
            agent = req["agent_id"]
            ids = [d["delivery_id"] for d in req["inbox"]]
            consumed.update(ids)
            outcome = "skipped" if ids else "empty"
            if i in replies:
                reply = replies[i]
                outcome = reply["outcome"]
                if outcome == "error":
                    outcome = "failed"
                else:
                    view.states[agent] = reply["next_state"]
                    view.revisions[agent] += 1
                    if outcome == "forward":
                        message, deliveries = self._publish(req, reply)
                        publications.append(message)
                        outgoing.extend(deliveries)
            events.append((agent, ids, outcome, view.revisions[agent]))
        view.pending = [d for d in view.pending if d["delivery_id"] not in consumed]
        record = dict(step=step, arrivals=arrivals, slots=events, sent=outgoing)
        record["publications"] = publications
        if self._decisions:
            record["decisions"] = list(self._decisions.values())
        view.log = current.log
        view.step += 1
        # One synchronous commit. No worker ever receives a reference to the view.
        self._future.pop(step, None)
        self._future.setdefault(step + 1, []).extend(outgoing)
        view.log.append(record)
        # Index committed arrivals only. A rejected step must not leak into a retry.
        if self._selector is not None:
            for item in arrivals:
                key = (item["recipient"], item["message"]["news_id"])
                self._arrivals_by_key.setdefault(key, []).append(item)
        self._decisions.clear()
        self._attempts.clear()
        self._view = view
