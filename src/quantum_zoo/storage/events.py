"""QZ-20: one local JSONL stream per run, written by a single coordinator."""

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _id(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,96}", value)


def _nat(value):
    return type(value) is int and value >= 0


def _prob(value):
    return type(value) in (float, int) and 0 <= value <= 1


def _fields(data, names):
    _check(
        isinstance(data, dict) and data.keys() == set(names.split()), "invalid fields"
    )


def _settings(data):
    _fields(
        data,
        "code_version model_version graph_id scenario repeat policy horizon seeds nodes groups settings_id",
    )
    for key in ("code_version", "model_version", "graph_id", "scenario", "settings_id"):
        _check(_id(data[key]), key)
    _check(_nat(data["repeat"]) and _nat(data["horizon"]), "repeat or horizon")
    _check(data["policy"] in ("threshold", "random", "full"), "policy")
    nodes = data["nodes"]
    _check(
        isinstance(nodes, list)
        and nodes
        and all(map(_id, nodes))
        and len(set(nodes)) == len(nodes),
        "nodes",
    )
    groups = data["groups"]
    if groups is not None:
        _check(
            isinstance(groups, dict)
            and groups.keys() == set(nodes)
            and all(map(_id, groups.values())),
            "groups",
        )
    seeds = data["seeds"]
    _check(
        isinstance(seeds, dict)
        and seeds
        and all(_id(k) and _nat(v) for k, v in seeds.items()),
        "seeds",
    )


ERRORS = ("timeout", "budget", "transport", "invalid_output", "cancelled", "other")

_UNUSED = {
    "full": (
        "features",
        "score",
        "threshold",
        "q",
        "draw",
        "feature_ns",
        "selection_ns",
    ),
    "threshold": ("q", "draw"),
    "random": ("features", "score", "threshold", "feature_ns"),
}


def _decision(d, policy):
    _fields(
        d,
        "activation_id agent_id news_id delivery_ids features score policy threshold q draw action reason feature_ns selection_ns",
    )
    _check(d["policy"] == policy and d["action"] in ("call", "skip"), "policy/action")
    # A preset skip bypasses selection regardless of the run's policy.
    forced = d["reason"] == "forced_skip"
    for name in _UNUSED["full" if forced else policy]:
        _check(d[name] is None, f"unused decision field: {name}")
    for name in ("score", "threshold", "q", "draw"):
        _check(d[name] is None or _prob(d[name]), name)
    features = d["features"]
    if features is not None:
        _fields(features, "prior_deliveries batch_size distinct_senders")
        _check(all(map(_nat, features.values())), "features")
    for name in ("feature_ns", "selection_ns"):
        _check(d[name] is None or _nat(d[name]), name)
    if d["feature_ns"] is not None and d["selection_ns"] is not None:
        _check(d["feature_ns"] <= d["selection_ns"], "feature_ns")
    if forced:
        expected = ("skip", "forced_skip")
    elif policy == "full":
        expected = ("call", "full")
    elif policy == "threshold":
        score, threshold = d["score"], d["threshold"]
        _check(
            features is not None and _prob(score) and _prob(threshold),
            "missing prediction",
        )
        if score == threshold:
            expected = ("call", "equal_threshold")
        elif score > threshold:
            expected = ("call", "above_threshold")
        else:
            expected = ("skip", "below_threshold")
    else:
        _check(
            _prob(d["q"]) and _prob(d["draw"]) and d["draw"] < 1,
            "random",
        )
        expected = (
            ("call", "random_call") if d["draw"] >= d["q"] else ("skip", "random_skip")
        )
    _check((d["action"], d["reason"]) == expected, "inconsistent decision")


def _attempt(d):
    _fields(d, "activation_id attempt called usage elapsed_ms outcome error")
    _check(d["called"] is None or type(d["called"]) is bool, "called")
    _fields(d["usage"], "input_tokens output_tokens")
    _check(all(v is None or _nat(v) for v in d["usage"].values()), "tokens")
    ms = d["elapsed_ms"]
    _check(
        ms is None or (type(ms) in (int, float) and ms >= 0 and math.isfinite(ms)),
        "elapsed_ms",
    )
    if d["outcome"] == "error":
        _check(d["error"] in ERRORS, "error code")
    else:
        _check(
            d["outcome"] in ("silent", "forward")
            and d["called"] is True
            and d["error"] is None,
            "attempt outcome",
        )
    if d["error"] == "budget":
        _check(d["called"] is False, "budget before dispatch")
    if d["called"] is False:
        _check(not any(d["usage"].values()), "usage without call")


class _Index:
    """Shared writer/reader checks. No global identifiers across runs."""

    def __init__(self, config):
        _settings(config)
        self.config = config
        self.nodes = set(config["nodes"])
        self.step = 0
        self.finished = False
        self.messages = {}
        self.roots = set()
        self.routes = set()
        self.due = defaultdict(set)
        self.planned = {}
        self.pending = defaultdict(set)
        self.prior = defaultdict(int)
        self.revisions = defaultdict(int)
        self.slots = {}
        self.decisions = {}
        self.attempts = {}
        self.replies = {}
        self.open_slots = set()
        self.forwards = set()
        self.scheduled = set()

    def accept(self, kind, d):
        _check(
            not self.finished and self.step <= self.config["horizon"], "after horizon"
        )
        handlers = {
            "published": self.publish,
            "planned": self.plan,
            "delivered": self.deliver,
            "slot": self.slot,
            "decision": self.decide,
            "attempt_started": self.start,
            "attempt_finished": self.finish,
            "committed": self.commit,
            "step_closed": self.close,
        }
        _check(isinstance(kind, str) and kind in handlers, "unknown kind")
        for key in (
            "news_id",
            "message_id",
            "delivery_id",
            "activation_id",
            "sender",
            "recipient",
            "agent_id",
        ):
            if key in d and not (
                key == "activation_id" and kind == "published" and d[key] is None
            ):
                _check(_id(d[key]), key)
        if kind in ("slot", "decision"):
            _check(not self.due.get(self.step), "deliver arrivals first")
        handlers[kind](d)

    def publish(self, d):
        _fields(d, "news_id message_id sender parent_message_id activation_id")
        m, n, a, parent = (
            d["message_id"],
            d["news_id"],
            d["activation_id"],
            d["parent_message_id"],
        )
        _check(m not in self.messages and d["sender"] in self.nodes, "publication")
        if a is None:
            _check(parent is None and n not in self.roots, "duplicate root")
            self.roots.add(n)
        else:
            _check(
                a in self.forwards and self.slots[a] == (d["sender"], n),
                "uncommitted forward",
            )
            _check(
                _id(parent)
                and any(
                    self.planned[i]["message_id"] == parent
                    for i in self.decisions[a]["delivery_ids"]
                ),
                "parent outside inbox",
            )
            self.forwards.remove(a)
        self.messages[m] = (n, self.step, d["sender"])

    def plan(self, d):
        _fields(d, "delivery_id message_id recipient available_step")
        i, m, v = d["delivery_id"], d["message_id"], d["recipient"]
        _check(
            m in self.messages and self.messages[m][1] == self.step and v in self.nodes,
            "route",
        )
        _check(
            i not in self.planned and (m, v) not in self.routes, "duplicate delivery"
        )
        _check(
            _nat(d["available_step"]) and d["available_step"] == self.step + 1,
            "available_step",
        )
        self.routes.add((m, v))
        self.planned[i] = d
        self.due[self.step + 1].add(i)

    def deliver(self, d):
        _fields(d, "delivery_id message_id recipient")
        i = d["delivery_id"]
        _check(
            i in self.due[self.step]
            and self.planned[i] == dict(d, available_step=self.step),
            "unexpected delivery",
        )
        self.due[self.step].remove(i)
        self.pending[d["recipient"], self.messages[d["message_id"]][0]].add(i)

    def slot(self, d):
        _fields(d, "activation_id agent_id news_id role")
        a, v, n = d["activation_id"], d["agent_id"], d["news_id"]
        _check(
            v in self.nodes and v not in self.scheduled and a not in self.slots,
            "duplicate or unknown slot",
        )
        _check(d["role"] in ("llm", "read_only"), "role")
        self.slots[a] = (v, n)
        self.scheduled.add(v)
        if d["role"] == "llm" and self.pending[v, n]:
            self.open_slots.add(a)

    def decide(self, d):
        _decision(d, self.config["policy"])
        a = d["activation_id"]
        key = d["agent_id"], d["news_id"]
        _check(
            a in self.open_slots and a not in self.decisions and self.slots[a] == key,
            "unexpected decision",
        )
        ids = d["delivery_ids"]
        _check(
            isinstance(ids, list)
            and all(map(_id, ids))
            and len(ids) == len(set(ids))
            and set(ids) == self.pending[key],
            "wrong inbox",
        )

        def order(i):
            route = self.planned[i]
            return route["available_step"], self.messages[route["message_id"]][2], i

        _check(ids == sorted(ids, key=order), "inbox order")
        if d["features"] is not None:
            senders = {order(i)[1] for i in ids}
            _check(
                d["features"]["prior_deliveries"] == self.prior[key]
                and d["features"]["batch_size"] == len(ids)
                and d["features"]["distinct_senders"] == len(senders),
                "packet features",
            )
        self.decisions[a] = d

    def start(self, d):
        _fields(d, "activation_id attempt")
        a = d["activation_id"]
        _check(
            a in self.open_slots and self.decisions.get(a, {}).get("action") == "call",
            "unexpected attempt",
        )
        _check(
            _nat(d["attempt"]) and d["attempt"] == self.attempts.get(a, 0) + 1,
            "attempt number",
        )
        _check(a not in self.attempts or a in self.replies, "attempt still running")
        self.attempts[a] = d["attempt"]
        self.replies.pop(a, None)

    def finish(self, d):
        _attempt(d)
        a = d["activation_id"]
        _check(
            _nat(d["attempt"])
            and self.attempts.get(a) == d["attempt"]
            and a not in self.replies,
            "stale attempt",
        )
        self.replies[a] = d["outcome"]

    def commit(self, d):
        _fields(d, "activation_id outcome state_rev")
        a = d["activation_id"]
        _check(
            a in self.open_slots and a in self.decisions and _nat(d["state_rev"]),
            "unexpected commit",
        )
        expected = (
            "skipped" if self.decisions[a]["action"] == "skip" else self.replies.get(a)
        )
        _check(
            expected is not None
            and d["outcome"] == ("failed" if expected == "error" else expected),
            "wrong outcome",
        )
        key = self.slots[a]
        agent = key[0]
        revision = self.revisions[agent] + int(expected in ("forward", "silent"))
        _check(d["state_rev"] == revision, "state revision")
        self.revisions[agent] = revision
        self.prior[key] += len(self.pending[key])
        if expected == "forward":
            self.forwards.add(a)
        self.open_slots.remove(a)
        self.pending[self.slots[a]].clear()

    def close(self, d):
        _fields(d, "snapshot_id")
        _check(d["snapshot_id"] is None or _id(d["snapshot_id"]), "snapshot")
        _check(
            not (self.due.get(self.step) or self.open_slots or self.forwards),
            "incomplete step",
        )
        self.step += 1
        self.scheduled.clear()


def _path(root, run_id):
    _check(
        _id(run_id) and re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", run_id), "run_id"
    )
    return Path(root) / run_id / "events.jsonl"


def _encode(data):
    return (
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    ).encode()


class Journal:
    """Exclusive writer. Leaving the context never invents a completion marker."""

    def __init__(self, root, run_id, **config):
        self.run_id = run_id
        self.seq = 0
        config = json.loads(_encode(config))
        self.index = _Index(config)
        path = _path(root, run_id)
        path.parent.mkdir(parents=True, exist_ok=False)
        self.stream = path.open("xb")
        self._write("run_started", 0, dict(version=1, **config))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stream.close()

    def _write(self, kind, step, data):
        row = dict(run_id=self.run_id, seq=self.seq, kind=kind, step=step, data=data)
        try:
            self.stream.write(_encode(row))
            self.stream.flush()
        except BaseException:
            self.stream.close()
            raise
        self.seq += 1

    def emit(self, kind, **data):
        _check(not self.stream.closed, "closed journal")
        if (
            kind == "attempt_finished"
            and data.get("error") is not None
            and data["error"] not in ERRORS
        ):
            data["error"] = "other"
        # Detach caller-owned lists/dicts before validation and indexing.
        data = json.loads(_encode(data))
        step = self.index.step
        self.index.accept(kind, data)
        self._write(kind, step, data)

    def complete(self, elapsed_ms):
        _check(not self.stream.closed and not self.index.finished, "closed journal")
        _check(
            self.index.step == self.index.config["horizon"] + 1, "unfinished horizon"
        )
        _check(_nat(elapsed_ms), "elapsed_ms")
        self._write("run_completed", self.index.step - 1, dict(elapsed_ms=elapsed_ms))
        self.index.finished = True


@dataclass
class Run:
    """Verified log snapshot. Treat rows and their nested data as read-only."""

    rows: list
    status: str
    last_closed_step: int | None
    open_activations: list

    def validate_pilot(self, *, last_step):
        """Check completeness, the CLI boundary and QZ-17 publication eligibility."""
        _check(self.status == "complete", "incomplete pilot")
        _check(_nat(last_step) and self.last_closed_step == last_step, "pilot horizon")
        published = set()
        for row in self.rows:
            data = row["data"]
            if row["kind"] == "published":
                key = data["sender"], data["news_id"]
                _check(key not in published, "repeated pilot publication")
                published.add(key)
            elif row["kind"] == "decision":
                key = data["agent_id"], data["news_id"]
                _check(
                    key not in published,
                    f"decision after publication at seq {row['seq']}",
                )

    @cached_property
    def _activations(self):
        index = defaultdict(list)
        for row in self.rows:
            key = row["data"].get("activation_id")
            if key is not None:
                index[key].append(row)
        return dict(index)

    def select(self, *, news_id=None, activation_id=None):
        """Keep causal links even if publication and scheduling are separate rows."""
        _check((news_id is None) != (activation_id is None), "choose one query")
        if activation_id is not None:
            return list(self._activations.get(activation_id, ()))
        messages = {}
        slots = {}
        result = []
        for row in self.rows:
            d = row["data"]
            a = d.get("activation_id")
            m = d.get("message_id")
            if row["kind"] == "published":
                messages[m] = d["news_id"]
            if row["kind"] == "slot":
                slots[a] = d["news_id"]
            n = d.get("news_id", messages.get(m, slots.get(a)))
            if n == news_id:
                result.append(row)
        return result

    def costs(self, activation_id=None):
        rows = (
            self.rows
            if activation_id is None
            else self.select(activation_id=activation_id)
        )
        if activation_id is not None and not rows:
            raise KeyError(activation_id)
        count = sum(r["kind"] == "attempt_started" for r in rows)
        ends = [r["data"] for r in rows if r["kind"] == "attempt_finished"]
        confirmed = sum(d["called"] is True for d in ends)
        unknown = count - len(ends) + sum(d["called"] is None for d in ends)
        result = dict(
            attempts=count,
            confirmed_calls=confirmed,
            unknown_calls=unknown,
            calls=None if unknown else confirmed,
        )
        for key in ("input_tokens", "output_tokens"):
            values = [d["usage"][key] for d in ends if d["called"]]
            result[key] = None if unknown or None in values else sum(values)
        return result


def _unique(pairs):
    obj = dict(pairs)
    _check(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def read_run(root, run_id):
    """Return a verified prefix. Only an unterminated final line is recoverable."""
    rows = []
    index = None
    status = "incomplete"
    last = None
    with _path(root, run_id).open("rb") as stream:
        for i, line in enumerate(stream):
            if not line.endswith(b"\n"):
                status = "truncated_tail"
                break
            try:
                row = json.loads(line.decode("utf-8"), object_pairs_hook=_unique)
                _fields(row, "seq step kind run_id data")
                _check(
                    row["run_id"] == run_id and _nat(row["seq"]) and row["seq"] == i,
                    "run or sequence",
                )
                step, kind, d = row["step"], row["kind"], row["data"]
                _check(_nat(step) and isinstance(d, dict), "step or payload")
                if i == 0:
                    _check(
                        kind == "run_started"
                        and step == 0
                        and type(d.get("version")) is int
                        and d["version"] == 1,
                        "header",
                    )
                    index = _Index({k: v for k, v in d.items() if k != "version"})
                elif kind == "run_completed":
                    _fields(d, "elapsed_ms")
                    _check(
                        not index.finished
                        and step == last == index.config["horizon"]
                        and _nat(d["elapsed_ms"]),
                        "completion",
                    )
                    index.finished = True
                    status = "complete"
                else:
                    _check(step == index.step, "step order")
                    index.accept(kind, d)
                    if kind == "step_closed":
                        last = step
                rows.append(row)
            except (ValueError, TypeError, OverflowError, KeyError):
                raise ValueError(f"invalid journal record at line {i + 1}") from None
    return Run(rows, status, last, sorted(index.open_slots) if index else [])
