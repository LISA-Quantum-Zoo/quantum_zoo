"""QZ-57. Pre-call features and offline comparison on full-activation pilot data."""

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from math import exp, isfinite
from statistics import median
from time import perf_counter_ns
from typing import NamedTuple, Self

import numpy as np

BRIER_ATOL = 1e-12
REGRESSION_ORDER = ("prior_deliveries", "batch_size")


class Features(NamedTuple):
    prior_deliveries: int
    batch_size: int
    distinct_senders: int


def before_call(
    deliveries: Iterable,
    *,
    recipient: str,
    news_id: str,
    step: int,
    closed_through: int = -1,
) -> Features:
    """Scan one run of validated deliveries. The previous slot closed all inputs
    for this recipient and news through closed_through, even on a skip.
    """
    if not -1 <= closed_through < step:
        raise ValueError("invalid decision window")
    seen = {}
    senders = set()
    prior = 0
    for d in deliveries:
        if (
            d.available_step > step
            or d.recipient != recipient
            or d.message.news_id != news_id
        ):
            continue
        if d.delivery_id in seen:
            if seen[d.delivery_id] != d:
                raise ValueError("conflicting delivery_id")
            continue
        seen[d.delivery_id] = d
        if d.available_step <= closed_through:
            prior += 1
        else:
            senders.add(d.message.sender)
    if not senders:
        raise ValueError("empty batch")
    return Features(prior, len(seen) - prior, len(senders))


@dataclass(frozen=True)
class Decision:
    """One resolved opportunity, never a technical attempt."""

    base_graph_id: str
    features: Features
    outcome: str
    mode: str = "full"


@dataclass(frozen=True)
class Predictor:
    method: str
    rate: float
    groups: dict[str, float] | None = None
    min_group: int | None = None
    center: tuple[float, ...] = ()
    scale: tuple[float, ...] = ()
    weights: tuple[float, ...] = ()

    def predict(self, x: Features) -> float:
        if self.method == "constant":
            p = self.rate
        elif self.method == "frequency":
            p = self.groups.get(str(x.prior_deliveries), self.rate)
        elif self.method == "logistic":
            bias, *coef = self.weights
            z = bias + sum(
                w * (v - m) / s
                for w, v, m, s in zip(coef, x[:2], self.center, self.scale, strict=True)
            )
            p = 1 / (1 + exp(-z)) if z >= 0 else exp(z) / (1 + exp(z))
        else:
            raise ValueError("unknown method")
        if not 0 <= p <= 1:
            raise ValueError("invalid probability")
        return p

    def dumps(self) -> str:
        params = dict(order=Features._fields, **asdict(self))
        if self.method == "logistic":
            params["regression_order"] = REGRESSION_ORDER
        return json.dumps(params, allow_nan=False)

    @classmethod
    def loads(cls, data: str) -> Self:
        params = json.loads(data)
        if params.pop("order") != list(Features._fields):
            raise ValueError("feature order mismatch")
        if params["method"] == "logistic":
            if params.pop("regression_order", None) != list(REGRESSION_ORDER):
                raise ValueError("regression feature order mismatch")
        for key in ("center", "scale", "weights"):
            params[key] = tuple(params[key])
        return cls(**params)


def _fit(rows, min_group):
    x = np.array([r.features[:2] for r in rows], dtype=float)
    y = np.array([r.outcome == "forward" for r in rows], dtype=float)
    rate = float(y.mean())
    buckets = defaultdict(list)
    for row, label in zip(rows, y, strict=True):
        buckets[str(row.features.prior_deliveries)].append(label)
    groups = {k: float(np.mean(v)) for k, v in buckets.items() if len(v) >= min_group}

    # Standardize on training graphs only. Unit L2 penalty excludes the intercept.
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    design = np.column_stack((np.ones(len(x)), (x - center) / scale))
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0
    weights = np.zeros(design.shape[1])
    for _ in range(100):
        p = np.exp(-np.logaddexp(0, -(design @ weights)))
        gradient = design.T @ (p - y) + penalty @ weights
        hessian = design.T @ ((p * (1 - p))[:, None] * design) + penalty
        delta = np.linalg.solve(hessian, gradient)
        weights -= delta
        if np.max(np.abs(delta)) < 1e-9:
            break
    else:
        raise ArithmeticError("logistic fit did not converge")

    return (
        Predictor("constant", rate),
        Predictor("frequency", rate, groups, min_group),
        Predictor(
            "logistic",
            rate,
            center=tuple(map(float, center)),
            scale=tuple(map(float, scale)),
            weights=tuple(map(float, weights)),
        ),
    )


def compare(
    rows: Iterable[Decision],
    *,
    train: set[str],
    validation: set[str],
    held_out: set[str],
    min_group: int,
    max_ns: float,
):
    """Return candidates and diagnostics. Never fit or rank on final graphs."""
    if (
        not train
        or not validation
        or train & validation
        or (train | validation) & held_out
    ):
        raise ValueError("need independent graph splits")
    if min_group < 1 or not isfinite(max_ns) or max_ns <= 0:
        raise ValueError("invalid group size or time budget")
    development = train | validation
    fit, check = [], []
    counts = {"train": Counter(), "validation": Counter()}
    observed = set()
    skipped = set()
    for row in rows:
        if row.base_graph_id in held_out:
            continue
        if row.base_graph_id not in development:
            raise ValueError("unassigned base_graph_id")
        if row.mode != "full":
            raise ValueError("expected a full-activation pilot")
        part = "train" if row.base_graph_id in train else "validation"
        if row.outcome not in ("forward", "silent", "failed", "skipped"):
            raise ValueError("unknown outcome")
        observed.add(row.base_graph_id)
        if row.outcome == "skipped":
            skipped.add(row.base_graph_id)
        counts[part][row.outcome] += 1
        if row.outcome in ("forward", "silent"):
            (fit if part == "train" else check).append(row)

    labeled = {r.base_graph_id for part in (fit, check) for r in part}
    report = dict(
        observed=sorted(observed),
        labeled=sorted(labeled),
        warnings={
            "missing_graphs": sorted(development - observed),
            "no_valid_labels": sorted(observed - labeled),
            "check_full_skips": sorted(skipped),
        },
        regression_order=REGRESSION_ORDER,
        brier_atol=BRIER_ATOL,
        train=sorted(train),
        validation=sorted(validation),
        held_out=sorted(held_out),
        counts=counts,
        max_ns=max_ns,
        min_group=min_group,
        scores={},
        selected=None,
    )
    for part in counts.values():
        if not part["forward"] or not part["silent"]:
            report["reason"] = "insufficient labels"
            return {}, report

    models = {}
    for model in _fit(fit, min_group):
        models[model.method] = model
        predictions = [model.predict(r.features) for r in check]
        timings = []
        for _ in range(5):
            start = perf_counter_ns()
            for row in check:
                model.predict(row.features)
            timings.append((perf_counter_ns() - start) / len(check))
        ns = median(timings)
        bs = sum(
            (p - (r.outcome == "forward")) ** 2
            for p, r in zip(predictions, check, strict=True)
        ) / len(check)
        baseline = report["scores"].get("constant", {}).get("brier", bs)
        report["scores"][model.method] = dict(
            brier=bs, skill=1 - bs / baseline if baseline else None, ns_per_row=ns
        )
    eligible = [k for k, v in report["scores"].items() if v["ns_per_row"] <= max_ns]
    if eligible:
        best = min(report["scores"][k]["brier"] for k in eligible)
        winner = next(
            k
            for k in ("constant", "frequency", "logistic")
            if k in eligible and report["scores"][k]["brier"] - best <= BRIER_ATOL
        )
        report["selected"] = winner
        report["reason"] = (
            "no eligible improvement over constant"
            if winner == "constant"
            else "simplest within Brier tolerance and budget"
        )
    else:
        report["reason"] = "time budget exceeded"
    return models, report
