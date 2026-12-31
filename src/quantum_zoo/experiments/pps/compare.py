"""QZ-59. Run python src/quantum_zoo/experiments/pps/compare.py < plan.json.

One manifest per topology and target. Include every planned (base, condition,
repeat), even missing triples. Condition identifies news, source, profile and
schedule. Mark incomplete or invalid triples with a reason. Valid triples share
one full reference and contain cumulative reach fractions at steps 0..H, plus
confirmed generator calls (null if unknown). See tests/test_pps_compare.py.

Report both QZ-17 populations. Positive losses mean worse fidelity. Delay is
conditional on both trajectories reaching half the network. Missing costs do
not discard dynamics. Percentile intervals use whole bases and a fixed seed.
Limits, quality gates and family size must be frozen before observing data.
Pass family=1 for a single prespecified interval, or the Bonferroni family
size for simultaneous claims. Unadjusted searches are exploratory only.
"""

import json
import sys
from collections import defaultdict
from fractions import Fraction
from math import ceil, isclose
from statistics import mean

import numpy as np

MODES = ("full", "threshold", "random")


def _half(curve):
    return next((i for i, value in enumerate(curve) if value >= 0.5), None)


def _measure(row, plan):
    curves = [row[m]["reach"] for m in MODES]
    calls = [row[m]["calls"] for m in MODES]
    for curve in curves:
        if len(curve) != plan["horizon"] + 1 or curve != sorted(curve):
            raise ValueError("incomplete or decreasing trajectory")
        if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in curve):
            raise ValueError("invalid reach")
    if any(c is not None and (type(c) is not int or c < 0) for c in calls):
        raise ValueError("invalid cost")
    full = curves[0]
    metrics = {}
    reason = None
    if None in calls:
        reason = "unknown_cost"
    else:
        metrics.update(zip(MODES, calls, strict=True))
        if not calls[0]:
            reason = "zero_reference"
        else:
            a, b = [Fraction(calls[0] - n, calls[0]) for n in calls[1:]]
            metrics.update(threshold_saving=a, random_saving=b)
            target = Fraction(str(plan["target"]))
            distance = max(abs(a - target), abs(b - target))
            if 100 * distance > Fraction(str(plan["band_pp"])):
                reason = "outside_band"
            elif 100 * abs(a - b) > Fraction(str(plan["epsilon_pp"])):
                reason = "cost_gap"
    for mode, curve in zip(MODES[1:], curves[1:], strict=True):
        pairs = zip(full, curve, strict=True)
        metrics[mode + "_D"] = mean(abs(x - y) for x, y in pairs)
        metrics[mode + "_loss_pp"] = 100 * (full[-1] - curve[-1])
        if _half(curve) is not None and _half(full) is not None:
            metrics[mode + "_delay"] = _half(curve) - _half(full)
    metrics["delta"] = metrics["threshold_D"] - metrics["random_D"]
    return metrics, reason


def _blocks(values):
    grouped = defaultdict(lambda: defaultdict(list))
    for (base, condition, _), value in values.items():
        grouped[base][condition].append(value)
    return {b: mean(map(mean, g.values())) for b, g in sorted(grouped.items())}


def _min_draws(plan):
    # Provisional numerical floor: ten expected draws per adjusted tail.
    # This does not guarantee interval coverage. Freeze pilot settings in QZ-62.
    return ceil(20 * plan["family"] / Fraction(str(plan["alpha"])))


def _estimate(values, total, plan, blocked):
    blocks = _blocks(values)
    point = mean(blocks.values()) if blocks else None
    result = dict(n=len(values), bases=blocks, mean=point, interval=None)
    if isinstance(point, Fraction):
        # Preserve the exact sign through every averaging stage.
        result["positive"] = point > 0
        result["mean"] = float(point)
        result["bases"] = {b: float(v) for b, v in blocks.items()}
    if plan["draws"] < _min_draws(plan):
        return result
    if blocked or len(blocks) < plan["min_bases"]:
        return result
    if len(values) / total < plan["min_retained"]:
        return result
    rng = np.random.default_rng(plan["seed"])
    sample = list(result["bases"].values())
    draws = rng.choice(sample, size=(plan["draws"], len(sample))).mean(axis=1)
    tail = plan["alpha"] / (2 * plan["family"])
    result["interval"] = np.quantile(draws, [tail, 1 - tail]).tolist()
    return result


def _decision(interval, limit):
    if interval is None:
        return "insufficient"
    low, high = interval
    # Float subtraction and conversion to percentage points can amplify
    # rounding (100 * (1 - 0.95) > 5). This is not a scientific margin.
    if high <= limit or isclose(high, limit, rel_tol=1e-14, abs_tol=1e-13):
        return "within"
    if low > limit and not isclose(low, limit, rel_tol=1e-14, abs_tol=1e-13):
        return "exceeded"
    return "insufficient"


def _summary(rows, total, plan, blocked):
    names = ["delta", *MODES]
    for mode in MODES[1:]:
        names.extend(mode + "_" + k for k in ("D", "loss_pp", "delay", "saving"))
    stats = {}
    for name in names:
        values = {key: row[name] for key, row in rows.items() if name in row}
        stats[name] = _estimate(values, total, plan, blocked)
    checks = {}
    for mode in MODES[1:]:
        tests = {}
        for metric, limit in plan["limits"].items():
            stat = stats[mode + "_" + metric]
            tests[metric] = _decision(stat["interval"], limit)
            if stat["n"] != len(rows):
                tests[metric] = "insufficient"
        savings = stats[mode + "_saving"]
        passed = all(v == "within" for v in tests.values())
        known = savings["n"] == len(rows) and savings["interval"] is not None
        eligible = passed and known and savings["positive"]
        checks[mode] = dict(tests=tests, eligible=eligible)
    bases = len(stats["delta"]["bases"])
    return dict(
        n=len(rows), bases=bases, retained=len(rows) / total, stats=stats, checks=checks
    )


def compare(plan, rows):
    """Consume one paired manifest. Eligibility is local to the reported subset."""
    if type(plan.get("systematic_failure")) is not bool:
        raise ValueError("systematic_failure must be a boolean")
    if not rows or not plan["topology_id"] or plan["horizon"] < 0:
        raise ValueError("missing series")
    if not 0 < plan["alpha"] < 1 or not 0 <= plan["target"] <= 1:
        raise ValueError("invalid probability")
    if not 0 <= plan["min_retained"] <= 1 or not 0 <= plan["max_failure"] <= 1:
        raise ValueError("invalid quality gate")
    if min(plan["band_pp"], plan["epsilon_pp"]) < 0 or plan["min_bases"] < 2:
        raise ValueError("invalid tolerance or block count")
    if any(type(plan[k]) is not int or plan[k] < 1 for k in ("draws", "family")):
        raise ValueError("invalid bootstrap settings")
    if not {"D"} <= plan["limits"].keys() <= {"D", "delay", "loss_pp"}:
        raise ValueError("invalid limits")
    if type(plan["seed"]) is not int or plan["seed"] < 0:
        raise ValueError("invalid seed")
    if any(not np.isfinite(v) or v < 0 for v in plan["limits"].values()):
        raise ValueError("invalid loss limit")
    valid, matched, seen, audit = {}, {}, set(), []
    complete = set()
    for row in rows:
        if type(row.get("completed")) is not bool:
            raise ValueError("completed must be a boolean")
        key = (row["base"], row["condition"], row["repeat"])
        if key in seen:
            raise ValueError("duplicate planned triple")
        seen.add(key)
        if row["completed"]:
            complete.add(key)
        if not row["completed"] or row.get("failure"):
            audit.append(dict(key=key, failure=row.get("failure") or "incomplete"))
            continue
        metrics, reason = _measure(row, plan)
        valid[key] = metrics
        if reason is None:
            matched[key] = metrics
        times = {m: _half(row[m]["reach"]) for m in MODES}
        recorded = {
            k: float(v) if isinstance(v, Fraction) else v for k, v in metrics.items()
        }
        audit.append(
            dict(
                key=key,
                excluded_from_matched=reason,
                calls={m: row[m]["calls"] for m in MODES},
                metrics=recorded,
                half_step=times,
            )
        )
    failure = (len(rows) - len(valid)) / len(rows)
    blocked = plan["systematic_failure"] or failure > plan["max_failure"]
    return dict(
        plan=plan,
        min_draws=_min_draws(plan),
        planned=len(rows),
        planned_bases=len({k[0] for k in seen}),
        completed=len(complete),
        completed_bases=len({k[0] for k in complete}),
        failure_rate=failure,
        audit=audit,
        main=_summary(valid, len(rows), plan, blocked),
        conditional=_summary(matched, len(rows), plan, blocked),
    )


def topology_delta(left, right, *, conditional=False):
    """Left minus right on common planned slots with stable node mapping."""
    plan = left["plan"]
    if plan["topology_id"] == right["plan"]["topology_id"]:
        raise ValueError("expected distinct topologies")
    # Only the topology identifier may differ, including for future metadata.
    if (plan | {"topology_id": None}) != (right["plan"] | {"topology_id": None}):
        raise ValueError("incompatible plans")

    def index(report):
        return {tuple(r["key"]): r for r in report["audit"]}

    a, b = index(left), index(right)
    if a.keys() != b.keys():
        raise ValueError("unpaired plans")
    values = {}
    valid = 0
    for key in a:
        if "failure" in a[key] or "failure" in b[key]:
            continue
        valid += 1
        if conditional and any(r[key]["excluded_from_matched"] for r in (a, b)):
            continue
        values[key] = a[key]["metrics"]["delta"] - b[key]["metrics"]["delta"]
    blocked = (len(a) - valid) / len(a) > plan["max_failure"]
    return _estimate(values, len(a), plan, blocked or plan["systematic_failure"])


if __name__ == "__main__":
    print(json.dumps(compare(**json.load(sys.stdin)), allow_nan=False, indent=2))
