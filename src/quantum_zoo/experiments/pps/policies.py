"""QZ-54. Decide once per eligible slot. Tune on independent cascade costs.

Pass a recorded uniform draw from a dedicated stream keyed by planned slot.
Only call the agent if decision["call"] is true. On skip, close the batch
without changing model memory or the external schedule (QZ-15).

For each topology supply confirmed calls from separate tuning cascades,
with None for unknown costs or invalid runs. Use the same full reference
for all candidates of one scenario. Average repeat, condition, then graph
on common support. Choose the smaller parameter on equal distance.
Use reachable_pairs for the main QZ-62 plan. matched_pairs describes tuning
means only. Recheck costs for each held-out triple independently (QZ-17).
"""

from collections import defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from statistics import mean
from time import perf_counter_ns


def _unit(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("expected probability in [0, 1]")
    return value


@dataclass(frozen=True)
class Policy:
    mode: str
    parameter: float | None = None

    def __post_init__(self):
        if self.mode in ("threshold", "random"):
            _unit(self.parameter)
        elif self.mode != "full" or self.parameter is not None:
            raise ValueError("invalid policy")

    def decide(self, *, draw=None, extract=None, predict=None):
        """Use the slot's recorded draw. Only threshold evaluates the callbacks."""
        start = perf_counter_ns()
        score = feature_ns = None
        if self.mode == "full":
            call = True
        elif self.mode == "random":
            if _unit(draw) == 1:
                raise ValueError("draw must be below one")
            call = draw >= self.parameter
        else:
            before = perf_counter_ns()
            features = extract()
            feature_ns = perf_counter_ns() - before
            score = _unit(predict(features))
            call = score >= self.parameter
        return dict(
            call=call,
            score=score,
            draw=draw if self.mode == "random" else None,
            feature_ns=feature_ns,
            selection_ns=perf_counter_ns() - start,
        )


@dataclass(frozen=True)
class Costs:
    """One matched scenario, including one shared full run and all grid runs."""

    base: str
    condition: str
    repeat: str
    full: int | None
    threshold: dict[float, int | None]
    random: dict[float, int | None]

    @classmethod
    def from_dict(cls, record):
        """Restore numeric grid keys from a JSON registry run."""
        data = dict(record)
        for mode in ("threshold", "random"):
            grid = data[mode]
            data[mode] = {_unit(float(p)): n for p, n in grid.items()}
            if len(data[mode]) != len(grid):
                raise ValueError("duplicate parameter")
        return cls(**data)


def _saving(rows, mode, parameter):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        calls = getattr(row, mode)[parameter]
        groups[row.base][row.condition].append(Fraction(row.full - calls, row.full))
    return mean(mean(mean(v) for v in g.values()) for g in groups.values())


def tune(
    rows: list[Costs],
    *,
    tuning: set[str],
    held_out: set[str],
    taus: list[float],
    qs: list[float],
    targets: list[float],
    band_pp: float,
    epsilon_pp: float,
    topology_id: str,
    predictor_version: str,
):
    """One topology. Fractions for targets, percentage points for tolerances."""
    if not topology_id.strip():
        raise ValueError("missing topology_id")
    if not tuning or tuning & held_out or not predictor_version.strip():
        raise ValueError("invalid split or predictor version")
    for grid in (taus, qs, targets):
        if not grid or len({_unit(x) for x in grid}) != len(grid):
            raise ValueError("empty or duplicate grid")
    band, epsilon = Fraction(str(band_pp)), Fraction(str(epsilon_pp))
    if min(band, epsilon) < 0:
        raise ValueError("negative tolerance")

    seen = set()
    valid = []
    for row in rows:
        key = (row.base, row.condition, row.repeat)
        if row.base not in tuning or key in seen:
            raise ValueError("non-tuning or duplicate scenario")
        seen.add(key)
        if set(row.threshold) != set(taus) or set(row.random) != set(qs):
            raise ValueError("incomplete grid")
        counts = [row.full, *row.threshold.values(), *row.random.values()]
        for n in counts:
            if n is not None and (type(n) is not int or n < 0):
                raise ValueError("invalid call count")
        if row.full and None not in counts:
            valid.append(row)
    if not valid:
        raise ValueError("no common measurable scenarios")

    table = []
    levels = []
    choices = []
    for mode, grid in (("threshold", taus), ("random", qs)):
        savings = {p: _saving(valid, mode, p) for p in grid}
        choices.append(savings)
        for p, saving in savings.items():
            table.append(dict(mode=mode, parameter=p, saving=float(saving)))

    reachable_pairs = []
    matched_pairs = []
    for target in targets:
        goal = Fraction(str(target))
        tau, q = [min(grid, key=lambda p: (abs(grid[p] - goal), p)) for grid in choices]
        a, b = choices[0][tau], choices[1][q]
        gap = 100 * abs(a - b)
        level = dict(target=target, tau=tau, q=q, gap_pp=float(gap))
        if 100 * max(abs(a - goal), abs(b - goal)) > band:
            level["status"] = "outside_band"
        else:
            pair = [tau, q]
            if pair not in reachable_pairs:
                reachable_pairs.append(pair)
            level["status"] = "matched" if gap <= epsilon else "unmatched"
            if gap <= epsilon and pair not in matched_pairs:
                matched_pairs.append(pair)
        levels.append(level)

    return dict(
        topology_id=topology_id,
        predictor_version=predictor_version,
        skip="p < tau or u < q, according to mode",
        on_skip="close batch, preserve model memory and delivery history",
        band_pp=band_pp,
        epsilon_pp=epsilon_pp,
        tuning=sorted(tuning),
        held_out=sorted(held_out),
        runs=[asdict(row) for row in rows],
        included=[[r.base, r.condition, r.repeat] for r in valid],
        table=table,
        levels=levels,
        reachable_pairs=reachable_pairs,
        matched_pairs=matched_pairs,
    )
