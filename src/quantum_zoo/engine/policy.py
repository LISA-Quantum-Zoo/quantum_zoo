"""QZ-32. Select before dispatch, using only delivered inputs from this run.

Pass selector=None to Simulation for ordinary full polling. For a tuned run
use from_registry with the exact reachable pair and the saved QZ-57 predictor.
Agent kinds come from the scenario, independently of profiles. A threshold
run requires explicit coverage of all LLM agents by the predictor. Random
runs use recorded draws keyed by (step, agent), never the generation seed.

QZ-22 must bind predictor_version to the exact serialized artifact (e.g. a
content digest in the run manifest). The registry checks only the version
label. Do not use that check alone to establish model identity.
feature_ns is part of selection_ns. Sum only selection_ns for total cost.
Replace the history scan with per-recipient/news closed delivery counts
after verifying parity with before_call. Once #10, #11 and #15 land, make
the integration imports mandatory in CI.
"""

from math import isfinite
from types import SimpleNamespace


def _delivery(d):
    message = SimpleNamespace(**d["message"])
    return SimpleNamespace(**(d | {"message": message}))


class Selection:
    """Bind one scenario to a QZ-54 Policy and optional QZ-57 callbacks."""

    def __init__(
        self,
        policy,
        kinds,
        *,
        extract=None,
        predict=None,
        supported=(),
        draws=None,
        predictor_version=None,
    ):
        self.policy = policy
        self.kinds = dict(kinds)
        self.draws = dict(draws or {})
        self.extract = extract
        self.predict = predict
        self.version = predictor_version
        if set(self.kinds.values()) - {"classical", "quantum", "llm"}:
            raise ValueError("unknown agent kind")
        if policy.mode == "threshold":
            if not callable(extract) or not callable(predict):
                raise ValueError("missing predictor or feature extractor")
            if not self._agents() <= set(supported):
                raise ValueError("unsupported LLM profile")
        elif policy.mode not in ("full", "random"):
            raise ValueError("unknown policy")

    def _agents(self):
        return {a for a, kind in self.kinds.items() if kind == "llm"}

    def validate(self, agents, plan):
        if set(agents) != self.kinds.keys():
            raise ValueError("agent kind mismatch")
        for step, slots in plan.items():
            for slot in slots:
                if slot.skip:
                    raise ValueError("cannot combine preset skips with selection")
                if self.policy.mode == "random" and self.kinds[slot.agent] == "llm":
                    draw = self.draws.get((step, slot.agent))
                    if type(draw) not in (int, float) or not 0 <= draw < 1:
                        raise ValueError("missing or invalid slot draw")

    def decide(self, *, agent, step, inbox, history):
        mode = self.policy.mode
        if not inbox or self.kinds[agent] != "llm" or mode == "full":
            return None

        def features():
            # QZ-15 closes the whole available batch for one news item.
            # Earlier deliveries of that item therefore belong to closed slots.
            first = inbox[0]
            rows = [*history(), *inbox]
            values = self.extract(
                map(_delivery, rows),
                recipient=agent,
                news_id=first["message"]["news_id"],
                step=step,
                closed_through=first["available_step"] - 1,
            )
            if len(values) != 3 or any(type(x) is not int or x < 0 for x in values):
                raise ValueError("invalid features")
            return values

        result = self.policy.decide(
            draw=self.draws.get((step, agent)), extract=features, predict=self.predict
        )
        call = result["call"]
        score = result["score"]
        parameter = self.policy.parameter
        if mode == "threshold":
            if not isfinite(score):
                raise ValueError("invalid score")
            reason = "above_threshold" if call else "below_threshold"
            if score == parameter:
                reason = "equal_threshold"
        else:
            reason = "random_call" if call else "random_skip"
        return dict(
            policy=mode,
            predictor_version=self.version if mode == "threshold" else None,
            threshold=parameter if mode == "threshold" else None,
            q=parameter if mode == "random" else None,
            score=score,
            draw=result["draw"],
            action="call" if call else "skip",
            reason=reason,
            feature_ns=result["feature_ns"],
            selection_ns=result["selection_ns"],
        )


def from_registry(
    report, *, topology_id, pair, mode, kinds, model=None, version=None, **options
):
    """Bind a serialized tuning record. Full polling needs no tuning artifacts."""
    from quantum_zoo.experiments.pps.policies import Policy

    known = list(pair) in report["reachable_pairs"]
    if report["topology_id"] != topology_id or not known:
        raise ValueError("unknown topology or parameter pair")
    tau, q = pair
    if mode == "random":
        return Selection(Policy(mode, q), kinds, **options)
    if mode != "threshold" or not version or version != report["predictor_version"]:
        raise ValueError("invalid mode or predictor version")
    if not model:
        raise ValueError("missing predictor")
    from quantum_zoo.experiments.pps.features import Predictor, before_call

    return Selection(
        Policy(mode, tau),
        kinds,
        extract=before_call,
        predict=Predictor.loads(model).predict,
        predictor_version=version,
        **options,
    )
