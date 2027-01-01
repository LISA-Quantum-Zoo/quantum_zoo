from collections import defaultdict
from itertools import groupby, product

from examples.llm_scenarios import pilot


def test_pilot_covers_all_conditions_in_reproducible_runs():
    rows = list(pilot())
    assert len(rows) == 1024
    assert rows == list(pilot())
    blocks = defaultdict(list)
    for _, group in groupby(rows, key=lambda row: row["run_id"]):
        run = list(group)
        assert [r["step"] for r in run] == list(range(1, 9))
        assert len({r["news_id"] for r in run}) == 8
        first = run[0]
        blocks[first["block_id"]].append(
            (first["direction"], first["path"], first["memory"])
        )
    assert len(blocks) == 8
    assert {(r["topic"], r["profile_id"], r["seed"]) for r in rows} == set(
        product(("weather", "festival"), ("reader-7", "reader-8"), (42, 43))
    )
    expected = set(
        product(
            ("to_positive", "to_negative"),
            ("abrupt", "gradual", "target", "source"),
            ("last2", "reset"),
        )
    )
    assert all(set(order) == expected for order in blocks.values())
    assert len({tuple(order) for order in blocks.values()}) > 1


def test_tone_changes_without_changing_the_fact():
    paths = {
        "abrupt": "----++++",
        "gradual": "--00++++",
        "target": "++++++++",
        "source": "--------",
    }
    tones = {"-": (" :(", "negative"), "0": ("", "neutral"), "+": (" :)", "positive")}
    facts = {}
    for row in pilot():
        sign = paths[row["path"]][row["step"] - 1]
        if row["direction"] == "to_negative":
            sign = {"-": "+", "+": "-", "0": "0"}[sign]
        suffix, emotion = tones[sign]
        [(text, label)] = row["news"]
        assert label == emotion
        fact = facts.setdefault(row["news_id"], text.removesuffix(suffix))
        assert text == fact + suffix
    assert len(set(facts.values())) == 16


def test_only_previous_inputs_are_visible_and_history_resets_between_runs():
    for _, group in groupby(pilot(), key=lambda row: row["run_id"]):
        past = []
        for row in group:
            assert row["history"] == (past[-2:] if row["memory"] == "last2" else [])
            past.extend(row["news"])


def test_same_current_input_at_step_five_and_same_window_at_seven():
    cases = defaultdict(list)
    for row in pilot():
        if row["path"] != "source" and row["step"] in (5, 7):
            key = row["block_id"], row["direction"], row["memory"], row["step"]
            cases[key].append(row)
    for (_, _, memory, step), rows in cases.items():
        assert len(rows) == 3
        assert len({(r["profile_id"], r["role"], *r["news"]) for r in rows}) == 1
        windows = {tuple(r["history"]) for r in rows}
        assert len(windows) == (3 if memory == "last2" and step == 5 else 1)
