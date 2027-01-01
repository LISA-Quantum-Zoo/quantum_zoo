"""Generate the QZ-45 pilot inputs as JSONL without calling a model."""

import json
from itertools import product
from random import Random

VERSION = "context-v1"
ORDER_SEED = 45
TOPICS = {
    "weather": (
        "снег",
        "скоро ветер",
        "жара",
        "скоро град",
        "скоро солнце",
        "ливень",
        "гроза",
        "мороз",
    ),
    "festival": (
        "джаз",
        "далее балет",
        "далее рок",
        "далее опера",
        "далее кино",
        "цирк",
        "далее танцы",
        "далее шоу",
    ),
}
PROFILES = ("reader-7", "reader-8")
SEEDS = (42, 43)
PATHS = {
    "abrupt": "----++++",
    "gradual": "--00++++",
    "target": "++++++++",
    "source": "--------",
}
TONES = {"-": (" :(", "negative"), "0": ("", "neutral"), "+": (" :)", "positive")}


def trajectory(topic, path, direction):
    signs = PATHS[path]
    if direction == "to_negative":
        signs = signs.translate(str.maketrans("+-", "-+"))
    elif direction != "to_positive":
        raise ValueError(f"Unknown direction: {direction}")
    for fact, sign in zip(TOPICS[topic], signs, strict=True):
        suffix, emotion = TONES[sign]
        yield fact + suffix, emotion


def pilot():
    rng = Random(ORDER_SEED)
    for topic, profile, seed in product(TOPICS, PROFILES, SEEDS):
        block = f"{topic}-{profile}-{seed}"
        conditions = list(
            product(PATHS, ("to_positive", "to_negative"), ("last2", "reset"))
        )
        rng.shuffle(conditions)
        for path, direction, memory in conditions:
            run = f"{block}-{path}-{direction}-{memory}"
            inputs = list(trajectory(topic, path, direction))
            for i, current in enumerate(inputs):
                yield {
                    "version": VERSION,
                    "block_id": block,
                    "run_id": run,
                    "topic": topic,
                    "profile_id": profile,
                    "seed": seed,
                    "path": path,
                    "direction": direction,
                    "memory": memory,
                    "step": i + 1,
                    "news_id": f"{topic}-{i + 1}",
                    "role": "друг",
                    "history": inputs[max(0, i - 2) : i] if memory == "last2" else [],
                    "news": [current],
                }


if __name__ == "__main__":
    for row in pilot():
        print(json.dumps(row, ensure_ascii=False))
