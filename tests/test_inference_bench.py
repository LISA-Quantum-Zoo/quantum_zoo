import asyncio
import csv
import json
from pathlib import Path
from time import perf_counter

import pytest
from benchmarks.inference import bench
from benchmarks.inference.extract import extract


def test_protocol_and_totals():
    levels = bench.plan(bench.LEVELS, False)
    assert sum(n for _, n, _ in levels) == 1296
    assert sum(w for _, _, w in levels) == 45
    assert bench.plan(bench.LEVELS, True) == [(1, 2, 1)]
    with Path(bench.__file__).with_name("qz-8.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 28
    for engine in ("vLLM", "Ollama"):
        for profile in "AB":
            group = [
                r for r in rows if r["engine"] == engine and r["profile"] == profile
            ]
            assert [(int(r["concurrency"]), int(r["n"])) for r in group] == [
                (c, n) for c, n, _ in levels
            ]
            if profile == "A":
                valid = sum(
                    round(float(r["json_pct"]) * int(r["n"]) / 100) for r in group
                )
                assert valid == (1296 if engine == "vLLM" else 1281)
            else:
                assert all(not r["json_pct"] for r in group)
    with pytest.raises(ValueError, match="Incomplete"):
        extract([])


def test_request_parameters():
    for profile, limit in [("A", 96), ("B", 200)]:
        prompt = bench.messages(profile, 7)
        v = bench.payload("vllm", profile, prompt)
        o = bench.payload("ollama", profile, prompt)
        assert v["messages"] == o["messages"] == prompt
        assert v["max_tokens"] == o["options"]["num_predict"] == limit
        assert not v["chat_template_kwargs"]["enable_thinking"]
        assert not o["think"]
        assert o["options"]["seed"] == 42


def stream(engine, lines):
    async def events():
        for line in lines:
            yield line

    return asyncio.run(bench.parse(events(), engine, perf_counter()))


def test_sse_usage_and_fenced_json():
    reply = stream(
        "vllm",
        [
            'data: {"choices":[{"delta":{"role":"assistant"}}]}',
            'data: {"choices":[{"delta":{"content":"```json"}}]}',
            "data: "
            + json.dumps({"choices": [{"delta": {"content": '{"action":"skip"}```'}}]}),
            'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":3}}',
            "data: [DONE]",
        ],
    )
    assert reply["valid"] and reply["out"] == 3 and reply["inp"] == 12
    assert 0 <= reply["ttft"] <= reply["e2e"]
    assert reply["tpot"] >= 0


def test_ndjson_and_missing_data():
    end = '{"done":true,"prompt_eval_count":5,"eval_count":1}'
    response = stream("ollama", ['{"message":{"content":"[]"}}', end])
    assert not response["valid"] and response["tpot"] is None
    assert stream("ollama", [end]) == {"status": "empty"}
    with pytest.raises(ValueError):
        stream("ollama", ['{"message":{"content":"hi"}}'])
    with pytest.raises(ValueError):
        stream("vllm", ["data: [DONE]"])


def test_errors_and_invalid_json_are_separate():
    ok = dict(status="ok", out=2, inp=10, ttft=0.1, e2e=1, tpot=10, valid=True)
    results = [
        ok,
        dict(ok, valid=False, e2e=3),
        {"status": "error"},
        {"status": "empty"},
        {"status": "timeout"},
    ]
    row = bench.summarize("vllm", "A", 4, results, 4, 123)
    assert row["json_pct"] == 50 and row["success_pct"] == 40
    assert row["errors"] == row["empty"] == row["timeouts"] == 1
    assert row["e2e_p50_s"] == 2 and row["e2e_p95_s"] == 2.9
    assert row["req_s"] == 0.5 and row["total_tok_s"] == 6
    assert bench.summarize("ollama", "B", 1, results[2:], 4, None)["e2e_p50_s"] is None


def test_custom_inputs(tmp_path):
    file = tmp_path / "in.jsonl"
    messages = bench.messages("A", 3)
    file.write_text(json.dumps({"profile": "A", "messages": messages}) + "\n")
    assert bench.inputs(file, ["A"], 1) == {"A": [messages]}
    with pytest.raises(ValueError, match="Need"):
        bench.inputs(file, ["A", "B"], 1)
