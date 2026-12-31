import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from quantum_zoo import cli

ROOT = Path(__file__).resolve().parents[1]
SIX = ROOT / "examples/six.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def command(tmp_path, action, *extra):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, sys.path)))
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "quantum_zoo.cli",
            action,
            "--scenario",
            str(SIX),
            *extra,
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_check_without_engine(tmp_path):
    result = command(tmp_path, "check")
    assert result.returncode == 0, result.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "field,value",
    [
        ("agent_mode", "llm"),
        ("allow_remote", 0),
        ("horizon", True),
        ("graph", {"A": ["missing"]}),
        ("forced_skip", ["Z"]),
        ("source", "Z"),
        ("text", " "),
        ("token", "do-not-print"),
    ],
)
def test_invalid_before_run(tmp_path, field, value, capsys):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({**read(SIX), field: value}), encoding="utf-8")
    assert cli.main(["run", "--scenario", str(path), "--output", str(tmp_path / "out")])
    err = capsys.readouterr().err
    assert field in err and "do-not-print" not in err
    assert not (tmp_path / "out").exists()


def test_run_twice(tmp_path):
    pytest.importorskip("quantum_zoo.engine.step")
    first = command(tmp_path, "run")
    assert first.returncode == 0, first.stderr
    folder = Path(first.stdout.strip())
    original = {p.name: p.read_bytes() for p in folder.iterdir()}
    assert read(folder / "manifest.json")["scenario"] == read(SIX)
    events = read(folder / "events.json")
    assert events[0]["publications"][0]["sender"] == "A"
    assert events[1]["slots"][2][2] == "skipped"
    assert events[1]["publications"][0]["sender"] == "B"
    assert read(folder / "states.json")[-1]["states"]["D"]["seen"] == 1
    assert read(folder / "summary.json")["status"] == "complete"
    assert command(tmp_path, "run", "--output", str(folder)).returncode != 0
    assert original == {p.name: p.read_bytes() for p in folder.iterdir()}
    second = command(tmp_path, "run", "--horizon", "2")
    assert second.returncode == 0
    other = Path(second.stdout.strip())
    assert other != folder and read(other / "summary.json")["steps"] == 2


def test_interruption(tmp_path, monkeypatch):
    pytest.importorskip("quantum_zoo.engine.step")

    def interrupt(*args):
        raise asyncio.CancelledError

    monkeypatch.setattr(cli, "react", interrupt)
    folder = tmp_path / "partial"
    assert cli.main(["run", "--scenario", str(SIX), "--output", str(folder)]) == 130
    assert read(folder / "summary.json") == {
        "status": "incomplete",
        "reason": "CancelledError",
        "steps": 1,
    }
    assert len(read(folder / "events.json")) == 1
