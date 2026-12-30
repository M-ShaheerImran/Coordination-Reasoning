import json
from collections import Counter

import pytest

from coordgame import logging_io as lio
from coordgame.runner import play_session, plan_sessions, run
from coordgame.providers import Reply


def rows_of(exp):
    return lio.read_jsonl(exp.output_dir / lio.ROUNDS)


def test_plan_covers_every_cell(exp):
    sessions = plan_sessions(exp)
    expected = 0
    for fam in exp.families:
        n = len(fam.level_names)
        pairs = n + 2 * (n - 1)
        expected += pairs * len(exp.framings) * exp.sessions_per_cell
    assert len(sessions) == expected
    assert len({s.key for s in sessions}) == len(sessions)


def test_plan_without_mixed_matchups(exp):
    from dataclasses import replace

    plain = replace(exp, mixed_matchups=False)
    assert all(s.level_a == s.level_b for s in plan_sessions(plain))


def test_dry_run_writes_complete_tagged_rows(exp):
    summary = run(exp, dry_run=True, log=lambda m: None)
    assert summary["failed"] == 0
    rows = rows_of(exp)
    assert len(rows) == len(plan_sessions(exp)) * exp.rounds
    assert all(r["dry_run"] is True for r in rows)
    counts = Counter(r["session_key"] for r in rows)
    assert set(counts.values()) == {exp.rounds}


def test_order_flips_with_session_index(exp):
    run(exp, dry_run=True, log=lambda m: None)
    firsts = {r["session_index"]: r["first_option"] for r in rows_of(exp)}
    assert firsts[0] == "X" and firsts[1] == "Y"


def test_resume_skips_complete_sessions(exp):
    run(exp, dry_run=True, log=lambda m: None)
    before = (exp.output_dir / lio.ROUNDS).read_text()
    summary = run(exp, dry_run=True, log=lambda m: None)
    assert summary["completed"] == 0
    assert (exp.output_dir / lio.ROUNDS).read_text() == before


def test_resume_drops_partial_sessions_and_finishes_them(exp):
    run(exp, dry_run=True, log=lambda m: None)
    path = exp.output_dir / lio.ROUNDS
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-3]) + "\n")
    run(exp, dry_run=True, log=lambda m: None)
    counts = Counter(r["session_key"] for r in rows_of(exp))
    assert set(counts.values()) == {exp.rounds}
    assert len(counts) == len(plan_sessions(exp))


def test_truncated_final_line_is_ignored(exp):
    run(exp, dry_run=True, log=lambda m: None)
    path = exp.output_dir / lio.ROUNDS
    with path.open("a") as fh:
        fh.write('{"session_key": "broken')
    run(exp, dry_run=True, log=lambda m: None)
    assert all("session_key" in json.loads(line) for line in path.read_text().splitlines())


def test_dry_and_real_data_cannot_mix(exp):
    run(exp, dry_run=True, log=lambda m: None)
    with pytest.raises(RuntimeError):
        run(exp, dry_run=False, providers={}, log=lambda m: None)


def test_design_change_is_rejected(exp):
    from dataclasses import replace

    run(exp, dry_run=True, log=lambda m: None)
    with pytest.raises(RuntimeError):
        run(replace(exp, rounds=exp.rounds + 1), dry_run=True, log=lambda m: None)


def test_extending_sessions_adds_only_new(exp):
    from dataclasses import replace

    run(exp, dry_run=True, log=lambda m: None)
    first = len(rows_of(exp))
    run(replace(exp, sessions_per_cell=exp.sessions_per_cell + 1), dry_run=True, log=lambda m: None)
    assert len(rows_of(exp)) > first


class Scripted:
    def __init__(self, texts):
        self.texts = list(texts)
        self.calls = 0

    def complete(self, prompt, level, ctx):
        self.calls += 1
        text = self.texts.pop(0) if self.texts else "Opera"
        return Reply(text=text, input_tokens=3, output_tokens=2, finish="stop")


def test_invalid_reply_is_retried_then_scored_zero(exp):
    from coordgame.runner import Session
    import threading

    provider = Scripted(["no idea"] * 3 + ["Opera"])
    sink = lio.Sink(exp.output_dir / "x.jsonl")
    session = Session("claude", "off", "off", "standard", 0)
    from dataclasses import replace

    short = replace(exp, rounds=1)
    play_session(short, session, provider, True, sink, threading.Event())
    row = lio.read_jsonl(exp.output_dir / "x.jsonl")[0]
    assert row["a"] is None and row["b"] == "X"
    assert (row["score_a"], row["score_b"]) == (0, 0)
    assert row["coordinated"] is False
    assert row["attempts_a"] == exp.max_retries + 1
    assert row["attempts_b"] == 1
    assert row["input_tokens_a"] == 3 * (exp.max_retries + 1)


def test_failed_sessions_stop_the_run(exp):
    from dataclasses import replace

    class Broken:
        def complete(self, *args, **kwargs):
            raise ValueError("bad request")

    providers = {f.name: Broken() for f in exp.families}
    with pytest.raises(RuntimeError):
        run(replace(exp, max_errors=2), providers=providers, dry_run=True, log=lambda m: None)
    assert len(lio.read_jsonl(exp.output_dir / lio.ERRORS)) >= 2


def test_preflight_flags_reasoning_mismatches(exp):
    from coordgame.runner import preflight

    class Fake:
        def __init__(self, observe_off):
            self.observe_off = observe_off

        def complete(self, prompt, level, ctx):
            on = level != "off"
            return Reply(text="Opera", trace="thinking" if (on or self.observe_off) else "", reasoning_tokens=5 if on else 0, output_tokens=7, finish="stop")

    providers = {f.name: Fake(f.name == "claude") for f in exp.families}
    flags = {(r["family"], r["level"]): r["flag"] for r in preflight(exp, providers)}
    assert flags[("claude", "off")] == "reasoning observed in off arm"
    assert flags[("gpt5", "off")] == ""
    assert flags[("gpt5", "high")] == ""


def test_preflight_reports_call_failures(exp):
    from coordgame.runner import preflight

    class Broken:
        def complete(self, *args, **kwargs):
            raise ValueError("bad request")

    results = preflight(exp, {f.name: Broken() for f in exp.families})
    assert all(not r["ok"] for r in results)
    assert all("bad request" in r["error"] for r in results)


def test_real_run_requires_keys(exp, monkeypatch):
    from coordgame.cli import main

    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    assert main(["run", "--config", str(root / "config/dry_run.yaml"), "--out", str(exp.output_dir)]) == 1
