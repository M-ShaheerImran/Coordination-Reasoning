from __future__ import annotations

import random
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from . import logging_io as lio
from .game import LABELS, listing_order, score
from .parsing import parse_choice
from .prompts import build_prompt
from .providers import make_provider, require_keys
from .synthetic import SyntheticProvider

FIELDS = ("text", "trace", "reasoning_tokens", "input_tokens", "output_tokens", "latency", "attempts", "finish")


@dataclass(frozen=True)
class Session:
    family: str
    level_a: str
    level_b: str
    framing: str
    index: int

    @property
    def key(self):
        return f"{self.family}|{self.level_a}|{self.level_b}|{self.framing}|{self.index}"


def plan_sessions(exp):
    sessions = []
    for fam in exp.families:
        levels = fam.level_names
        pairs = [(level, level) for level in levels]
        if exp.mixed_matchups:
            for level in levels[1:]:
                pairs += [("off", level), (level, "off")]
        for framing in exp.framings:
            for level_a, level_b in pairs:
                for index in range(exp.sessions_per_cell):
                    sessions.append(Session(fam.name, level_a, level_b, framing, index))
    random.Random(exp.seed).shuffle(sessions)
    return sessions


def build_providers(exp, dry_run):
    if dry_run:
        return {f.name: SyntheticProvider(f, exp.seed) for f in exp.families}
    require_keys(exp.families)
    return {f.name: make_provider(f) for f in exp.families}


def ask(provider, prompt, level, labels, max_retries, ctx):
    total = {"reasoning_tokens": None, "input_tokens": 0, "output_tokens": 0, "latency": 0.0}
    reply, choice, attempts = None, None, 0
    for attempt in range(1, max_retries + 2):
        attempts = attempt
        reply = provider.complete(prompt, level, {**ctx, "attempt": attempt})
        choice = parse_choice(reply.text, labels)
        total["input_tokens"] += reply.input_tokens or 0
        total["output_tokens"] += reply.output_tokens or 0
        total["latency"] += reply.latency
        if reply.reasoning_tokens is not None:
            total["reasoning_tokens"] = (total["reasoning_tokens"] or 0) + reply.reasoning_tokens
        if choice is not None:
            break
    return choice, {
        "text": reply.text,
        "trace": reply.trace,
        "reasoning_tokens": total["reasoning_tokens"],
        "input_tokens": total["input_tokens"],
        "output_tokens": total["output_tokens"],
        "latency": round(total["latency"], 3),
        "attempts": attempts,
        "finish": reply.finish,
    }


def play_session(exp, session, provider, dry_run, sink, abort):
    labels = LABELS[session.framing]
    order = listing_order(session.index)
    levels = {"A": session.level_a, "B": session.level_b}
    history = []
    for rnd in range(1, exp.rounds + 1):
        if abort.is_set():
            return False
        picks, meta = {}, {}
        for role in ("A", "B"):
            prompt = build_prompt(session.framing, role, order, history, rnd, exp.rounds)
            ctx = {
                "session_key": session.key,
                "role": role,
                "round": rnd,
                "framing": session.framing,
                "history": history,
            }
            picks[role], meta[role] = ask(provider, prompt, levels[role], labels, exp.max_retries, ctx)
        score_a, score_b = score(picks["A"], picks["B"])
        entry = {"a": picks["A"], "b": picks["B"], "score_a": score_a, "score_b": score_b}
        history.append(entry)
        row = {
            "dry_run": dry_run,
            "session_key": session.key,
            "family": session.family,
            "model": exp.family(session.family).model,
            "level_a": session.level_a,
            "level_b": session.level_b,
            "matchup": "symmetric" if session.level_a == session.level_b else "mixed",
            "framing": session.framing,
            "session_index": session.index,
            "first_option": order[0],
            "round": rnd,
            "coordinated": picks["A"] is not None and picks["A"] == picks["B"],
            **entry,
        }
        for role in ("A", "B"):
            for field in FIELDS:
                row[f"{field}_{role.lower()}"] = meta[role][field]
        sink.write(row)
    return True


def run(exp, dry_run=False, providers=None, log=None):
    log = log or (lambda msg: print(msg, file=sys.stderr))
    out = exp.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rounds_path = out / lio.ROUNDS
    lio.register_design(out / lio.DESIGN, exp.design())
    existing = lio.read_jsonl(rounds_path)
    flags = {bool(r.get("dry_run")) for r in existing}
    if flags and flags != {dry_run}:
        raise RuntimeError(f"{out} already holds {'dry-run' if True in flags else 'real'} data")
    complete, dropped = lio.prune_incomplete(rounds_path, exp.rounds)
    if dropped:
        log(f"dropped {dropped} rows from incomplete sessions")
    pending = [s for s in plan_sessions(exp) if s.key not in complete]
    log(f"{len(complete)} sessions complete, {len(pending)} to run")
    if not pending:
        return {"completed": 0, "failed": 0, "skipped": len(complete)}
    providers = providers or build_providers(exp, dry_run)
    sink = lio.Sink(rounds_path)
    errors = lio.Sink(out / lio.ERRORS)
    abort = threading.Event()
    lock = threading.Lock()
    tally = Counter()

    def work(session):
        if abort.is_set():
            return
        try:
            ok = play_session(exp, session, providers[session.family], dry_run, sink, abort)
        except Exception as exc:
            errors.write({"session_key": session.key, "error": repr(exc)[:500]})
            with lock:
                tally["failed"] += 1
                if tally["failed"] >= exp.max_errors:
                    abort.set()
            return
        if ok:
            with lock:
                tally["completed"] += 1
                log(f"[{tally['completed']}/{len(pending)}] {session.key}")

    pool = ThreadPoolExecutor(max_workers=exp.concurrency)
    try:
        futures = [pool.submit(work, s) for s in pending]
        for future in as_completed(futures):
            future.result()
    except KeyboardInterrupt:
        abort.set()
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    if abort.is_set() and tally["failed"] >= exp.max_errors:
        raise RuntimeError(f"stopped after {tally['failed']} failed sessions, see {out / lio.ERRORS}")
    return {"completed": tally["completed"], "failed": tally["failed"], "skipped": len(complete)}


def preflight(exp, providers=None):
    providers = providers or build_providers(exp, False)
    labels = LABELS["standard"]
    prompt = build_prompt("standard", "A", listing_order(0), [], 1, exp.rounds)
    results = []
    for fam in exp.families:
        for level in fam.level_names:
            row = {"family": fam.name, "model": fam.model, "level": level}
            ctx = {"session_key": "preflight", "role": "A", "round": 1, "attempt": 1, "framing": "standard", "history": []}
            try:
                reply = providers[fam.name].complete(prompt, level, ctx)
            except Exception as exc:
                row.update(ok=False, error=repr(exc)[:300], flag="call failed")
                results.append(row)
                continue
            choice = parse_choice(reply.text, labels)
            observed = bool(reply.trace) or (reply.reasoning_tokens or 0) > 0
            if choice is None:
                flag = "unparseable reply"
            elif level == "off" and observed:
                flag = "reasoning observed in off arm"
            elif level != "off" and not observed:
                flag = "no reasoning observed"
            else:
                flag = ""
            row.update(
                ok=choice is not None,
                choice=choice,
                reasoning_observed=observed,
                reasoning_tokens=reply.reasoning_tokens,
                trace_chars=len(reply.trace),
                output_tokens=reply.output_tokens,
                latency=round(reply.latency, 2),
                finish=reply.finish,
                flag=flag,
            )
            results.append(row)
    return results
