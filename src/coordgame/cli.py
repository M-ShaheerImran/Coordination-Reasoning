import argparse
import sys

import pandas as pd

from .config import load_config

DRY_RUN_DIR = "results/dry_run"


def _print(df):
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(df.to_string(index=False))


def cmd_estimate(args):
    from .estimate import estimate

    exp = load_config(args.config, args.sessions, args.only)
    _print(estimate(exp, args.pilot))


def cmd_preflight(args):
    from .runner import preflight

    exp = load_config(args.config, only=args.only)
    results = preflight(exp)
    _print(pd.DataFrame(results))
    return 0 if all(r["ok"] and not r["flag"] for r in results) else 1


def cmd_run(args):
    from .runner import build_providers, preflight, run

    out = args.out or (DRY_RUN_DIR if args.dry_run else None)
    exp = load_config(args.config, args.sessions, args.only, out)
    providers = build_providers(exp, args.dry_run)
    if not args.dry_run and not args.skip_preflight:
        results = preflight(exp, providers)
        _print(pd.DataFrame(results))
        if not all(r["ok"] for r in results):
            print("preflight failed", file=sys.stderr)
            return 1
    summary = run(exp, dry_run=args.dry_run, providers=providers)
    print(summary)
    return 0


def cmd_analyze(args):
    from .analysis import run_analysis

    out, _ = run_analysis(args.run, args.high)
    print(out)


def cmd_coding_sheet(args):
    from .analysis import coding_sheet

    print(coding_sheet(args.run, args.per_cell, args.seed))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="coordgame")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("estimate")
    p.add_argument("--config", required=True)
    p.add_argument("--pilot")
    p.add_argument("--sessions", type=int)
    p.add_argument("--only", nargs="+")
    p.set_defaults(func=cmd_estimate)

    p = sub.add_parser("preflight")
    p.add_argument("--config", required=True)
    p.add_argument("--only", nargs="+")
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("run")
    p.add_argument("--config", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out")
    p.add_argument("--sessions", type=int)
    p.add_argument("--only", nargs="+")
    p.add_argument("--skip-preflight", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("analyze")
    p.add_argument("--run", required=True)
    p.add_argument("--high", type=float, default=0.8)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("coding-sheet")
    p.add_argument("--run", required=True)
    p.add_argument("--per-cell", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_coding_sheet)

    args = parser.parse_args(argv)
    try:
        return args.func(args) or 0
    except (RuntimeError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
