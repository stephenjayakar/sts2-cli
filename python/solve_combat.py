#!/usr/bin/env python3
"""Run a bounded deterministic combat solver for a scenario JSON file."""

from __future__ import annotations

import argparse
import json
import sys

from combat_solver import CombatSolver
from scenario import ScenarioError, load_scenario


def _human_summary(result: dict) -> str:
    status = result.get("status")
    outcome = "victory" if result.get("victory") else "no victory"
    hp = f"{result.get('starting_hp')} -> {result.get('ending_hp')}"
    limits = result.get("limits_hit") or []
    suffix = f"; limits={','.join(limits)}" if limits else ""
    return (
        f"{result.get('scenario')}: {status}, {outcome}, hp {hp}, "
        f"turns={result.get('turns')}, actions={len(result.get('actions', []))}, "
        f"states={result.get('states_evaluated')}{suffix}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", help="Path to a combat scenario JSON file")
    parser.add_argument("--lang", default="en", help="Headless localization language")
    parser.add_argument(
        "--build",
        action="store_true",
        help="Let dotnet build before running instead of using --no-build",
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Suppress the compact human summary on stderr",
    )
    args = parser.parse_args(argv)

    try:
        scenario = load_scenario(args.scenario)
        result = CombatSolver(scenario, lang=args.lang, no_build=not args.build).solve()
    except (ScenarioError, OSError, RuntimeError) as exc:
        error = {"status": "error", "error": str(exc)}
        print(json.dumps(error, ensure_ascii=False, indent=2))
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not args.json_only:
        print(_human_summary(result), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
