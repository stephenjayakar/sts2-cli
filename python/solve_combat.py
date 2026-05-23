#!/usr/bin/env python3
"""Run a deterministic combat solver for a scenario JSON file."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from typing import Any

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


def _solve_path(path: str, *, lang: str, no_build: bool, exact: bool) -> dict[str, Any]:
    try:
        scenario = load_scenario(path)
        return CombatSolver(scenario, lang=lang, no_build=no_build, exact=exact).solve()
    except (ScenarioError, OSError, RuntimeError) as exc:
        return {"scenario_path": path, "status": "error", "error": str(exc)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", nargs="+", help="Path to one or more combat scenario JSON files")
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
    parser.add_argument(
        "--exact",
        action="store_true",
        help="Use exhaustive deterministic search instead of bounded beam search",
    )
    parser.add_argument(
        "--scenario-workers",
        type=int,
        default=1,
        help="Number of scenario files to solve concurrently when multiple paths are provided",
    )
    args = parser.parse_args(argv)

    if args.scenario_workers <= 0:
        print(json.dumps({"status": "error", "error": "--scenario-workers must be positive"}, ensure_ascii=False, indent=2))
        return 1

    if len(args.scenario) == 1:
        result = _solve_path(args.scenario[0], lang=args.lang, no_build=not args.build, exact=args.exact)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not args.json_only:
            print(_human_summary(result), file=sys.stderr)
        return 1 if result.get("status") == "error" else 0

    workers = min(args.scenario_workers, len(args.scenario))
    results: list[dict[str, Any]] = []
    if workers == 1:
        results = [
            _solve_path(path, lang=args.lang, no_build=not args.build, exact=args.exact)
            for path in args.scenario
        ]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            future_by_index = {
                executor.submit(
                    _solve_path,
                    path,
                    lang=args.lang,
                    no_build=not args.build,
                    exact=args.exact,
                ): i
                for i, path in enumerate(args.scenario)
            }
            indexed: list[tuple[int, dict[str, Any]]] = []
            for future in concurrent.futures.as_completed(future_by_index):
                indexed.append((future_by_index[future], future.result()))
            results = [result for _, result in sorted(indexed, key=lambda item: item[0])]

    print(json.dumps(results, ensure_ascii=False, indent=2))
    if not args.json_only:
        for result in results:
            print(_human_summary(result), file=sys.stderr)
    return 1 if any(result.get("status") == "error" for result in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
