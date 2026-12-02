#!/usr/bin/env python3
"""Zero-Rust Defect Blitz A5 Solver CLI (`Sts2Headless` + In-Engine CRN Search + 33-Model Macro Jury).

Runs the full champion solver with ZERO `rust_sim` / `sts2_sim` dependency:
  - Macro Brain:   33-Model Round-9 Causal Macro Jury
                   (`real_macro_value_v2_r6/r8.pt` + `counterfactual_macro_q_r7/r8/r9.pt`)
  - Combat Brain:  In-Engine C# CRN Rollout Search (`STS2_ENGINE_SEARCH=1`) inside
                   `Sts2Headless` using real `sts2.dll` + Triple 16-Head `RichAz v3`
                   (`rich_az_v3_r6/r7/r8_mh16.bin`) + `InRustAzNet` (`in_rust_az_r8_h128.bin`)

Examples:
  python python/solver/play_zero_rust.py --seed blitz_dev_0
  python python/solver/play_zero_rust.py --seeds blitz_dev_0 blitz_dev_1 --search-workers 8
  python python/solver/play_zero_rust.py --runs 10 --seed-prefix blitz_dev_ --workers 2 --search-workers 4
  python python/solver/play_zero_rust.py --print-config
  python python/solver/play_zero_rust.py --continue /path/to/current_run.save
  python python/solver/play_zero_rust.py --continue /path/to/current_run.save --max-floors 3 --save-out continued.save
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

SOLVER_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON_DIR = os.path.dirname(SOLVER_DIR)
REPO_ROOT = os.path.dirname(PYTHON_DIR)
MODELS_DIR = os.path.join(REPO_ROOT, "models")

if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)


DEFAULT_MACRO_JURY_FILES: tuple[str, ...] = (
    "real_macro_value_v2_r6.pt",
    "real_macro_value_v2_r8.pt",
    "counterfactual_macro_q_r7.pt",
    "counterfactual_macro_q_r8.pt",
    "counterfactual_macro_q_r9.pt",
)

DEFAULT_RICH_AZ_FILES: tuple[str, ...] = (
    "rich_az_v3_r6_mh16.bin",
    "rich_az_v3_r7_mh16.bin",
    "rich_az_v3_r8_mh16.bin",
)

DEFAULT_IN_RUST_AZ_FILE = "in_rust_az_r8_h128.bin"


def resolve_existing_models(filenames: tuple[str, ...], models_dir: str = MODELS_DIR) -> list[str]:
    found: list[str] = []
    for name in filenames:
        p = os.path.join(models_dir, name)
        if os.path.isfile(p):
            found.append(os.path.abspath(p))
    return found


def build_zero_rust_env(
    *,
    models_dir: str = MODELS_DIR,
    engine_search: bool = True,
    search_workers: int | None = None,
    a3b_rollouts: int | None = None,
    boss_rollouts: int | None = None,
    elite_rollouts: int | None = None,
    monster_rollouts: int | None = None,
    macro_weight: float | None = None,
    use_macro_jury: bool = True,
) -> dict[str, str]:
    """Return optimal zero-`rust_sim` environment variable settings."""
    env: dict[str, str] = {
        # Low-memory workstation GC for Sts2Headless workers (never Server GC multi-heap bloat)
        "DOTNET_gcServer": os.environ.get("DOTNET_gcServer", "0"),
        "DOTNET_GCHeapCount": os.environ.get("DOTNET_GCHeapCount", "1"),
        "COMPlus_gcServer": os.environ.get("COMPlus_gcServer", "0"),
        # Strictly disable all Rust simulator hooks
        "STS2_USE_RUST_MCTS": "0",
        "STS2_USE_RUST_MACRO_MCTS": "0",
        "STS2_USE_RUST_SHOP_MCTS": "0",
        # In-engine C# combat search
        "STS2_ENGINE_SEARCH": "1" if engine_search else "0",
        "STS2_ENGINE_SEARCH_TIMEOUT": os.environ.get("STS2_ENGINE_SEARCH_TIMEOUT", "120.0"),
        "STS2_THROW_ROCK": os.environ.get("STS2_THROW_ROCK", "1"),
        "STS2_EVOLVED_TIERS": os.environ.get("STS2_EVOLVED_TIERS", "1"),
        "STS2_PHASE5_MACRO": os.environ.get("STS2_PHASE5_MACRO", "1"),
        "STS2_SHOP_ZERO_POT_BOOST": os.environ.get("STS2_SHOP_ZERO_POT_BOOST", "1"),
        # RichAz v3 + InRustAz weights for C# combat rollouts
        "STS2_RICH_AZ_WEIGHT": os.environ.get("STS2_RICH_AZ_WEIGHT", "4200.0"),
        "STS2_RICH_AZ_HP_WEIGHT": os.environ.get("STS2_RICH_AZ_HP_WEIGHT", "40.0"),
        "STS2_RICH_AZ_RUN_WEIGHT": os.environ.get("STS2_RICH_AZ_RUN_WEIGHT", "1100.0"),
        "STS2_AZ_POL_W": os.environ.get("STS2_AZ_POL_W", "35.0"),
        # Macro V2 Round-9 33-Model Champion defaults
        "STS2_MACRO_V2_ACT_AWARE": os.environ.get("STS2_MACRO_V2_ACT_AWARE", "1"),
        "STS2_EXACT_SHOP_BUNDLES": os.environ.get("STS2_EXACT_SHOP_BUNDLES", "1"),
        "STS2_MACRO_V2_SHOP_W": os.environ.get("STS2_MACRO_V2_SHOP_W", "95.0"),
        "STS2_MACRO_V2_EVENT_MULT": os.environ.get("STS2_MACRO_V2_EVENT_MULT", "1.5"),
    }

    if search_workers is not None:
        env["STS2_ENGINE_SEARCH_WORKERS"] = str(max(1, min(16, int(search_workers))))
    else:
        env["STS2_ENGINE_SEARCH_WORKERS"] = os.environ.get("STS2_ENGINE_SEARCH_WORKERS", "8")

    if a3b_rollouts is not None:
        env["STS2_ENGINE_SEARCH_A3B_ROLLOUTS"] = str(max(1, int(a3b_rollouts)))
    else:
        env["STS2_ENGINE_SEARCH_A3B_ROLLOUTS"] = os.environ.get("STS2_ENGINE_SEARCH_A3B_ROLLOUTS", "48")

    if boss_rollouts is not None:
        env["STS2_ENGINE_SEARCH_BOSS_ROLLOUTS"] = str(max(1, int(boss_rollouts)))
    else:
        env["STS2_ENGINE_SEARCH_BOSS_ROLLOUTS"] = os.environ.get("STS2_ENGINE_SEARCH_BOSS_ROLLOUTS", "36")

    if elite_rollouts is not None:
        env["STS2_ENGINE_SEARCH_ELITE_ROLLOUTS"] = str(max(1, int(elite_rollouts)))
    else:
        env["STS2_ENGINE_SEARCH_ELITE_ROLLOUTS"] = os.environ.get("STS2_ENGINE_SEARCH_ELITE_ROLLOUTS", "24")

    if monster_rollouts is not None:
        env["STS2_ENGINE_SEARCH_MONSTER_ROLLOUTS"] = str(max(1, int(monster_rollouts)))
    else:
        env["STS2_ENGINE_SEARCH_MONSTER_ROLLOUTS"] = os.environ.get("STS2_ENGINE_SEARCH_MONSTER_ROLLOUTS", "16")
    if use_macro_jury:
        macro_paths = os.environ.get("STS2_MACRO_VALUE_V2_MODEL", "").strip()
        if not macro_paths:
            found_macro = resolve_existing_models(DEFAULT_MACRO_JURY_FILES, models_dir)
            macro_paths = ",".join(found_macro)
        if macro_paths:
            env["STS2_MACRO_VALUE_V2_MODEL"] = macro_paths
            w = macro_weight if macro_weight is not None else float(os.environ.get("STS2_MACRO_VALUE_V2_WEIGHT", "550.0"))
            env["STS2_MACRO_VALUE_V2_WEIGHT"] = str(w)
    else:
        env["STS2_MACRO_VALUE_V2_MODEL"] = ""
        env["STS2_MACRO_VALUE_V2_WEIGHT"] = "0.0"

    rich_paths = os.environ.get("STS2_RICH_AZ_PATH", "").strip()
    if not rich_paths:
        found_rich = resolve_existing_models(DEFAULT_RICH_AZ_FILES, models_dir)
        rich_paths = ",".join(found_rich)
    if rich_paths:
        env["STS2_RICH_AZ_PATH"] = rich_paths

    az_path = os.environ.get("STS2_IN_RUST_AZ_PATH", "").strip()
    if not az_path:
        cand_az = os.path.join(models_dir, DEFAULT_IN_RUST_AZ_FILE)
        if os.path.isfile(cand_az):
            az_path = os.path.abspath(cand_az)
    if az_path:
        env["STS2_IN_RUST_AZ_PATH"] = az_path

    return env


def apply_zero_rust_env(env_overrides: dict[str, str]) -> None:
    for k, v in env_overrides.items():
        os.environ[k] = v


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the 100% zero-rust_sim Defect Blitz A5 solver on live Sts2Headless.",
    )
    parser.add_argument("--seed", type=str, default=None, help="Single seed to play (e.g. blitz_dev_0)")
    parser.add_argument("--seeds", nargs="+", default=None, help="Explicit list of seeds to play")
    parser.add_argument("--runs", type=int, default=1, help="Number of seeds when using --seed-prefix (default: 1)")
    parser.add_argument("--seed-prefix", type=str, default="blitz_dev_", help="Seed prefix (default: blitz_dev_)")
    parser.add_argument("--start-index", type=int, default=0, help="Start seed index (default: 0)")
    parser.add_argument("--character", type=str, default="Defect", help="Character name (default: Defect)")
    parser.add_argument("--mode", type=str, default="Blitz", help="Game mode (default: Blitz)")
    parser.add_argument("--ascension", type=int, default=5, help="Ascension level (default: 5)")
    parser.add_argument("--act1", type=str, default="random", help="Act 1 override (default: random)")
    parser.add_argument("--workers", type=int, default=1, help="Outer parallel game workers (default: 1)")
    parser.add_argument(
        "--search-workers",
        type=int,
        default=8,
        help="Sidecar Sts2Headless workers per EngineSearchPool (1..16, default: 8)",
    )
    parser.add_argument("--a3b-rollouts", type=int, default=48, help="CRN rollouts on Act 3 Boss (default: 48)")
    parser.add_argument("--boss-rollouts", type=int, default=36, help="CRN rollouts on Act 1/2 Boss (default: 36)")
    parser.add_argument("--elite-rollouts", type=int, default=24, help="CRN rollouts on Elites (default: 24)")
    parser.add_argument("--monster-rollouts", type=int, default=16, help="CRN rollouts on Monsters (default: 16)")
    parser.add_argument("--macro-weight", type=float, default=None, help="Override STS2_MACRO_VALUE_V2_WEIGHT (default: 550.0)")
    parser.add_argument("--no-engine-search", action="store_true", help="Disable STS2_ENGINE_SEARCH (use combat.py)")
    parser.add_argument("--no-macro-jury", action="store_true", help="Disable 33-model Macro Jury")
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-action IPC timeout in seconds (default: 60.0)")
    parser.add_argument("--max-steps", type=int, default=2000, help="Max steps per run (default: 2000)")
    parser.add_argument(
        "--continue",
        dest="continue_save",
        type=str,
        default=None,
        help="Continue from an existing STS2 save file (e.g. current_run.save); never modified in place",
    )
    parser.add_argument(
        "--save-out",
        type=str,
        default=None,
        help="Optional path to write a native continue save when stopping (e.g. with --max-floors)",
    )
    parser.add_argument(
        "--allow-in-place",
        action="store_true",
        help="Explicitly allow --save-out to overwrite --continue in place (not recommended)",
    )
    parser.add_argument(
        "--max-floors",
        type=int,
        default=None,
        help="Stop cleanly after advancing N floors (and write --save-out if provided)",
    )
    parser.add_argument("--print-config", action="store_true", help="Print resolved zero-Rust config and exit")
    return parser


def _print_config(env_cfg: dict[str, str], engine_cmd: list[str]) -> None:
    print("=" * 68)
    print("STS2 Zero-Rust Solver Configuration")
    print("=" * 68)
    print(f"Engine cmd:   {' '.join(engine_cmd)}")
    for key in sorted(env_cfg):
        print(f"  {key}={env_cfg[key]}")
    print("=" * 68)


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    env_cfg = build_zero_rust_env(
        engine_search=not args.no_engine_search,
        search_workers=args.search_workers,
        a3b_rollouts=args.a3b_rollouts,
        boss_rollouts=args.boss_rollouts,
        elite_rollouts=args.elite_rollouts,
        monster_rollouts=args.monster_rollouts,
        macro_weight=args.macro_weight,
        use_macro_jury=not args.no_macro_jury,
    )
    apply_zero_rust_env(env_cfg)

    from solver.eval_parallel import (
        HeadlessEngine,
        _engine_env,
        _play_seed,
        print_summary,
        resolve_engine_cmd,
        run_evaluation,
    )

    engine_cmd = resolve_engine_cmd()
    if args.print_config:
        _print_config(env_cfg, engine_cmd)
        return 0

    continue_save_abs: str | None = None
    save_out_abs: str | None = None
    if args.save_out:
        save_out_abs = os.path.abspath(args.save_out)
    if args.continue_save:
        if not os.path.isfile(args.continue_save):
            print(f"Error: --continue save file not found: {args.continue_save}", file=sys.stderr)
            return 2
        continue_save_abs = os.path.abspath(args.continue_save)
        if save_out_abs is not None:
            in_real = os.path.normcase(os.path.realpath(continue_save_abs))
            out_real = os.path.normcase(os.path.realpath(save_out_abs))
            if in_real == out_real and not args.allow_in_place:
                print(
                    "Error: Refusing to overwrite --continue save file in place.\n"
                    f"  --continue: {continue_save_abs}\n"
                    f"  --save-out: {save_out_abs}\n"
                    "Pass a different --save-out path (recommended) or pass --allow-in-place.",
                    file=sys.stderr,
                )
                return 2
        seed_list = [f"save:{os.path.basename(continue_save_abs)}"]
    elif args.seeds:
        seed_list = list(args.seeds)
    elif args.seed:
        seed_list = [args.seed]
    else:
        seed_list = [f"{args.seed_prefix}{args.start_index + i}" for i in range(max(1, args.runs))]

    # Multi-worker parallel evaluation when running a prefix batch with --workers > 1
    if args.workers > 1 and not args.seeds and not args.seed and not args.continue_save:
        summary = run_evaluation(
            runs=len(seed_list),
            workers=args.workers,
            character=args.character,
            mode=args.mode,
            ascension=args.ascension,
            seed_prefix=args.seed_prefix,
            start_index=args.start_index,
            timeout=args.timeout,
            max_steps=args.max_steps,
            act1=args.act1,
        )
        print_summary(summary)
        return 0

    from solver.agent import DefectBlitzSolver

    config: dict[str, Any] = {
        "character": args.character,
        "ascension": args.ascension,
        "mode": args.mode,
        "timeout": args.timeout,
        "max_steps": args.max_steps,
        "collect_loss_details": False,
        "fast_mode": False,
        "act1": args.act1,
        "engine_search": not args.no_engine_search,
        "save_path": continue_save_abs,
        "save_out": save_out_abs,
        "max_floors": args.max_floors,
    }

    solver = DefectBlitzSolver()
    engine = HeadlessEngine(cmd=engine_cmd, env=_engine_env(), default_timeout=args.timeout)
    wins = 0
    errors = 0
    total_es_calls = 0
    total_es_fallbacks = 0
    total_es_errors = 0
    total_es_timeouts = 0
    t_all = time.perf_counter()

    try:
        for i, seed in enumerate(seed_list, start=1):
            res = _play_seed(engine, solver, seed, config)
            won = bool(res.get("victory", False))
            err = res.get("error")
            if won:
                wins += 1
            if err:
                errors += 1
            es = res.get("engine_search_stats") or {}
            es_c = int(es.get("calls", 0) or 0)
            es_fb = int(es.get("fallbacks", 0) or 0)
            es_e = int(es.get("errors", 0) or 0)
            es_to = int(es.get("timeouts", 0) or 0)
            total_es_calls += es_c
            total_es_fallbacks += es_fb
            total_es_errors += es_e
            total_es_timeouts += es_to
            stopped_early = bool(res.get("stopped_early", False))
            status = "WIN " if won else ("STOP" if stopped_early else ("ERR " if err else "LOSS"))
            act = res.get("act")
            flr = res.get("floor")
            enc = res.get("encounter") or ""
            hp = res.get("hp")
            max_hp = res.get("max_hp")
            steps = res.get("steps", 0)
            dt = float(res.get("elapsed", 0.0))
            boss_entries = res.get("boss_entries") or []
            boss_str = ""
            if boss_entries:
                parts = [
                    f"A{b.get('act')}:{b.get('boss')}({b.get('hp')}/{b.get('max_hp')}hp,{len(b.get('potions') or [])}p)"
                    for b in boss_entries
                ]
                boss_str = " | bosses=[" + ", ".join(parts) + "]"
            es_str = f" | es={es_c}c/{es_fb}fb/{es_e}err/{es_to}to"
            extra = f" | err={err}" if err else ""
            save_out_res = res.get("save_out_result")
            if isinstance(save_out_res, dict):
                if save_out_res.get("success"):
                    extra += f" | saved={res.get('save_out')}"
                else:
                    extra += f" | save_out_err={save_out_res.get('message') or save_out_res}"
            print(
                f"[{i}/{len(seed_list)}] {seed}: {status} | Act {act} F{flr} ({enc}) "
                f"| HP {hp}/{max_hp} | {steps} steps | {dt:.1f}s{es_str}{boss_str}{extra}",
                flush=True,
            )
    finally:
        try:
            solver.close()
        except Exception:
            pass
        engine.close()

    total = len(seed_list)
    wr = (100.0 * wins / total) if total else 0.0
    print(
        f"Done: {wins}/{total} wins ({wr:.1f}%), {errors} errors | "
        f"engine_search_stats: calls={total_es_calls}, fallbacks={total_es_fallbacks}, "
        f"errors={total_es_errors}, timeouts={total_es_timeouts} | "
        f"wall={time.perf_counter() - t_all:.1f}s",
        flush=True,
    )
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
