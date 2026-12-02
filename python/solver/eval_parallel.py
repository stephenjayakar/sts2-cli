#!/usr/bin/env python3
"""Parallel evaluation harness for the Defect Blitz Ascension 5 solver.

Usage:
    python python/solver/eval_parallel.py --runs 40 --workers 10 --seed-prefix blitz_
"""

from __future__ import annotations

import argparse
import atexit
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
import re
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

SOLVER_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON_DIR = os.path.dirname(SOLVER_DIR)
REPO_ROOT = os.path.dirname(PYTHON_DIR)
PROJECT_PATH = os.path.join(REPO_ROOT, "src", "Sts2Headless", "Sts2Headless.csproj")
LIB_DIR = os.path.join(REPO_ROOT, "lib")
DEFAULT_RESULTS_FILE = os.path.join(REPO_ROOT, "results", "benchmark_history.jsonl")
DEFAULT_PER_SEED_DIR = os.path.join(REPO_ROOT, "results", "per_seed")


def wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return (low, high) 95% Wilson score confidence interval for wins/n."""
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _extract_focus(player: dict[str, Any]) -> int:
    for p in player.get("powers") or []:
        pid = str(p.get("id") or "").upper()
        pname = str(p.get("name") or "").upper()
        if pid == "POWER.FOCUS" or pid == "FOCUS" or pname == "FOCUS":
            try:
                return int(p.get("amount", 0) or 0)
            except (TypeError, ValueError):
                return 0
    return 0


def _capture_boss_entry(
    act: int | None,
    boss_name: str,
    state: dict[str, Any],
    last_player: dict[str, Any],
) -> dict[str, Any]:
    deck = last_player.get("deck") or []
    deck_names = [
        f"{c.get('name', '?')}{'+' if c.get('upgraded') else ''}" for c in deck
    ]
    potion_names = [str(p.get("name", "?")) for p in (last_player.get("potions") or [])]
    raw_slots = state.get("orb_slots")
    if raw_slots is None:
        raw_slots = last_player.get("orb_slots")
    try:
        orb_slots = int(raw_slots) if raw_slots is not None else len(state.get("orbs") or [])
    except (TypeError, ValueError):
        orb_slots = 0
    return {
        "act": act,
        "boss": boss_name,
        "hp": last_player.get("hp"),
        "max_hp": last_player.get("max_hp"),
        "potions": potion_names,
        "orb_slots": orb_slots,
        "focus": _extract_focus(last_player),
        "deck_size": last_player.get("deck_size", len(deck_names)),
        "deck": deck_names,
    }


def _ensure_python_dir_on_path() -> None:
    if PYTHON_DIR not in sys.path:
        sys.path.insert(0, PYTHON_DIR)


def _find_dotnet() -> str:
    for candidate in (
        os.path.expanduser("~/.dotnet-arm64/dotnet"),
        os.path.expanduser("~/.dotnet/dotnet"),
        "dotnet",
    ):
        try:
            res = subprocess.run([candidate, "--version"], capture_output=True, timeout=5)
            if res.returncode == 0:
                return candidate
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            continue
    return "dotnet"


def resolve_engine_cmd() -> list[str]:
    """Locate the fastest way to launch Sts2Headless without `dotnet run` build overhead."""
    exe_names = ("Sts2Headless.exe", "Sts2Headless") if os.name == "nt" else ("Sts2Headless",)
    bin_dirs = (
        os.path.join(REPO_ROOT, "src", "Sts2Headless", "bin", "Release", "net9.0"),
        os.path.join(REPO_ROOT, "src", "Sts2Headless", "bin", "Debug", "net9.0"),
    )

    for bin_dir in bin_dirs:
        for exe_name in exe_names:
            exe_path = os.path.join(bin_dir, exe_name)
            if os.path.isfile(exe_path) and (os.name == "nt" or os.access(exe_path, os.X_OK)):
                return [exe_path]

        dll_path = os.path.join(bin_dir, "Sts2Headless.dll")
        if os.path.isfile(dll_path):
            return [_find_dotnet(), "exec", dll_path]

    return [_find_dotnet(), "run", "--no-build", "--project", PROJECT_PATH]


def _engine_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("DOTNET_gcServer", "0")
    env.setdefault("DOTNET_GCHeapCount", "1")
    env.setdefault("COMPlus_gcServer", "0")
    if os.path.isdir(LIB_DIR):
        env.setdefault("STS2_GAME_DIR", LIB_DIR)
        env.setdefault("STS2_LIB", LIB_DIR)
    return env


class HeadlessEngine:
    """Persistent wrapper around a single Sts2Headless subprocess."""

    def __init__(self, cmd: list[str], env: dict[str, str], default_timeout: float = 30.0) -> None:
        self._cmd = cmd
        self._env = env
        self._default_timeout = default_timeout
        self._proc: subprocess.Popen[bytes] | None = None
        self._deadline: float | None = None
        self._timed_out: bool = False
        self._stop_watchdog: threading.Event | None = None
        self.starts: int = 0
        self.restarts: int = 0

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        self.close()
        self.starts += 1
        self._deadline = None
        self._timed_out = False
        proc = subprocess.Popen(
            self._cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=self._env,
        )
        stop_ev = threading.Event()

        def _watchdog() -> None:
            while not stop_ev.wait(0.5):
                dl = self._deadline
                if dl is not None and time.monotonic() > dl:
                    self._timed_out = True
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    return

        threading.Thread(target=_watchdog, daemon=True).start()
        self._proc = proc
        self._stop_watchdog = stop_ev

        ready = self.read_json(timeout=max(self._default_timeout, 30.0))
        if ready.get("type") != "ready":
            raise RuntimeError(f"Unexpected ready message: {ready!r}")

    def restart(self) -> None:
        self.restarts += 1
        self.close()
        self.start()

    def close(self) -> None:
        self._deadline = None
        stop_ev = self._stop_watchdog
        self._stop_watchdog = None
        if stop_ev is not None:
            stop_ev.set()
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None and proc.poll() is None:
                proc.stdin.write(b'{"cmd":"quit"}\n')
                proc.stdin.flush()
        except Exception:
            pass
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except Exception:
            pass

    def read_json(self, timeout: float | None = None) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise RuntimeError("Engine not started")
        wait_s = self._default_timeout if timeout is None else timeout
        self._timed_out = False
        self._deadline = time.monotonic() + wait_s
        try:
            stdout = proc.stdout
            while True:
                raw = stdout.readline()
                if not raw:
                    if self._timed_out:
                        raise TimeoutError(f"No simulator response within {wait_s:.1f}s")
                    raise EOFError("Simulator process closed stdout (EOF)")
                stripped = raw.lstrip()
                if stripped.startswith(b"{"):
                    return json.loads(stripped)
        finally:
            self._deadline = None

    def send(self, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise EOFError("Simulator process is not running")
        try:
            proc.stdin.write((json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8"))
            proc.stdin.flush()
        except OSError as exc:
            raise EOFError(f"Failed to write to simulator stdin: {exc}") from exc
        return self.read_json(timeout=timeout)
    def start_run(
        self,
        character: str,
        seed: str,
        ascension: int,
        game_mode: str,
        timeout: float | None = None,
        fast_mode: bool = False,
        act1: str | None = None,
    ) -> dict[str, Any]:
        """Start a new run on this persistent process, restarting if engine state cannot be reused."""
        cmd: dict[str, Any] = {
            "cmd": "start_run",
            "character": character,
            "seed": seed,
            "ascension": ascension,
            "game_mode": game_mode,
            "lang": "en",
        }
        if fast_mode:
            cmd["fast_mode"] = True
        if act1 and act1 != "random":
            cmd["act1"] = act1
        if not self.is_alive():
            self.start()

        try:
            resp = self.send(cmd, timeout=timeout)
            if resp.get("type") != "error":
                return resp
        except (EOFError, TimeoutError, OSError):
            pass

        # Engine either exited or rejected reuse (e.g. RunManager "State is already set").
        self.restart()
        return self.send(cmd, timeout=timeout)

    def load_save(
        self,
        save_path: str,
        lang: str = "en",
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Load an existing STS2 save file on this persistent process."""
        cmd: dict[str, Any] = {
            "cmd": "load_save",
            "path": str(save_path),
            "lang": lang,
        }
        if not self.is_alive():
            self.start()

        try:
            resp = self.send(cmd, timeout=timeout)
            if resp.get("type") != "error":
                return resp
            msg_low = str(resp.get("message") or "").lower()
            if "not found" in msg_low or "schema" in msg_low or "json" in msg_low:
                return resp
        except (EOFError, TimeoutError, OSError):
            pass

        self.restart()
        return self.send(cmd, timeout=timeout)

    def write_continue_save(
        self,
        path: str,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Write a native STS2 continue save to `path`."""
        cmd: dict[str, Any] = {
            "cmd": "write_continue_save",
            "path": str(path),
        }
        return self.send(cmd, timeout=timeout)


def _format_enemy_summary(enemies: list[dict[str, Any]]) -> str:
    if not enemies:
        return ""
    counts = Counter(str(e.get("name") or "Unknown") for e in enemies)
    parts = [f"{cnt}x {name}" if cnt > 1 else name for name, cnt in counts.items()]
    return ", ".join(parts)


def _extract_loss_detail(
    seed: str,
    act: int | None,
    floor: int | None,
    room_type: str,
    encounter: str,
    boss_name: str,
    last_player: dict[str, Any],
    last_combat: dict[str, Any] | None,
    last_decision: str,
    steps: int,
    error: str | None,
) -> dict[str, Any]:
    deck = last_player.get("deck") or []
    deck_names = [
        f"{c.get('name', '?')}{'+' if c.get('upgraded') else ''}" for c in deck
    ]
    relic_names = [str(r.get("name", "?")) for r in (last_player.get("relics") or [])]
    potion_names = [str(p.get("name", "?")) for p in (last_player.get("potions") or [])]

    detail: dict[str, Any] = {
        "seed": seed,
        "act": act,
        "floor": floor,
        "room_type": room_type,
        "encounter": encounter,
        "boss": boss_name,
        "steps": steps,
        "last_decision": last_decision,
        "error": error,
        "hp": last_player.get("hp"),
        "max_hp": last_player.get("max_hp"),
        "gold": last_player.get("gold"),
        "deck_size": last_player.get("deck_size", len(deck_names)),
        "deck": deck_names,
        "relics": relic_names,
        "potions": potion_names,
    }
    if last_combat is not None:
        detail["last_combat"] = {
            "round": last_combat.get("round"),
            "energy": last_combat.get("energy"),
            "enemies": [
                {
                    "name": e.get("name"),
                    "hp": e.get("hp"),
                    "max_hp": e.get("max_hp"),
                    "block": e.get("block"),
                    "intent": e.get("intent"),
                }
                for e in (last_combat.get("enemies") or [])
            ],
            "orbs": [
                {"type": o.get("type"), "passive": o.get("passive"), "evoke": o.get("evoke")}
                for o in (last_combat.get("orbs") or [])
            ],
            "hand": [c.get("name") for c in (last_combat.get("hand") or [])],
        }
    return detail

def _engine_search_enabled() -> bool:
    use_rust = os.environ.get("STS2_USE_RUST_MCTS", "0").strip().lower() in ("1", "true", "yes", "on")
    if use_rust:
        return False
    return os.environ.get("STS2_ENGINE_SEARCH", "0").strip().lower() in ("1", "true", "yes", "on")


def _should_refresh_checkpoint(decision: str, action: str) -> bool:
    """Return True when `save_state` before `(decision, action)` yields a clean pre-combat checkpoint."""
    if decision in ("map_select", "card_reward", "rest_site", "event_choice", "treasure", "bundle_select"):
        return True
    if decision == "shop" and action in ("leave_shop", "leave_room", "proceed"):
        return True
    return False


def _is_in_combat_select(state: dict[str, Any], ctx: dict[str, Any]) -> bool:
    if "in_combat" in state and state["in_combat"] is not None:
        return bool(state["in_combat"])
    if "in_combat" in ctx and ctx["in_combat"] is not None:
        return bool(ctx["in_combat"])
    room_type = str(ctx.get("room_type") or state.get("room_type") or "").lower()
    if room_type in ("monster", "elite", "boss", "combat") or "combat" in room_type:
        return True
    if state.get("combat") or state.get("enemies"):
        return True
    sel_ctx = str(state.get("select_context") or state.get("source") or "").lower()
    if sel_ctx in ("hand", "discard", "draw", "exhaust", "combat"):
        return True
    return False



def _play_seed(
    engine: HeadlessEngine,
    solver: Any,
    seed: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    solver.reset()

    character = config["character"]
    ascension = config["ascension"]
    game_mode = config["mode"]
    timeout = config["timeout"]
    max_steps = config["max_steps"]
    collect_loss_details = config["collect_loss_details"]

    last_act: int | None = None
    last_floor: int | None = None
    last_room_type = "Unknown"
    last_boss_name = ""
    act1_name: str | None = None
    last_player: dict[str, Any] = {}
    last_combat: dict[str, Any] | None = None
    last_encounter = ""
    last_decision = ""
    steps = 0
    boss_entries: list[dict[str, Any]] = []
    seen_boss_acts: set[tuple[int | None, str]] = set()
    track_engine_search = (
        bool(config.get("engine_search", False)) or _engine_search_enabled()
    ) and hasattr(solver, "set_engine_context")
    pending_ckpt_json: str | None = None
    pending_transitions: list[dict[str, Any]] = []
    in_combat = False
    active_combat_loc: tuple[Any, Any] | None = None
    active_combat_ckpt_json: str | None = None
    active_combat_transitions: list[dict[str, Any]] = []
    combat_history: list[dict[str, Any]] = []
    combat_potions_used = 0
    def _solver_es_stats() -> dict[str, Any] | None:
        if hasattr(solver, "get_engine_search_stats"):
            try:
                return solver.get_engine_search_stats()
            except Exception:
                return None
        return None

    try:
        save_path = config.get("save_path")
        save_out = config.get("save_out")
        max_floors_cfg = config.get("max_floors")
        max_floors = int(max_floors_cfg) if max_floors_cfg is not None else None
        start_floor: int | None = None

        if save_path:
            state = engine.load_save(
                save_path=str(save_path),
                lang=str(config.get("lang", "en")),
                timeout=timeout,
            )
            if track_engine_search and state.get("type") != "error":
                try:
                    pending_ckpt_json = Path(str(save_path)).read_text(encoding="utf-8")
                    pending_transitions = []
                except OSError:
                    pass
        else:
            state = engine.start_run(
                character=character,
                seed=seed,
                ascension=ascension,
                game_mode=game_mode,
                timeout=timeout,
                fast_mode=bool(config.get("fast_mode", False)),
                act1=config.get("act1"),
            )

        consecutive_errors = 0
        hard_stuck_key: Any = None
        hard_stuck_count = 0

        while steps < max_steps:
            steps += 1

            if state.get("type") == "error":
                msg = str(state.get("message") or "Simulator error")
                is_timeout = state.get("error_code") == "combat_turn_timeout"
                engine.close()
                elapsed = time.perf_counter() - t0
                res: dict[str, Any] = {
                    "seed": seed,
                    "victory": False,
                    "completed": False,
                    "timed_out": is_timeout,
                    "error": "combat_turn_timeout" if is_timeout else msg,
                    "steps": steps,
                    "elapsed": elapsed,
                    "act": last_act,
                    "floor": last_floor,
                    "room_type": last_room_type,
                    "encounter": last_encounter or last_boss_name,
                    "hp": last_player.get("hp"),
                    "max_hp": last_player.get("max_hp"),
                    "boss_entries": boss_entries,
                    "act1_name": act1_name,
                    "engine_search_stats": _solver_es_stats(),
                }
                if collect_loss_details:
                    res["loss_detail"] = _extract_loss_detail(
                        seed, last_act, last_floor, last_room_type,
                        res["encounter"], last_boss_name, last_player,
                        last_combat, last_decision, steps, res["error"],
                    )
                return res

            decision = str(state.get("decision") or "")
            last_decision = decision
            ctx = state.get("context") or {}
            if ctx.get("act") is not None:
                last_act = ctx.get("act")
            elif state.get("act") is not None:
                last_act = state.get("act")
            if act1_name is None and last_act == 1:
                raw_act_name = ctx.get("act_name") or state.get("act_name")
                if raw_act_name:
                    act1_name = str(raw_act_name)
            if ctx.get("floor") is not None:
                last_floor = ctx.get("floor")
            elif state.get("floor") is not None:
                last_floor = state.get("floor")
            if start_floor is None and last_floor is not None:
                start_floor = int(last_floor)
            if ctx.get("room_type"):
                last_room_type = str(ctx["room_type"])
            boss_obj = ctx.get("boss")
            if isinstance(boss_obj, dict) and boss_obj.get("name"):
                last_boss_name = str(boss_obj["name"])

            player = state.get("player")
            if isinstance(player, dict):
                if "deck" not in player and "deck" in last_player:
                    player_copy = dict(player)
                    player_copy["deck"] = last_player["deck"]
                    last_player = player_copy
                else:
                    last_player = player

            if decision == "combat_play":
                last_combat = state
                enemies = state.get("enemies") or []
                if enemies:
                    last_encounter = _format_enemy_summary(enemies)
                if last_room_type == "Boss":
                    bname = last_boss_name or last_encounter
                    bkey = (last_act, bname)
                    if bkey not in seen_boss_acts:
                        seen_boss_acts.add(bkey)
                        boss_entries.append(_capture_boss_entry(last_act, bname, state, last_player))

            in_combat_decision = False
            if track_engine_search:
                loc = (last_act, last_floor)
                in_combat_decision = (
                    decision == "combat_play"
                    or (decision == "card_select" and _is_in_combat_select(state, ctx))
                    or (
                        decision in ("card_reward", "bundle_select")
                        and (bool(state.get("in_combat")) or bool(ctx.get("in_combat")))
                    )
                )
                if in_combat and (
                    decision == "game_over"
                    or not in_combat_decision
                    or (
                        in_combat_decision
                        and active_combat_loc is not None
                        and loc != active_combat_loc
                    )
                ):
                    in_combat = False
                    active_combat_loc = None
                    active_combat_ckpt_json = None
                    active_combat_transitions = []
                    combat_history = []
                    combat_potions_used = 0
                    solver.set_engine_context(None, [], [], 0)

                if in_combat_decision and not in_combat:
                    in_combat = True
                    active_combat_loc = loc
                    active_combat_ckpt_json = pending_ckpt_json
                    active_combat_transitions = list(pending_transitions)
                    combat_history = []
                    combat_potions_used = 0

            if decision == "game_over":
                victory = bool(state.get("victory", False))
                final_act = state.get("act", last_act)
                final_floor = state.get("floor", last_floor)
                encounter_name = (
                    last_boss_name
                    if last_room_type == "Boss" and last_boss_name
                    else (last_encounter or last_boss_name)
                )
                elapsed = time.perf_counter() - t0
                res = {
                    "seed": seed,
                    "victory": victory,
                    "completed": True,
                    "timed_out": False,
                    "error": None,
                    "steps": steps,
                    "elapsed": elapsed,
                    "act": final_act,
                    "floor": final_floor,
                    "room_type": last_room_type,
                    "encounter": encounter_name,
                    "hp": last_player.get("hp"),
                    "max_hp": last_player.get("max_hp"),
                    "boss_entries": boss_entries,
                    "act1_name": act1_name,
                    "engine_search_stats": _solver_es_stats(),
                }
                if not victory and collect_loss_details:
                    res["loss_detail"] = _extract_loss_detail(
                        seed, final_act, final_floor, last_room_type,
                        encounter_name, last_boss_name, last_player,
                        last_combat, last_decision, steps, None,
                    )
                return res

            if (
                max_floors is not None
                and max_floors > 0
                and start_floor is not None
                and last_floor is not None
                and (int(last_floor) - start_floor) >= max_floors
                and not in_combat_decision
            ):
                save_out_result: dict[str, Any] | None = None
                if save_out:
                    save_out_result = engine.write_continue_save(str(save_out), timeout=timeout)
                elapsed = time.perf_counter() - t0
                res = {
                    "seed": seed,
                    "victory": False,
                    "completed": False,
                    "stopped_early": True,
                    "timed_out": False,
                    "error": None,
                    "steps": steps,
                    "elapsed": elapsed,
                    "act": last_act,
                    "floor": last_floor,
                    "room_type": last_room_type,
                    "encounter": last_encounter or last_boss_name,
                    "hp": last_player.get("hp"),
                    "max_hp": last_player.get("max_hp"),
                    "boss_entries": boss_entries,
                    "act1_name": act1_name,
                    "engine_search_stats": _solver_es_stats(),
                    "save_out": str(save_out) if save_out else None,
                    "save_out_result": save_out_result,
                }
                return res

            # Outer hard-stuck protection so a broken simulator state never hangs until max_steps.
            outer_key = (
                decision,
                last_act,
                last_floor,
                state.get("round"),
                state.get("energy"),
                last_player.get("hp"),
                last_player.get("deck_size"),
                len(state.get("hand") or []),
                sum(int(e.get("hp", 0) or 0) for e in (state.get("enemies") or [])),
                state.get("blitz_choices_remaining"),
            )
            if outer_key == hard_stuck_key:
                hard_stuck_count += 1
                if hard_stuck_count > 25:
                    engine.close()
                    elapsed = time.perf_counter() - t0
                    res = {
                        "seed": seed,
                        "victory": False,
                        "completed": False,
                        "timed_out": False,
                        "error": f"stuck:{decision}",
                        "steps": steps,
                        "elapsed": elapsed,
                        "act": last_act,
                        "floor": last_floor,
                        "room_type": last_room_type,
                        "encounter": last_encounter or last_boss_name,
                        "hp": last_player.get("hp"),
                        "max_hp": last_player.get("max_hp"),
                        "boss_entries": boss_entries,
                        "act1_name": act1_name,
                        "engine_search_stats": _solver_es_stats(),
                    }
                    if collect_loss_details:
                        res["loss_detail"] = _extract_loss_detail(
                            seed, last_act, last_floor, last_room_type,
                            res["encounter"], last_boss_name, last_player,
                            last_combat, last_decision, steps, res["error"],
                        )
                    return res
            else:
                hard_stuck_key = outer_key
                hard_stuck_count = 0

            if track_engine_search and in_combat and decision == "combat_play":
                solver.set_engine_context(
                    active_combat_ckpt_json,
                    active_combat_transitions,
                    combat_history,
                    combat_potions_used,
                )

            action, action_args = solver.decide(state)

            fresh_ckpt_json: str | None = None
            if track_engine_search and not in_combat_decision:
                if _should_refresh_checkpoint(decision, action):
                    save_resp = engine.send({"cmd": "save_state"}, timeout=timeout)
                    if save_resp.get("ok") and save_resp.get("state_json"):
                        fresh_ckpt_json = str(save_resp["state_json"])

            cmd_payload: dict[str, Any] = {"cmd": "action", "action": action}
            if action_args:
                cmd_payload["args"] = action_args
            if action == "end_turn":
                resp = engine.send(cmd_payload, timeout=timeout)
                retries = 0
                while (
                    resp.get("type") == "error"
                    and resp.get("error_code") != "combat_turn_timeout"
                    and retries < 5
                ):
                    retries += 1
                    time.sleep(0.15)
                    resp = engine.send(cmd_payload, timeout=timeout)
            else:
                resp = engine.send(cmd_payload, timeout=timeout)

            if resp.get("type") == "error":
                if resp.get("error_code") == "combat_turn_timeout":
                    state = resp
                    continue
                consecutive_errors += 1
                if consecutive_errors <= 5:
                    # Keep previous state so solver's tried_shop_indices or stuck guard recovers.
                    continue
                state = resp
                continue

            consecutive_errors = 0
            if track_engine_search:
                action_rec = {"action": action, "args": dict(action_args or {})}
                if in_combat_decision:
                    combat_history.append(action_rec)
                    if action == "use_potion":
                        combat_potions_used += 1
                else:
                    if fresh_ckpt_json is not None:
                        pending_ckpt_json = fresh_ckpt_json
                        pending_transitions = [action_rec]
                    else:
                        pending_transitions.append(action_rec)
            state = resp

        engine.close()
        elapsed = time.perf_counter() - t0
        res = {
            "seed": seed,
            "victory": False,
            "completed": False,
            "timed_out": True,
            "error": "max_steps",
            "steps": steps,
            "elapsed": elapsed,
            "act": last_act,
            "floor": last_floor,
            "room_type": last_room_type,
            "encounter": last_encounter or last_boss_name,
            "hp": last_player.get("hp"),
            "max_hp": last_player.get("max_hp"),
            "boss_entries": boss_entries,
            "act1_name": act1_name,
            "engine_search_stats": _solver_es_stats(),
        }
        if collect_loss_details:
            res["loss_detail"] = _extract_loss_detail(
                seed, last_act, last_floor, last_room_type,
                res["encounter"], last_boss_name, last_player,
                last_combat, last_decision, steps, res["error"],
            )
        return res

    except TimeoutError as exc:
        engine.close()
        elapsed = time.perf_counter() - t0
        res = {
            "seed": seed,
            "victory": False,
            "completed": False,
            "timed_out": True,
            "error": f"timeout: {exc}",
            "steps": steps,
            "elapsed": elapsed,
            "act": last_act,
            "floor": last_floor,
            "room_type": last_room_type,
            "encounter": last_encounter or last_boss_name,
            "hp": last_player.get("hp"),
            "max_hp": last_player.get("max_hp"),
            "boss_entries": boss_entries,
            "act1_name": act1_name,
            "engine_search_stats": _solver_es_stats(),
        }
        if collect_loss_details:
            res["loss_detail"] = _extract_loss_detail(
                seed, last_act, last_floor, last_room_type,
                res["encounter"], last_boss_name, last_player,
                last_combat, last_decision, steps, res["error"],
            )
        return res
    except Exception as exc:
        engine.close()
        elapsed = time.perf_counter() - t0
        res = {
            "seed": seed,
            "victory": False,
            "completed": False,
            "timed_out": False,
            "error": f"{type(exc).__name__}: {exc}",
            "steps": steps,
            "elapsed": elapsed,
            "act": last_act,
            "floor": last_floor,
            "room_type": last_room_type,
            "encounter": last_encounter or last_boss_name,
            "hp": last_player.get("hp"),
            "max_hp": last_player.get("max_hp"),
            "boss_entries": boss_entries,
            "act1_name": act1_name,
            "engine_search_stats": _solver_es_stats(),
        }
        if collect_loss_details:
            res["loss_detail"] = _extract_loss_detail(
                seed, last_act, last_floor, last_room_type,
                res["encounter"], last_boss_name, last_player,
                last_combat, last_decision, steps, res["error"],
            )
        return res


_WORKER_ENGINE: HeadlessEngine | None = None
_WORKER_SOLVER: Any = None
_WORKER_CONFIG: dict[str, Any] | None = None


def _close_worker_engine() -> None:
    global _WORKER_ENGINE, _WORKER_SOLVER
    if _WORKER_SOLVER is not None:
        try:
            if hasattr(_WORKER_SOLVER, "close"):
                _WORKER_SOLVER.close()
        except Exception:
            pass
        _WORKER_SOLVER = None
    if _WORKER_ENGINE is not None:
        _WORKER_ENGINE.close()
        _WORKER_ENGINE = None


def _build_worker_solver() -> Any:
    """Build worker DefectBlitzSolver, opting into EntityCombatPPONetV2 when STS2_USE_ENTITY_V2=1."""
    from solver.agent import DefectBlitzSolver

    if os.environ.get("STS2_USE_ENTITY_V2", "0").strip().lower() in ("1", "true", "yes", "on"):
        import torch
        from solver.train_entity_v2 import (
            DEFAULT_V2_CHECKPOINT_PATH,
            EntityV2CombatPolicy,
            load_entity_v2_checkpoint,
        )

        try:
            torch.set_num_threads(1)
        except Exception:
            pass
        ckpt_path = os.environ.get("STS2_ENTITY_V2_PATH", "").strip() or DEFAULT_V2_CHECKPOINT_PATH
        model, _ = load_entity_v2_checkpoint(ckpt_path, device="cpu", eval_mode=True)
        policy = EntityV2CombatPolicy(model, deterministic=True, device="cpu")
        return DefectBlitzSolver(combat_fn=policy)
    return DefectBlitzSolver()

def _init_worker(config: dict[str, Any]) -> None:
    """Initialize one persistent Sts2Headless process and solver per pool worker."""
    global _WORKER_ENGINE, _WORKER_SOLVER, _WORKER_CONFIG
    _ensure_python_dir_on_path()
    _WORKER_CONFIG = config
    _WORKER_SOLVER = _build_worker_solver()
    _WORKER_ENGINE = HeadlessEngine(
        cmd=config["engine_cmd"],
        env=_engine_env(),
        default_timeout=config["timeout"],
    )
    atexit.register(_close_worker_engine)


def _play_seed_in_worker(seed: str) -> tuple[dict[str, Any], int]:
    assert _WORKER_ENGINE is not None and _WORKER_SOLVER is not None and _WORKER_CONFIG is not None
    prev_starts = _WORKER_ENGINE.starts
    res = _play_seed(_WORKER_ENGINE, _WORKER_SOLVER, seed, _WORKER_CONFIG)
    delta_starts = _WORKER_ENGINE.starts - prev_starts
    restarts_delta = max(0, delta_starts - (1 if prev_starts == 0 else 0))
    return res, restarts_delta


def _run_worker_batch(
    seeds: list[str],
    config: dict[str, Any],
    on_result: Any = None,
) -> tuple[list[dict[str, Any]], int]:
    """Worker entrypoint: runs a batch of seeds on one persistent Sts2Headless process."""
    _ensure_python_dir_on_path()
    cmd = config["engine_cmd"]
    env = _engine_env()
    solver = _build_worker_solver()
    engine = HeadlessEngine(cmd=cmd, env=env, default_timeout=config["timeout"])
    results: list[dict[str, Any]] = []
    try:
        for seed in seeds:
            res = _play_seed(engine, solver, seed, config)
            results.append(res)
            if on_result is not None:
                on_result(res)
    finally:
        try:
            if hasattr(solver, "close"):
                solver.close()
        except Exception:
            pass
        engine.close()
    worker_restarts = max(0, engine.starts - 1) if seeds else 0
    return results, worker_restarts


def _resolve_per_seed_path(
    per_seed_file: str | None = None,
    label: str | None = None,
) -> str:
    if per_seed_file:
        return os.path.abspath(per_seed_file)
    if label:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", label).strip("_")
    else:
        safe = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return os.path.abspath(os.path.join(DEFAULT_PER_SEED_DIR, f"{safe}.jsonl"))


def _result_to_per_seed_record(r: dict[str, Any], ascension: int) -> dict[str, Any]:
    win = bool(r.get("victory", False))
    return {
        "seed": r.get("seed"),
        "win": win,
        "completed": bool(r.get("completed", False)),
        "timed_out": bool(r.get("timed_out", False)),
        "error": r.get("error"),
        "ascension": ascension,
        "act": r.get("act"),
        "floor": r.get("floor"),
        "death_act": None if win else r.get("act"),
        "death_floor": None if win else r.get("floor"),
        "death_room": None if win else r.get("room_type"),
        "death_encounter": None if win else r.get("encounter"),
        "boss_entries": r.get("boss_entries") or [],
        "act1_name": r.get("act1_name"),
        "engine_search_stats": r.get("engine_search_stats"),
    }


def _per_seed_record_to_result(rec: dict[str, Any]) -> dict[str, Any]:
    win = bool(rec.get("win", rec.get("victory", False)))
    err = rec.get("error")
    completed = bool(rec.get("completed", err is None))
    if "timed_out" in rec:
        timed_out = bool(rec["timed_out"])
    else:
        err_s = str(err or "")
        timed_out = err_s == "max_steps" or err_s.startswith("timeout:")
    act = rec.get("act")
    if act is None:
        act = rec.get("death_act")
    floor = rec.get("floor")
    if floor is None:
        floor = rec.get("death_floor")
    return {
        "seed": rec.get("seed"),
        "victory": win,
        "completed": completed,
        "timed_out": timed_out,
        "error": err,
        "steps": rec.get("steps", 0),
        "elapsed": rec.get("elapsed", 0.0),
        "act": act,
        "floor": floor,
        "room_type": rec.get("death_room") or rec.get("room_type") or "Unknown",
        "encounter": rec.get("death_encounter") or rec.get("encounter") or "",
        "boss_entries": rec.get("boss_entries") or [],
        "act1_name": rec.get("act1_name"),
        "engine_search_stats": rec.get("engine_search_stats"),
        "resumed": True,
    }


def _prepare_resumed_per_seed_file(
    path: str,
    valid_seeds: set[str],
) -> dict[str, dict[str, Any]]:
    """Load valid JSONL records from `path` for `valid_seeds`, sanitizing partial/duplicate lines."""
    loaded_for_run: dict[str, dict[str, Any]] = {}
    preserved_lines: list[str] = []
    seen_seeds_in_file: dict[str, int] = {}
    needs_rewrite = False

    with open(path, "rb") as fh:
        raw_bytes = fh.read()

    if raw_bytes and not raw_bytes.endswith(b"\n"):
        needs_rewrite = True

    for raw_line in raw_bytes.splitlines():
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            needs_rewrite = True
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            needs_rewrite = True
            continue
        if not isinstance(obj, dict):
            needs_rewrite = True
            continue
        seed = obj.get("seed")
        if not isinstance(seed, str) or not seed:
            needs_rewrite = True
            continue
        if seed in seen_seeds_in_file:
            preserved_lines[seen_seeds_in_file[seed]] = line
            needs_rewrite = True
        else:
            seen_seeds_in_file[seed] = len(preserved_lines)
            preserved_lines.append(line)
        if seed in valid_seeds:
            loaded_for_run[seed] = _per_seed_record_to_result(obj)

    if needs_rewrite:
        tmp_path = f"{path}.tmp.{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            for clean_line in preserved_lines:
                fh.write(clean_line + "\n")
        os.replace(tmp_path, path)

    return loaded_for_run


def run_evaluation(
    runs: int = 40,
    workers: int | None = None,
    seed_prefix: str = "blitz_a5_",
    ascension: int = 5,
    character: str = "Defect",
    mode: str = "Blitz",
    timeout: float = 30.0,
    max_steps: int = 2500,
    dump_losses: int = 0,
    losses_file: str = "losses_summary.json",
    fast_mode: bool = False,
    act1: str = "random",
    label: str | None = None,
    save_results: bool = True,
    results_file: str = DEFAULT_RESULTS_FILE,
    per_seed_file: str | None = None,
    resume_per_seed: bool = True,
) -> dict[str, Any]:
    """Run `runs` seeds in parallel across `workers` processes and return aggregate results."""
    if runs <= 0:
        raise ValueError(f"runs must be positive, got {runs}")

    default_workers = min(16, os.cpu_count() or 4)
    num_workers = max(1, min(workers if workers is not None else default_workers, runs))
    engine_cmd = resolve_engine_cmd()

    seeds = [f"{seed_prefix}{i}" for i in range(runs)]
    seed_set = set(seeds)

    config = {
        "character": character,
        "ascension": ascension,
        "mode": mode,
        "timeout": timeout,
        "max_steps": max_steps,
        "engine_cmd": engine_cmd,
        "collect_loss_details": dump_losses > 0,
        "fast_mode": fast_mode,
        "act1": act1,
    }
    should_write_per_seed = (per_seed_file is not None) or save_results
    ps_path: str | None = None
    loaded_by_seed: dict[str, dict[str, Any]] = {}
    open_mode = "w"

    if should_write_per_seed:
        ps_path = _resolve_per_seed_path(per_seed_file=per_seed_file, label=label)
        parent = os.path.dirname(ps_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        if per_seed_file is not None and resume_per_seed and os.path.isfile(ps_path):
            loaded_by_seed = _prepare_resumed_per_seed_file(ps_path, seed_set)
            open_mode = "a"

    remaining_seeds = [s for s in seeds if s not in loaded_by_seed]
    resumed_count = len(loaded_by_seed)
    if resumed_count > 0 and ps_path is not None:
        print(
            f"[Resume] Loaded {resumed_count}/{runs} completed seeds from {ps_path}; "
            f"running {len(remaining_seeds)} remaining seeds...",
            flush=True,
        )

    t_start = time.perf_counter()
    all_results: list[dict[str, Any]] = list(loaded_by_seed.values())
    total_restarts = 0

    ps_fh = open(ps_path, open_mode, encoding="utf-8") if ps_path is not None else None
    try:
        def _stream_per_seed(res: dict[str, Any]) -> None:
            if ps_fh is not None:
                rec = _result_to_per_seed_record(res, ascension=ascension)
                ps_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ps_fh.flush()

        if remaining_seeds:
            eff_workers = max(1, min(num_workers, len(remaining_seeds)))
            if eff_workers == 1:
                batch_res, batch_restarts = _run_worker_batch(
                    remaining_seeds, config, on_result=_stream_per_seed
                )
                all_results.extend(batch_res)
                total_restarts += batch_restarts
            else:
                with ProcessPoolExecutor(
                    max_workers=eff_workers,
                    initializer=_init_worker,
                    initargs=(config,),
                ) as executor:
                    futures = [executor.submit(_play_seed_in_worker, seed) for seed in remaining_seeds]
                    for fut in as_completed(futures):
                        res, restarts_delta = fut.result()
                        all_results.append(res)
                        total_restarts += restarts_delta
                        _stream_per_seed(res)
    finally:
        if ps_fh is not None:
            ps_fh.close()

    wall_time = time.perf_counter() - t_start

    # Restore deterministic seed order
    seed_order = {s: idx for idx, s in enumerate(seeds)}
    all_results.sort(key=lambda r: seed_order.get(r["seed"], runs))
    wins = sum(1 for r in all_results if r.get("victory"))
    completed = sum(1 for r in all_results if r.get("completed"))
    timeouts = sum(1 for r in all_results if r.get("timed_out"))
    errors = sum(1 for r in all_results if not r.get("completed"))
    defeats = [r for r in all_results if r.get("completed") and not r.get("victory")]

    acts = [r["act"] for r in all_results if isinstance(r.get("act"), (int, float))]
    floors = [r["floor"] for r in all_results if isinstance(r.get("floor"), (int, float))]
    avg_act = (sum(acts) / len(acts)) if acts else 0.0
    avg_floor = (sum(floors) / len(floors)) if floors else 0.0
    runs_per_sec = (len(remaining_seeds) / wall_time) if (remaining_seeds and wall_time > 0) else 0.0

    loss_buckets: Counter[tuple[Any, Any, str]] = Counter()
    bucket_encounters: dict[tuple[Any, Any, str], Counter[str]] = {}
    for r in defeats:
        key = (r.get("act"), r.get("floor"), str(r.get("room_type") or "Unknown"))
        loss_buckets[key] += 1
        enc = str(r.get("encounter") or "")
        if enc:
            bucket_encounters.setdefault(key, Counter())[enc] += 1

    es_calls = sum(int((r.get("engine_search_stats") or {}).get("calls", 0) or 0) for r in all_results)
    es_fallbacks = sum(int((r.get("engine_search_stats") or {}).get("fallbacks", 0) or 0) for r in all_results)
    es_errors = sum(int((r.get("engine_search_stats") or {}).get("errors", 0) or 0) for r in all_results)
    es_timeouts = sum(int((r.get("engine_search_stats") or {}).get("timeouts", 0) or 0) for r in all_results)
    summary = {
        "runs": runs,
        "workers": num_workers,
        "character": character,
        "mode": mode,
        "ascension": ascension,
        "seed_prefix": seed_prefix,
        "engine_cmd": engine_cmd,
        "wins": wins,
        "completed": completed,
        "defeats": len(defeats),
        "errors": errors,
        "timeouts": timeouts,
        "restarts": total_restarts,
        "fast_mode": fast_mode,
        "act1": act1,
        "win_rate": (wins / runs) if runs else 0.0,
        "win_rate_ci_low": wilson_ci(wins, runs)[0],
        "win_rate_ci_high": wilson_ci(wins, runs)[1],
        "avg_act": avg_act,
        "avg_floor": avg_floor,
        "wall_time": wall_time,
        "runs_per_sec": runs_per_sec,
        "resumed_seeds": resumed_count,
        "loss_breakdown": [
            {
                "act": act,
                "floor": floor,
                "room_type": room_type,
                "count": count,
                "encounters": dict(bucket_encounters.get((act, floor, room_type), {})),
            }
            for (act, floor, room_type), count in sorted(
                loss_buckets.items(),
                key=lambda kv: (-kv[1], kv[0][0] or 0, kv[0][1] or 0),
            )
        ],
        "engine_search_stats": {
            "calls": es_calls,
            "fallbacks": es_fallbacks,
            "errors": es_errors,
            "timeouts": es_timeouts,
        },
        "results": all_results,
    }

    if dump_losses > 0:
        loss_entries = [
            r.get("loss_detail")
            for r in all_results
            if not r.get("victory") and r.get("loss_detail") is not None
        ][:dump_losses]
        payload = {
            "config": {
                "runs": runs,
                "character": character,
                "mode": mode,
                "ascension": ascension,
                "seed_prefix": seed_prefix,
            },
            "stats": {
                "wins": wins,
                "completed": completed,
                "defeats": len(defeats),
                "errors": errors,
                "timeouts": timeouts,
                "win_rate": summary["win_rate"],
                "avg_act": avg_act,
                "avg_floor": avg_floor,
            },
            "losses": loss_entries,
        }
        with open(losses_file, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        summary["losses_file"] = os.path.abspath(losses_file)
        summary["losses_dumped"] = len(loss_entries)

    if save_results:
        saved_path = append_benchmark_result(
            summary,
            results_file=results_file,
            label=label,
        )
        summary["results_file"] = saved_path
        summary["label"] = label
    if ps_path is not None:
        summary["per_seed_file"] = ps_path
    return summary


def append_benchmark_result(
    summary: dict[str, Any],
    results_file: str = DEFAULT_RESULTS_FILE,
    label: str | None = None,
) -> str:
    """Append a structured benchmark record to the JSONL history ledger."""
    out_path = os.path.abspath(results_file)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    resolved_label = label or (
        f"{summary['character']}_{summary['mode']}_A{summary['ascension']}_"
        f"{summary['seed_prefix']}{summary['runs']}"
    )
    record = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label": resolved_label,
        "character": summary["character"],
        "mode": summary["mode"],
        "ascension": summary["ascension"],
        "seed_prefix": summary["seed_prefix"],
        "runs": summary["runs"],
        "wins": summary["wins"],
        "win_rate": round(float(summary["win_rate"]), 6),
        "avg_act": round(float(summary["avg_act"]), 4),
        "avg_floor": round(float(summary["avg_floor"]), 4),
        "errors": summary["errors"],
        "runs_per_sec": round(float(summary["runs_per_sec"]), 4),
        "loss_breakdown": summary.get("loss_breakdown") or [],
    }
    with open(out_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    return out_path


def write_per_seed_results(
    all_results: list[dict[str, Any]],
    ascension: int,
    per_seed_file: str | None = None,
    label: str | None = None,
) -> str:
    """Write one JSON object per seed to a JSONL file."""
    out_path = _resolve_per_seed_path(per_seed_file=per_seed_file, label=label)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in all_results:
            rec = _result_to_per_seed_record(r, ascension=ascension)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
    return out_path


def print_summary(summary: dict[str, Any]) -> None:
    """Print a compact, readable evaluation report."""
    runs = summary["runs"]
    wins = summary["wins"]
    errors = summary["errors"]
    timeouts = summary["timeouts"]
    win_pct = 100.0 * summary["win_rate"]

    print("=" * 64)
    print(
        f"STS2 Parallel Eval | {summary['character']} {summary['mode']} A{summary['ascension']} "
        f"| {runs} runs x {summary['workers']} workers | prefix={summary['seed_prefix']!r}"
    )
    print("=" * 64)
    ci_lo = 100.0 * summary.get("win_rate_ci_low", wilson_ci(wins, runs)[0])
    ci_hi = 100.0 * summary.get("win_rate_ci_high", wilson_ci(wins, runs)[1])
    print(f"Win rate:        {wins} / {runs} ({win_pct:.1f}%, 95% CI [{ci_lo:.1f}%, {ci_hi:.1f}%])")
    print(f"Completed:       {summary['completed']} / {runs}  (defeats={summary['defeats']})")
    print(f"Errors/crashes:  {errors}  (timeouts={timeouts}, restarts={summary.get('restarts', 0)})")
    print(f"Avg Act/Floor:   Act {summary['avg_act']:.2f}, Floor {summary['avg_floor']:.2f}")
    print(f"Wall-clock:      {summary['wall_time']:.2f}s ({summary['runs_per_sec']:.2f} runs/sec)")
    es_tot = summary.get("engine_search_stats") or {}
    if any(int(es_tot.get(k, 0) or 0) > 0 for k in ("calls", "fallbacks", "errors", "timeouts")):
        print(
            f"Engine search:   calls={es_tot.get('calls', 0)}, "
            f"fallbacks={es_tot.get('fallbacks', 0)}, "
            f"errors={es_tot.get('errors', 0)}, "
            f"timeouts={es_tot.get('timeouts', 0)}"
        )
    loss_breakdown = summary.get("loss_breakdown") or []
    if loss_breakdown:
        print("\nLoss breakdown:")
        for item in loss_breakdown:
            act_s = item["act"] if item["act"] is not None else "?"
            floor_s = item["floor"] if item["floor"] is not None else "?"
            room_s = item["room_type"]
            count = item["count"]
            encs = item.get("encounters") or {}
            enc_str = ""
            if encs:
                top_encs = sorted(encs.items(), key=lambda kv: -kv[1])[:3]
                enc_str = "  [" + ", ".join(f"{name} x{n}" if n > 1 else name for name, n in top_encs) + "]"
            print(f"  Act {act_s} Floor {floor_s} ({room_s}): {count}{enc_str}")

    if errors > 0:
        err_counts = Counter(
            str(r.get("error") or "unknown")
            for r in summary["results"]
            if not r.get("completed")
        )
        print("\nError breakdown:")
        for err_msg, cnt in err_counts.most_common(10):
            print(f"  {cnt}x {err_msg}")

    if summary.get("losses_file"):
        print(f"\nSaved {summary.get('losses_dumped', 0)} loss summaries to: {summary['losses_file']}")
    if summary.get("results_file"):
        print(f"Appended benchmark record to: {summary['results_file']}")
    if summary.get("per_seed_file"):
        print(f"Wrote per-seed outcomes to:   {summary['per_seed_file']}")
    print("=" * 64)


def build_arg_parser() -> argparse.ArgumentParser:
    default_workers = min(16, os.cpu_count() or 4)
    parser = argparse.ArgumentParser(
        description="Run STS2 Defect Blitz solver in parallel across seeds."
    )
    parser.add_argument("--runs", type=int, default=40, help="Number of runs (default: 40)")
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help=f"Worker processes (default: {default_workers})",
    )
    parser.add_argument(
        "--seed-prefix",
        type=str,
        default="blitz_a5_",
        help="Seed prefix (default: blitz_a5_)",
    )
    parser.add_argument("--ascension", type=int, default=5, help="Ascension level (default: 5)")
    parser.add_argument("--character", type=str, default="Defect", help="Character (default: Defect)")
    parser.add_argument("--mode", type=str, default="Blitz", help="Game mode (default: Blitz)")
    parser.add_argument(
        "--dump-losses",
        type=int,
        default=0,
        metavar="K",
        help="Save summary of up to K losses to JSON file (default: 0 = disabled)",
    )
    parser.add_argument(
        "--losses-file",
        type=str,
        default="losses_summary.json",
        help="Output JSON path when --dump-losses > 0 (default: losses_summary.json)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-response timeout in seconds (default: 30.0)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=2500,
        help="Maximum decision steps per run (default: 2500)",
    )
    parser.add_argument(
        "--fast-mode",
        action="store_true",
        default=False,
        help="Enable engine fast_mode (omits player.deck during combat_play)",
    )
    parser.add_argument(
        "--act1",
        type=str,
        choices=["random", "overgrowth", "underdocks"],
        default="random",
        help="Act 1 selection: random (default), overgrowth, or underdocks",
    )
    parser.add_argument(
        "--label",
        type=str,
        default=None,
        help="Optional label for the benchmark_history.jsonl record",
    )
    parser.add_argument(
        "--save-results",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Append evaluation record to results/benchmark_history.jsonl (default: enabled)",
    )
    parser.add_argument(
        "--results-file",
        type=str,
        default=DEFAULT_RESULTS_FILE,
        help=f"JSONL history ledger path (default: {DEFAULT_RESULTS_FILE})",
    )
    parser.add_argument(
        "--per-seed-file",
        type=str,
        default=None,
        help="Optional path for per-seed JSONL log (default: results/per_seed/<label_or_ts>.jsonl)",
    )
    parser.add_argument(
        "--resume-per-seed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from existing --per-seed-file by skipping already-recorded seeds (default: enabled; --no-resume-per-seed to overwrite)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.runs <= 0:
        parser.error(f"--runs must be positive, got {args.runs}")
    if args.workers <= 0:
        parser.error(f"--workers must be positive, got {args.workers}")

    summary = run_evaluation(
        runs=args.runs,
        workers=args.workers,
        seed_prefix=args.seed_prefix,
        ascension=args.ascension,
        character=args.character,
        mode=args.mode,
        timeout=args.timeout,
        max_steps=args.max_steps,
        dump_losses=args.dump_losses,
        losses_file=args.losses_file,
        fast_mode=args.fast_mode,
        act1=args.act1,
        label=args.label,
        results_file=args.results_file,
        per_seed_file=args.per_seed_file,
        resume_per_seed=args.resume_per_seed,
    )
    print_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
