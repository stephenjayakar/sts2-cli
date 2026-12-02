"""Defect Blitz Ascension 5 solver agent dispatcher."""

from __future__ import annotations

import os
import sys
from typing import Any, Callable


def _use_rust_mcts_enabled() -> bool:
    return os.environ.get("STS2_USE_RUST_MCTS", "0").strip().lower() in ("1", "true", "yes", "on")

def _use_engine_search_enabled() -> bool:
    return os.environ.get("STS2_ENGINE_SEARCH", "0").strip().lower() in ("1", "true", "yes", "on")



def _load_rust_mcts_fns() -> tuple[Callable[..., Any], Callable[[dict], list[dict[str, Any]]]]:
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    rust_py_dir = os.path.join(repo_root, "rust_sim", "python")
    if rust_py_dir not in sys.path:
        sys.path.insert(0, rust_py_dir)
    from sts2_sim import choose_combat_action_rust, get_unmodeled_potions

    return choose_combat_action_rust, get_unmodeled_potions
class DefectBlitzSolver:
    """Dispatches STS2 headless decisions to combat and macro solver modules."""

    def __init__(
        self,
        card_info_fn: Callable[[dict], dict] | None = None,
        combat_fn: Callable[[dict, Callable[[dict], dict] | None], tuple[str, dict]] | None = None,
        card_reward_fn: Callable[[dict, Callable[[dict], dict]], int | None] | None = None,
        card_select_fn: Callable[[dict, Callable[[dict], dict]], list[int]] | None = None,
        blitz_shop_fn: Callable[[dict, Callable[[dict], dict], set[int]], tuple[str, dict]] | None = None,
        rest_site_fn: Callable[[dict, Callable[[dict], dict]], int] | None = None,
        event_option_fn: Callable[[dict, Callable[[dict], dict]], int] | None = None,
        max_repeats: int = 3,
        engine_search_pool: Any | None = None,
    ) -> None:
        if card_info_fn is None:
            from solver.knowledge import get_card_info

            card_info_fn = get_card_info
        self._use_rust_mcts: bool = False
        self._rust_mcts_fn: Callable[..., Any] | None = None
        self._unmodeled_potions_fn: Callable[[dict], list[dict[str, Any]]] | None = None
        self._use_engine_search: bool = False
        self._engine_search_pool: Any | None = engine_search_pool
        self._owns_engine_search_pool: bool = False
        if combat_fn is None:
            from solver.combat import choose_combat_action

            combat_fn = choose_combat_action
            if _use_rust_mcts_enabled():
                self._rust_mcts_fn, self._unmodeled_potions_fn = _load_rust_mcts_fns()
                self._use_rust_mcts = True
            elif engine_search_pool is not None or _use_engine_search_enabled():
                self._use_engine_search = True
        elif engine_search_pool is not None and not _use_rust_mcts_enabled():
            self._use_engine_search = True
        if any(
            fn is None
            for fn in (card_reward_fn, card_select_fn, blitz_shop_fn, rest_site_fn, event_option_fn)
        ):
            from solver.macro import (
                choose_blitz_shop,
                choose_card_reward,
                choose_card_select,
                choose_event_option,
                choose_rest_site,
            )

            card_reward_fn = card_reward_fn or choose_card_reward
            card_select_fn = card_select_fn or choose_card_select
            blitz_shop_fn = blitz_shop_fn or choose_blitz_shop
            rest_site_fn = rest_site_fn or choose_rest_site
            event_option_fn = event_option_fn or choose_event_option

        self._card_info_fn = card_info_fn
        self._combat_fn = combat_fn
        self._card_reward_fn = card_reward_fn
        self._card_select_fn = card_select_fn
        self._blitz_shop_fn = blitz_shop_fn
        self._rest_site_fn = rest_site_fn
        self._event_option_fn = event_option_fn
        self._max_repeats = max(1, int(max_repeats))

        self._shop_loc: tuple[Any, Any] | None = None
        self._tried_shop_indices: set[int] = set()
        self._last_sig: tuple[Any, ...] | None = None
        self._repeat_count: int = 0
        self._last_deck: list[dict[str, Any]] = []
        self._last_combat_state: dict[str, Any] | None = None
        self._last_combat_loc: tuple[Any, Any] | None = None
        self._last_combat_action: tuple[str, dict[str, Any]] | None = None
        self._engine_pre_combat_save_json: str | None = None
        self._engine_pre_combat_transitions: list[dict[str, Any]] = []
        self._engine_combat_history: list[dict[str, Any]] = []
        self._engine_potions_used_this_combat: int = 0
        self._engine_search_stats: dict[str, Any] = {
            "calls": 0,
            "fallbacks": 0,
            "errors": 0,
            "timeouts": 0,
            "last_error": None,
        }

    def get_engine_search_stats(self) -> dict[str, Any]:
        """Return per-run `EngineSearchPool` call/fallback/error/timeout/queue/lethal counters."""
        out = dict(self._engine_search_stats)
        pool = self._engine_search_pool
        if pool is not None and hasattr(pool, "get_pool_stats"):
            try:
                out.update(pool.get_pool_stats())
            except Exception:
                pass
        return out
    def set_engine_context(
        self,
        pre_combat_save_json: str | None,
        pre_combat_transitions: list[Any] | None = None,
        combat_history: list[Any] | None = None,
        potions_used_this_combat: int = 0,
    ) -> None:
        """Update per-combat checkpoint & action history used by `EngineSearchPool`."""
        self._engine_pre_combat_save_json = pre_combat_save_json
        self._engine_pre_combat_transitions = list(pre_combat_transitions or [])
        self._engine_combat_history = list(combat_history or [])
        self._engine_potions_used_this_combat = max(0, int(potions_used_this_combat or 0))

    def _get_engine_search_pool(self) -> Any:
        if self._engine_search_pool is None:
            try:
                from solver.engine_search import EngineSearchPool
            except ImportError:
                from .engine_search import EngineSearchPool

            self._engine_search_pool = EngineSearchPool()
            self._owns_engine_search_pool = True
        return self._engine_search_pool

    def close(self) -> None:
        """Release owned sidecar resources (such as `EngineSearchPool` worker processes)."""
        pool = self._engine_search_pool
        if pool is not None and self._owns_engine_search_pool:
            self._engine_search_pool = None
            self._owns_engine_search_pool = False
            try:
                pool.close()
            except Exception:
                pass

    def reset(self) -> None:
        """Reset per-run mutable state."""
        self._shop_loc = None
        self._tried_shop_indices.clear()
        self._last_sig = None
        self._repeat_count = 0
        self._last_deck = []
        self._last_combat_state = None
        self._last_combat_loc = None
        self._last_combat_action = None
        self._engine_pre_combat_save_json = None
        self._engine_pre_combat_transitions = []
        self._engine_combat_history = []
        self._engine_potions_used_this_combat = 0
        self._engine_search_stats = {
            "calls": 0,
            "fallbacks": 0,
            "errors": 0,
            "timeouts": 0,
            "last_error": None,
        }
        pool = self._engine_search_pool
        if pool is not None:
            if hasattr(pool, "clear_action_queue"):
                pool.clear_action_queue()
            if hasattr(pool, "reset_pool_stats"):
                pool.reset_pool_stats()
    def decide(self, state: dict) -> tuple[str, dict]:
        """Return `(action_name, args_dict)` for a simulator decision state."""
        decision = state.get("decision", "")
        ctx = state.get("context") or {}
        act = ctx.get("act", state.get("act"))
        floor = ctx.get("floor", state.get("floor"))
        loc = (act, floor)
        player = state.get("player")
        if isinstance(player, dict):
            deck_now = player.get("deck")
            if deck_now:
                self._last_deck = deck_now

        # Reset per-shop tried indices on floor/act change or leaving shop to another room.
        # Keep them across sub-prompts (card_select/card_reward/bundle_select) triggered inside the same shop.
        if self._shop_loc is not None and (
            loc != self._shop_loc
            or decision in ("map_select", "combat_play", "rest_site", "event_choice", "game_over")
        ):
            self._tried_shop_indices.clear()
            self._shop_loc = None

        if decision == "shop" and self._shop_loc != loc:
            self._tried_shop_indices.clear()
            self._shop_loc = loc

        if self._last_combat_loc is not None and (
            loc != self._last_combat_loc
            or decision in ("map_select", "rest_site", "event_choice", "shop", "game_over", "card_reward", "bundle_select")
        ):
            self._last_combat_state = None
            self._last_combat_loc = None
            self._last_combat_action = None
            if decision != "combat_play":
                self._engine_pre_combat_save_json = None
                self._engine_pre_combat_transitions = []
                self._engine_combat_history = []
                self._engine_potions_used_this_combat = 0
            if self._use_rust_mcts:
                try:
                    from sts2_sim import observe_post_combat_state

                    observe_post_combat_state(state)
                except Exception:
                    pass

        # Stuck-action guard: if exact same (decision, state_signature) repeats > max_repeats times,
        # break out with a safe fallback action.
        sig = (decision, self._state_signature(state))
        if sig == self._last_sig:
            self._repeat_count += 1
        else:
            self._last_sig = sig
            self._repeat_count = 1

        if self._repeat_count > self._max_repeats:
            return self._fallback_action(state, attempt=self._repeat_count - self._max_repeats)

        if decision == "combat_play":
            return self._decide_combat(state)
        if decision == "card_reward":
            return self._decide_card_reward(state)
        if decision == "card_select":
            return self._decide_card_select(state)
        if decision == "shop":
            return self._decide_shop(state)
        if decision == "rest_site":
            return self._decide_rest_site(state)
        if decision == "event_choice":
            return self._decide_event_choice(state)
        if decision == "bundle_select":
            return self._decide_bundle_select(state)
        if decision == "map_select":
            return self._decide_map_select(state)

        return ("proceed", {})

    def _maybe_throw_potion_shaped_rock(self, state: dict) -> tuple[str, dict] | None:
        """Throw `Potion-Shaped Rock` (15 free damage, 0 energy, 0 card play) when safe & beneficial.

        Frees clogged potion slots before post-combat rewards (fixing the -18pp Petrified Toad /
        full-belt A3B cliff) while respecting Intangible, Slippery, Asleep Lagavulin, Queen/Amalgam,
        Kaiser Crab Rage, and Waterfall Giant invulnerable death turns.
        """
        if os.environ.get("STS2_THROW_ROCK", "1").strip().lower() in ("0", "false", "off", "no"):
            return None
        if self._repeat_count > 1:
            return None
        player = state.get("player") or {}
        potions = player.get("potions") or state.get("potions") or []
        rock_idx: int | None = None
        non_empty = 0
        for i, p in enumerate(potions):
            if not isinstance(p, dict):
                continue
            pid = str(p.get("id") or "").upper()
            pname = str(p.get("name") or "").lower()
            if not pid and not pname:
                continue
            non_empty += 1
            if rock_idx is None and ("POTION_SHAPED_ROCK" in pid or "potion-shaped rock" in pname or "potion shaped rock" in pname):
                if p.get("usable", True) is False or p.get("can_use", True) is False:
                    continue
                rock_idx = int(p.get("index", i))
        if rock_idx is None:
            return None

        relics = player.get("relics") or []
        has_toad = any(
            "petrified_toad" in str((r.get("id") if isinstance(r, dict) else r) or "").lower()
            or "petrified toad" in str((r.get("name") if isinstance(r, dict) else r) or "").lower()
            for r in relics
        )
        max_pots = int(player.get("max_potions") or player.get("potion_slots") or 2)
        belt_full = non_empty >= max(1, max_pots)
        ctx = state.get("context") or {}
        room_low = str(ctx.get("room_type") or state.get("room_type") or "").lower()
        is_boss_or_elite = ("boss" in room_low) or ("elite" in room_low)

        enemies = state.get("enemies") or []
        alive_enemies = [
            (int(e.get("index", i)), e)
            for i, e in enumerate(enemies)
            if isinstance(e, dict) and int(e.get("hp") or 0) > 0 and not bool(e.get("is_dead", False))
        ]
        if not alive_enemies:
            return None

        def _power_keys(e: dict) -> set[str]:
            keys: set[str] = set()
            for pw in (e.get("powers") or []):
                if isinstance(pw, dict):
                    k = f"{pw.get('id') or ''} {pw.get('name') or ''}".lower()
                else:
                    k = str(pw or "").lower()
                keys.add(k)
            return keys

        def _has_pow(pkeys: set[str], needle: str) -> bool:
            return any(needle in k for k in pkeys)

        has_queen = any("queen" in str(e.get("name") or e.get("id") or "").lower() for _, e in alive_enemies)
        crab_arms = [(idx, e) for idx, e in alive_enemies if _has_pow(_power_keys(e), "crab_rage") or _has_pow(_power_keys(e), "crab rage")]
        other_crab_healthy = len(crab_arms) >= 2 and any(int(e.get("hp") or 0) > 40 for _, e in crab_arms)

        candidates: list[tuple[tuple[int, int, int], int, bool]] = []
        for idx, e in alive_enemies:
            hp = int(e.get("hp") or 0)
            blk = int(e.get("block") or 0)
            if hp >= 999999:
                continue
            pkeys = _power_keys(e)
            if (
                _has_pow(pkeys, "intangible")
                or _has_pow(pkeys, "slippery")
                or _has_pow(pkeys, "invincible")
                or _has_pow(pkeys, "asleep")
                or _has_pow(pkeys, "slumber")
                or _has_pow(pkeys, "barricade_immune")
            ):
                continue
            ename = str(e.get("name") or e.get("id") or "").lower()
            if has_queen and "amalgam" in ename:
                continue
            eff_hp = hp + blk
            is_kill = eff_hp <= 15
            if other_crab_healthy and (_has_pow(pkeys, "crab_rage") or _has_pow(pkeys, "crab rage")) and is_kill:
                continue
            if other_crab_healthy and (_has_pow(pkeys, "crab_rage") or _has_pow(pkeys, "crab rage")):
                prio = (1, -hp, idx)
            elif "spectral knight" in ename or "spectral_knight" in ename:
                prio = (0 if is_kill else 1, -1000, idx)
            elif "magi knight" in ename or "magi_knight" in ename:
                prio = (0 if is_kill else 1, -500, idx)
            else:
                is_minion = 1 if _has_pow(pkeys, "minion") else 0
                prio = (0 if is_kill else 2, is_minion * 10000 + eff_hp, idx)
            candidates.append((prio, idx, is_kill))

        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0])
        _, best_idx, is_kill = candidates[0]
        if has_toad or belt_full or is_boss_or_elite or is_kill:
            act = ("use_potion", {"potion_index": rock_idx, "target_index": best_idx})
            if self._last_combat_action != act:
                self._last_combat_action = ("use_potion", dict(act[1]))
                return act
        return None

    def _decide_combat(self, state: dict) -> tuple[str, dict]:
        combat_state = state
        player = state.get("player")
        if isinstance(player, dict) and not player.get("deck") and self._last_deck:
            combat_state = {**state, "player": {**player, "deck": self._last_deck}}
        ctx = state.get("context") or {}
        self._last_combat_state = combat_state
        self._last_combat_loc = (ctx.get("act", state.get("act")), ctx.get("floor", state.get("floor")))
        rock_act = self._maybe_throw_potion_shaped_rock(combat_state)
        if rock_act is not None:
            return rock_act
        if self._use_rust_mcts and self._rust_mcts_fn is not None:
            rust_action, rust_res = self._rust_mcts_fn(combat_state, return_result=True)
            if rust_action[0] == "use_potion" or getattr(rust_res, "is_lethal", 0):
                action, args = rust_action
            else:
                unmodeled_pots = (
                    self._unmodeled_potions_fn(combat_state)
                    if self._unmodeled_potions_fn is not None
                    else []
                )
                if unmodeled_pots:
                    if isinstance(player, dict):
                        fb_state = {**combat_state, "player": {**player, "potions": unmodeled_pots}}
                    else:
                        fb_state = {**combat_state, "potions": unmodeled_pots}
                    action, args = self._combat_fn(
                        fb_state,
                        self._card_info_fn,
                        rust_override=(rust_action, rust_res),
                    )
                else:
                    action, args = rust_action
        elif self._use_engine_search and not self._use_rust_mcts:
            if self._engine_pre_combat_save_json:
                self._engine_search_stats["calls"] += 1
                try:
                    pool = self._get_engine_search_pool()
                    action, args = pool.choose_combat_action(
                        combat_state,
                        self._engine_combat_history,
                        pre_combat_save_json=self._engine_pre_combat_save_json,
                        pre_combat_transitions=self._engine_pre_combat_transitions,
                        potions_used_this_combat=self._engine_potions_used_this_combat,
                    )
                except Exception as exc:
                    self._engine_search_stats["fallbacks"] += 1
                    self._engine_search_stats["errors"] += 1
                    msg = f"{type(exc).__name__}: {exc}"
                    if isinstance(exc, TimeoutError) or "timeout" in msg.lower():
                        self._engine_search_stats["timeouts"] += 1
                    self._engine_search_stats["last_error"] = msg
                    print(
                        f"[WARN][engine_search] fallback to combat.py at "
                        f"A{ctx.get('act')}F{ctx.get('floor')} R{combat_state.get('round')}: {msg}",
                        file=sys.stderr,
                        flush=True,
                    )
                    action, args = self._combat_fn(combat_state, self._card_info_fn)
            else:
                self._engine_search_stats["fallbacks"] += 1
                self._engine_search_stats["last_error"] = "missing_pre_combat_checkpoint"
                print(
                    f"[WARN][engine_search] missing pre-combat checkpoint at "
                    f"A{ctx.get('act')}F{ctx.get('floor')} R{combat_state.get('round')}; falling back to combat.py",
                    file=sys.stderr,
                    flush=True,
                )
                action, args = self._combat_fn(combat_state, self._card_info_fn)
        else:
            action, args = self._combat_fn(combat_state, self._card_info_fn)
        args = dict(args) if isinstance(args, dict) else {}
        if action == "play_card":
            if "card_index" not in args:
                self._last_combat_action = ("end_turn", {})
                return ("end_turn", {})
            args["card_index"] = int(args["card_index"])
            if "target_index" in args and args["target_index"] is not None:
                args["target_index"] = int(args["target_index"])
            elif "target_index" in args:
                args.pop("target_index", None)
            self._last_combat_action = ("play_card", dict(args))
            return ("play_card", args)
        if action == "use_potion":
            if "potion_index" not in args:
                self._last_combat_action = ("end_turn", {})
                return ("end_turn", {})
            args["potion_index"] = int(args["potion_index"])
            if "target_index" in args and args["target_index"] is not None:
                args["target_index"] = int(args["target_index"])
            elif "target_index" in args:
                args.pop("target_index", None)
            self._last_combat_action = ("use_potion", dict(args))
            return ("use_potion", args)
        self._last_combat_action = ("end_turn", {})
        return ("end_turn", {})

    def _decide_card_reward(self, state: dict) -> tuple[str, dict]:
        cards = state.get("cards") or []
        can_skip = bool(state.get("can_skip", True))
        if not cards:
            return ("skip_card_reward", {})

        idx = self._card_reward_fn(state, self._card_info_fn)
        valid_indices = [int(c.get("index", i)) for i, c in enumerate(cards)]

        if idx is None:
            if can_skip:
                return ("skip_card_reward", {})
            return ("select_card_reward", {"card_index": valid_indices[0]})

        try:
            idx_int = int(idx)
        except (TypeError, ValueError):
            idx_int = -1

        if idx_int in valid_indices:
            return ("select_card_reward", {"card_index": idx_int})
        if 0 <= idx_int < len(valid_indices):
            return ("select_card_reward", {"card_index": valid_indices[idx_int]})

        if can_skip:
            return ("skip_card_reward", {})
        return ("select_card_reward", {"card_index": valid_indices[0]})

    def _decide_card_select(self, state: dict) -> tuple[str, dict]:
        cards = state.get("cards") or []
        if not cards:
            return ("skip_select", {})

        min_sel = int(state.get("min_select", 1) or 0)
        max_sel = int(state.get("max_select", len(cards)) or 0)
        valid_indices = [int(c.get("index", i)) for i, c in enumerate(cards)]
        valid_set = set(valid_indices)

        ctx = state.get("context") or {}
        if "in_combat" in state and state["in_combat"] is not None:
            in_combat = bool(state["in_combat"])
        elif "in_combat" in ctx and ctx["in_combat"] is not None:
            in_combat = bool(ctx["in_combat"])
        else:
            room_type = str(ctx.get("room_type") or state.get("room_type") or "").lower()
            in_combat = (
                room_type in ("monster", "elite", "boss", "combat")
                or "combat" in room_type
                or bool(state.get("combat"))
                or bool(state.get("enemies"))
            )
        select_state = state
        if in_combat and self._last_combat_state is not None:
            select_state = {
                **state,
                "_last_combat_state": self._last_combat_state,
                "_last_combat_action": self._last_combat_action,
            }
        raw = self._card_select_fn(select_state, self._card_info_fn)
        if raw is None:
            raw_list: list[Any] = []
        elif isinstance(raw, int):
            raw_list = [raw]
        else:
            raw_list = list(raw)

        chosen: list[int] = []
        seen: set[int] = set()
        for item in raw_list:
            try:
                v = int(item)
            except (TypeError, ValueError):
                continue
            if v in valid_set and v not in seen:
                chosen.append(v)
                seen.add(v)

        if max_sel > 0 and len(chosen) > max_sel:
            chosen = chosen[:max_sel]

        target_min = min(min_sel, len(valid_indices))
        if len(chosen) < target_min:
            for v in valid_indices:
                if v not in seen:
                    chosen.append(v)
                    seen.add(v)
                    if len(chosen) >= target_min:
                        break

        if chosen:
            return ("select_cards", {"indices": ",".join(str(i) for i in chosen)})
        return ("skip_select", {})

    def _decide_shop(self, state: dict) -> tuple[str, dict]:
        if not state.get("is_blitz_shop", False):
            self._tried_shop_indices.clear()
            self._shop_loc = None
            return ("leave_room", {})

        action, args = self._blitz_shop_fn(state, self._card_info_fn, self._tried_shop_indices)
        args = dict(args) if isinstance(args, dict) else {}

        if action == "buy_blitz_entry" and "index" in args:
            idx = int(args["index"])
            if idx in self._tried_shop_indices:
                self._tried_shop_indices.clear()
                self._shop_loc = None
                return ("leave_room", {})
            args["index"] = idx
            self._tried_shop_indices.add(idx)
            return ("buy_blitz_entry", args)

        if action == "leave_room":
            self._tried_shop_indices.clear()
            self._shop_loc = None
            return ("leave_room", {})

        return (action, args)

    def _decide_rest_site(self, state: dict) -> tuple[str, dict]:
        options = state.get("options") or []
        enabled = [o for o in options if o.get("is_enabled", True)]
        if not enabled:
            return ("leave_room", {})

        enabled_indices = [int(o.get("index", i)) for i, o in enumerate(enabled)]
        opt_idx = self._rest_site_fn(state, self._card_info_fn)
        try:
            idx_int = int(opt_idx)
        except (TypeError, ValueError):
            idx_int = enabled_indices[0]

        if idx_int not in enabled_indices:
            idx_int = enabled_indices[0]
        return ("choose_option", {"option_index": idx_int})

    def _decide_event_choice(self, state: dict) -> tuple[str, dict]:
        options = state.get("options") or []
        if not options:
            return ("leave_room", {})

        unlocked = [o for o in options if not o.get("is_locked", False)]
        pool = unlocked if unlocked else options
        pool_indices = [int(o.get("index", i)) for i, o in enumerate(pool)]

        opt_idx = self._event_option_fn(state, self._card_info_fn)
        try:
            idx_int = int(opt_idx)
        except (TypeError, ValueError):
            idx_int = pool_indices[0]

        if idx_int not in pool_indices:
            idx_int = pool_indices[0]
        return ("choose_option", {"option_index": idx_int})

    def _decide_bundle_select(self, state: dict) -> tuple[str, dict]:
        bundles = state.get("bundles") or []
        if not bundles:
            return ("select_bundle", {"bundle_index": 0})
        if len(bundles) == 1:
            return ("select_bundle", {"bundle_index": int(bundles[0].get("index", 0))})

        player = state.get("player") or {}
        ctx = state.get("context") or {}
        deck = player.get("deck") or []
        act = int(ctx.get("act") or state.get("act") or 1)
        floor = int(ctx.get("floor") or state.get("floor") or 1)
        relic_names = {
            str(r.get("name") or "").lower()
            for r in (player.get("relics") or [])
            if isinstance(r, dict)
        }
        try:
            from . import macro as _macro
            deck_stats = _macro._analyze_deck(deck, self._card_info_fn)
            boss_key = _macro._canonical_boss_key(ctx)
            use_macro_score = True
        except Exception:
            deck_stats = None
            boss_key = None
            use_macro_score = False

        best_idx = int(bundles[0].get("index", 0))
        best_score = float("-inf")
        for i, bundle in enumerate(bundles):
            b_idx = int(bundle.get("index", i))
            cards = bundle.get("cards") or []
            total = 0.0
            for card in cards:
                if not isinstance(card, dict):
                    continue
                info = self._card_info_fn(card) or {}
                if use_macro_score and deck_stats is not None:
                    sc = _macro._score_card_for_deck(
                        card, info, deck_stats, act, floor, relic_names, boss_key=boss_key
                    )
                else:
                    sc = float(info.get("tier") or 4.0)
                    if card.get("upgraded") or str(card.get("name") or "").endswith("+"):
                        sc += 0.6
                    if card.get("enchantment"):
                        sc += 0.4
                total += sc
            if total > best_score:
                best_score = total
                best_idx = b_idx
        return ("select_bundle", {"bundle_index": best_idx})

    def _decide_map_select(self, state: dict) -> tuple[str, dict]:
        choices = state.get("choices") or []
        if not choices:
            return ("proceed", {})
        first = choices[0]
        return ("select_map_node", {"col": int(first["col"]), "row": int(first["row"])})

    def _state_signature(self, state: dict) -> tuple[Any, ...]:
        decision = state.get("decision", "")
        ctx = state.get("context") or {}
        player = state.get("player") or {}

        base = (
            ctx.get("act", state.get("act")),
            ctx.get("floor", state.get("floor")),
            ctx.get("room_type"),
            player.get("hp"),
            player.get("max_hp"),
            player.get("gold"),
            player.get("deck_size"),
            player.get("block"),
        )

        if decision == "combat_play":
            hand = tuple(
                (c.get("index"), c.get("id") or c.get("name"), c.get("cost"), c.get("can_play"))
                for c in (state.get("hand") or [])
            )
            enemies = tuple(
                (e.get("index"), e.get("hp"), e.get("block"))
                for e in (state.get("enemies") or [])
            )
            orbs = tuple(
                (o.get("type"), o.get("passive"), o.get("evoke"))
                for o in (state.get("orbs") or [])
            )
            potions = tuple(p.get("name") for p in (player.get("potions") or []))
            return (
                base,
                state.get("round"),
                state.get("energy"),
                state.get("draw_pile_count"),
                state.get("discard_pile_count"),
                hand,
                enemies,
                orbs,
                potions,
            )

        if decision == "shop":
            if state.get("is_blitz_shop"):
                entries = tuple(
                    (e.get("index"), e.get("available", e.get("is_stocked")))
                    for e in (state.get("blitz_entries") or [])
                )
                return (base, True, state.get("blitz_choices_remaining"), entries)
            return (
                base,
                False,
                len(state.get("cards") or []),
                len(state.get("relics") or []),
                len(state.get("potions") or []),
            )

        if decision == "card_reward":
            cards = tuple(
                (c.get("index"), c.get("id") or c.get("name"))
                for c in (state.get("cards") or [])
            )
            return (base, state.get("can_skip", True), cards)

        if decision == "card_select":
            cards = tuple(
                (c.get("index"), c.get("id") or c.get("name"))
                for c in (state.get("cards") or [])
            )
            return (base, state.get("min_select"), state.get("max_select"), cards)

        if decision in ("event_choice", "rest_site"):
            options = tuple(
                (
                    o.get("index"),
                    o.get("option_id") or o.get("title") or o.get("label"),
                    o.get("is_locked"),
                    o.get("is_enabled"),
                )
                for o in (state.get("options") or [])
            )
            return (base, state.get("event_name"), options)

        if decision == "map_select":
            choices = tuple((c.get("col"), c.get("row")) for c in (state.get("choices") or []))
            return (base, choices)

        if decision == "bundle_select":
            return (base, len(state.get("bundles") or []))

        return (base,)

    def _fallback_action(self, state: dict, attempt: int = 1) -> tuple[str, dict]:
        decision = state.get("decision", "")

        if decision == "combat_play":
            return ("end_turn", {})

        if decision == "shop":
            self._tried_shop_indices.clear()
            self._shop_loc = None
            return ("leave_room", {})

        if decision == "card_reward":
            cards = state.get("cards") or []
            if state.get("can_skip", True) or attempt > 1 or not cards:
                return ("skip_card_reward", {})
            return ("select_card_reward", {"card_index": int(cards[0].get("index", 0))})

        if decision == "card_select":
            cards = state.get("cards") or []
            min_sel = int(state.get("min_select", 0) or 0)
            if min_sel <= 0 or attempt > 1 or not cards:
                return ("skip_select", {})
            n = min(min_sel, len(cards))
            idxs = [str(int(cards[i].get("index", i))) for i in range(n)]
            return ("select_cards", {"indices": ",".join(idxs)})

        if decision == "rest_site":
            options = [o for o in (state.get("options") or []) if o.get("is_enabled", True)]
            if attempt <= len(options) and options:
                choice = options[(attempt) % len(options)]
                return ("choose_option", {"option_index": int(choice.get("index", 0))})
            return ("leave_room", {})

        if decision == "event_choice":
            options = state.get("options") or []
            unlocked = [o for o in options if not o.get("is_locked", False)]
            pool = unlocked if unlocked else options
            if attempt <= len(pool) and pool:
                choice = pool[attempt % len(pool)]
                return ("choose_option", {"option_index": int(choice.get("index", 0))})
            if attempt == len(pool) + 1:
                return ("leave_room", {})
            return ("proceed", {})

        if decision == "bundle_select":
            bundles = state.get("bundles") or []
            idx = int(bundles[attempt % len(bundles)].get("index", 0)) if bundles else 0
            return ("select_bundle", {"bundle_index": idx})

        if decision == "map_select":
            choices = state.get("choices") or []
            if choices:
                c = choices[attempt % len(choices)]
                return ("select_map_node", {"col": int(c["col"]), "row": int(c["row"])})
            return ("proceed", {})

        return ("proceed", {})
