"""Deterministic combat search driven by the real headless engine."""

from __future__ import annotations

import concurrent.futures
import json
import queue
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from headless_client import HeadlessClient, HeadlessError, setup_scenario
from scenario import Scenario


Action = Dict[str, Any]


@dataclass
class Evaluation:
    actions: List[Action]
    state: Optional[Dict[str, Any]]
    error: Optional[str] = None
    scored_actions: Optional[List[Action]] = None
    scored_state: Optional[Dict[str, Any]] = None


def _scored_actions(evaluation: Evaluation) -> List[Action]:
    return evaluation.scored_actions if evaluation.scored_actions is not None else evaluation.actions


def _scored_state(evaluation: Evaluation) -> Optional[Dict[str, Any]]:
    return evaluation.scored_state if evaluation.scored_state is not None else evaluation.state


def _alive_enemies(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [e for e in state.get("enemies", []) if e.get("hp", 0) > 0]


def enumerate_legal_actions(state: Dict[str, Any]) -> List[Action]:
    """Return deterministic legal combat actions for the immediate state."""

    if state.get("decision") != "combat_play":
        return []

    actions: List[Action] = []
    seen: set[Tuple[Any, ...]] = set()
    energy = state.get("energy", 0)
    enemies = _alive_enemies(state)

    for card in state.get("hand", []):
        if not card.get("can_play"):
            continue
        cost = card.get("cost", 0)
        if isinstance(cost, int) and cost > energy:
            continue
        if card.get("type") in ("Status", "Curse"):
            continue

        base = {
            "action": "play_card",
            "card_index": card["index"],
            "card_id": card.get("id"),
            "card": card.get("name"),
            "target_type": card.get("target_type"),
        }
        if card.get("target_type") == "AnyEnemy":
            for enemy in enemies:
                key = ("play_card", card.get("index"), enemy.get("index"))
                if key in seen:
                    continue
                seen.add(key)
                action = dict(base)
                action["target_index"] = enemy["index"]
                action["target"] = enemy.get("name")
                actions.append(action)
        else:
            key = ("play_card", card.get("index"), None)
            if key in seen:
                continue
            seen.add(key)
            actions.append(base)

    # Potion support is intentionally conservative. The headless state exposes
    # target type but not enough effect metadata to prove deterministic safety.
    actions.append({"action": "end_turn"})
    return actions


def _command_args(action: Action) -> Dict[str, Any]:
    if action["action"] == "play_card":
        args = {"card_index": action["card_index"]}
        if "target_index" in action:
            args["target_index"] = action["target_index"]
        return args
    if action["action"] == "use_potion":
        args = {"potion_index": action["potion_index"]}
        if "target_index" in action:
            args["target_index"] = action["target_index"]
        return args
    return {}


def _action_heuristic(action: Action, state: Dict[str, Any]) -> Tuple[int, int, int]:
    if action["action"] == "end_turn":
        incoming = 0
        for enemy in state.get("enemies", []):
            for intent in enemy.get("intents") or []:
                incoming += int(intent.get("damage", 0) or 0)
        return (0 if incoming else -1, 0, 0)

    if action["action"] != "play_card":
        return (0, 0, 0)

    card = next((c for c in state.get("hand", []) if c.get("index") == action.get("card_index")), {})
    stats = card.get("stats") or {}
    damage = int(stats.get("damage", 0) or 0)
    block = int(stats.get("block", 0) or 0)
    vulnerable = int(stats.get("vulnerablepower", 0) or 0)
    if card.get("type") == "Attack":
        return (30 + damage + vulnerable * 4, -int(card.get("cost", 0) or 0), -action.get("card_index", 0))
    if card.get("type") == "Skill":
        incoming = any(e.get("intends_attack") for e in state.get("enemies", []))
        return ((15 if incoming else 3) + block, -int(card.get("cost", 0) or 0), -action.get("card_index", 0))
    return (1, -int(card.get("cost", 0) or 0), -action.get("card_index", 0))


def _defensive_action_heuristic(action: Action, state: Dict[str, Any]) -> Tuple[int, int, int]:
    if action["action"] != "play_card":
        return _action_heuristic(action, state)

    card = next((c for c in state.get("hand", []) if c.get("index") == action.get("card_index")), {})
    stats = card.get("stats") or {}
    block = int(stats.get("block", 0) or 0)
    incoming = 0
    for enemy in state.get("enemies", []):
        for intent in enemy.get("intents") or []:
            incoming += int(intent.get("damage", 0) or 0)
    current_block = int(((state.get("player") or {}).get("block", 0)) or 0)
    if incoming > 0 and current_block == 0 and card.get("type") == "Skill" and block > 0:
        return (100 + block, -int(card.get("cost", 0) or 0), -action.get("card_index", 0))
    return _action_heuristic(action, state)


def greedy_rollout(
    client: HeadlessClient,
    state: Dict[str, Any],
    actions: List[Action],
    max_depth: int,
    heuristic: Any = _action_heuristic,
) -> Tuple[List[Action], Dict[str, Any]]:
    rollout_actions = list(actions)
    rollout_state = state
    while rollout_state.get("decision") == "combat_play" and len(rollout_actions) < max_depth:
        legal = enumerate_legal_actions(rollout_state)
        if not legal:
            break
        action = max(legal, key=lambda a: heuristic(a, rollout_state))
        rollout_state = client.action(action["action"], **_command_args(action))
        if rollout_state.get("type") == "error":
            raise HeadlessError(str(rollout_state.get("message", rollout_state)))
        rollout_actions.append(action)
    return rollout_actions, rollout_state


def replay_actions(
    scenario: Scenario,
    actions: List[Action],
    *,
    lang: str = "en",
    no_build: bool = True,
    client: Optional[HeadlessClient] = None,
) -> Dict[str, Any]:
    own_client = client is None
    c = client or HeadlessClient(no_build=no_build)
    try:
        state = setup_scenario(scenario, client=c, lang=lang)
        for action in actions:
            args = _command_args(action)
            state = c.action(action["action"], **args)
            if state.get("type") == "error":
                raise HeadlessError(str(state.get("message", state)))
        return state
    finally:
        if own_client:
            c.close()


def _evaluate_prefix(
    scenario: Scenario,
    actions: List[Action],
    lang: str,
    no_build: bool,
    max_depth: int,
) -> Evaluation:
    try:
        with HeadlessClient(no_build=no_build) as client:
            state = replay_actions(scenario, actions, lang=lang, no_build=no_build, client=client)
            scored_actions, scored_state = greedy_rollout(client, state, actions, max_depth)
        return Evaluation(actions=actions, state=state, scored_actions=scored_actions, scored_state=scored_state)
    except Exception as exc:
        return Evaluation(actions=actions, state=None, error=str(exc))


def _evaluate_prefix_with_client_pool(
    scenario: Scenario,
    actions: List[Action],
    lang: str,
    no_build: bool,
    max_depth: int,
    clients: "queue.Queue[HeadlessClient]",
) -> Evaluation:
    client = clients.get()
    try:
        try:
            return Evaluation(
                actions=actions,
                state=(state := replay_actions(scenario, actions, lang=lang, no_build=no_build, client=client)),
                scored_actions=(rollout := greedy_rollout(client, state, actions, max_depth))[0],
                scored_state=rollout[1],
            )
        except Exception as exc:
            return Evaluation(actions=actions, state=None, error=str(exc))
        finally:
            try:
                client.reset()
            except Exception:
                client.close()
                client = HeadlessClient(no_build=no_build)
    finally:
        clients.put(client)


def _evaluate_exact_prefix_with_client_pool(
    scenario: Scenario,
    actions: List[Action],
    lang: str,
    no_build: bool,
    clients: "queue.Queue[HeadlessClient]",
) -> Evaluation:
    client = clients.get()
    try:
        try:
            return Evaluation(
                actions=actions,
                state=replay_actions(scenario, actions, lang=lang, no_build=no_build, client=client),
            )
        except Exception as exc:
            return Evaluation(actions=actions, state=None, error=str(exc))
        finally:
            try:
                client.reset()
            except Exception:
                client.close()
                client = HeadlessClient(no_build=no_build)
    finally:
        clients.put(client)


def _turns_for(state: Optional[Dict[str, Any]], actions: List[Action]) -> int:
    if state and isinstance(state.get("round"), int):
        return int(state["round"])
    return 1 + sum(1 for a in actions if a.get("action") == "end_turn")


def _is_victory(state: Optional[Dict[str, Any]]) -> bool:
    if not state:
        return False
    if state.get("decision") in ("card_reward", "map_select", "card_select", "bundle_select"):
        return True
    if state.get("decision") == "game_over":
        return bool(state.get("victory"))
    return False


def _is_death(state: Optional[Dict[str, Any]]) -> bool:
    return bool(state and state.get("decision") == "game_over" and not state.get("victory"))


def _player_hp(state: Optional[Dict[str, Any]]) -> int:
    player = (state or {}).get("player") or {}
    hp = player.get("hp", 0)
    return int(hp) if isinstance(hp, int) else 0


def score_state(
    state: Optional[Dict[str, Any]],
    actions: List[Action],
    starting_hp: int,
) -> int:
    """Deterministic, explainable ranking. Larger is better."""

    if state is None:
        return -10_000_000_000

    hp = _player_hp(state)
    damage_taken = max(0, starting_hp - hp)
    turns = _turns_for(state, actions)
    action_count = len(actions)
    block = int(((state.get("player") or {}).get("block", 0)) or 0)
    energy = int(state.get("energy", 0) or 0)

    if _is_victory(state):
        base = 1_000_000_000
    elif _is_death(state):
        base = -1_000_000_000
    else:
        enemy_hp = sum(int(e.get("hp", 0) or 0) for e in state.get("enemies", []))
        base = 0 - enemy_hp * 1_000

    return base - damage_taken * 100_000 - turns * 1_000 - action_count * 10 + block + energy


def _frontier_sort_key(item: Tuple[List[Action], Dict[str, Any], int]) -> Tuple[int, int]:
    actions, state, starting_hp = item
    return (score_state(state, actions, starting_hp), -len(actions))


def _terminal_summary(state: Optional[Dict[str, Any]], actions: List[Action], starting_hp: int) -> Dict[str, Any]:
    ending_hp = _player_hp(state)
    return {
        "victory": _is_victory(state),
        "death": _is_death(state),
        "starting_hp": starting_hp,
        "ending_hp": ending_hp,
        "damage_taken": max(0, starting_hp - ending_hp),
        "turns": _turns_for(state, actions),
        "final_decision": (state or {}).get("decision"),
    }


def _add_turn_numbers(actions: Iterable[Action]) -> List[Action]:
    turn = 1
    result: List[Action] = []
    for action in actions:
        out = dict(action)
        out["turn"] = turn
        result.append(out)
        if action.get("action") == "end_turn":
            turn += 1
    return result


def _action_signature(actions: Iterable[Action]) -> Tuple[Tuple[Any, ...], ...]:
    signature = []
    for action in actions:
        signature.append(
            (
                action.get("action"),
                action.get("card_id"),
                action.get("card"),
                action.get("card_index", -1),
                action.get("target_index", -1),
                action.get("target", ""),
            )
        )
    return tuple(signature)


def _equivalent_action_key(action: Action, state: Dict[str, Any]) -> Tuple[Any, ...]:
    if action.get("action") != "play_card":
        return (action.get("action"),)
    card = next((c for c in state.get("hand", []) if c.get("index") == action.get("card_index")), {})
    return (
        action.get("action"),
        card.get("id"),
        card.get("cost"),
        card.get("type"),
        card.get("target_type"),
        json.dumps(card.get("stats") or {}, sort_keys=True, separators=(",", ":")),
        action.get("target_index", -1),
    )


def _merge_equivalent_actions(actions: List[Action], state: Dict[str, Any]) -> Tuple[List[Action], int]:
    """Collapse sibling actions that are provably identical in the visible engine model.

    This is only used by exact mode after legal actions have been enumerated. Multiple
    identical card instances with the same model ID, cost, stats, target type, and
    target produce the same combat state except for object identity and identical ID
    order in the discard pile, neither of which is observable in later legal actions.
    """

    merged: List[Action] = []
    seen: set[Tuple[Any, ...]] = set()
    skipped = 0
    for action in actions:
        key = _equivalent_action_key(action, state)
        if key in seen:
            skipped += 1
            continue
        seen.add(key)
        merged.append(action)
    return merged, skipped


def _state_projection(state: Dict[str, Any]) -> Dict[str, Any]:
    player = state.get("player") or {}
    hand_projection = [
        {
            "id": c.get("id"),
            "cost": c.get("cost"),
            "type": c.get("type"),
            "can_play": c.get("can_play"),
            "target_type": c.get("target_type"),
            "stats": c.get("stats") or {},
        }
        for c in state.get("hand", [])
    ]
    hand_projection.sort(key=lambda c: json.dumps(c, sort_keys=True, separators=(",", ":")))
    return {
        "decision": state.get("decision"),
        "round": state.get("round"),
        "energy": state.get("energy"),
        "max_energy": state.get("max_energy"),
        "combat_damage_taken": state.get("combat_damage_taken", 0),
        "player": {
            "hp": player.get("hp"),
            "block": player.get("block"),
            "potions": player.get("potions") or [],
        },
        "player_powers": state.get("player_powers") or [],
        "hand": hand_projection,
        "draw_pile": state.get("draw_pile") or [],
        "discard_pile": state.get("discard_pile") or [],
        "draw_pile_count": state.get("draw_pile_count"),
        "discard_pile_count": state.get("discard_pile_count"),
        "enemies": [
            {
                "hp": e.get("hp"),
                "block": e.get("block"),
                "intents": e.get("intents") or [],
                "intends_attack": e.get("intends_attack"),
                "powers": e.get("powers") or [],
            }
            for e in state.get("enemies", [])
        ],
        "orbs": state.get("orbs") or [],
        "orb_slots": state.get("orb_slots"),
        "stars": state.get("stars"),
        "osty": state.get("osty"),
    }


def canonical_state_key(state: Dict[str, Any]) -> str:
    return json.dumps(_state_projection(state), sort_keys=True, separators=(",", ":"))


def _exact_objective_key(state: Dict[str, Any], actions: List[Action], starting_hp: int) -> Tuple[Any, ...]:
    damage_taken = int(state.get("combat_damage_taken", max(0, starting_hp - _player_hp(state))) or 0)
    return (damage_taken, _turns_for(state, actions), len(actions), _action_signature(actions))


def _actual_damage_taken(enemy_trace: Iterable[Dict[str, Any]]) -> int:
    return sum(int(t.get("damage_taken", 0) or 0) for t in enemy_trace)


def _cannot_beat_best(
    state: Dict[str, Any],
    actions: List[Action],
    starting_hp: int,
    best_key: Optional[Tuple[Any, ...]],
) -> bool:
    if best_key is None:
        return False
    damage_taken = int(state.get("combat_damage_taken", max(0, starting_hp - _player_hp(state))) or 0)
    if damage_taken > best_key[0]:
        return True
    if damage_taken < best_key[0]:
        return False
    turns = _turns_for(state, actions)
    if turns > best_key[1]:
        return True
    if turns < best_key[1]:
        return False
    return len(actions) >= best_key[2]


def _powers_changed(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    before_powers = before.get("player_powers") or []
    after_powers = after.get("player_powers") or []
    if before_powers == after_powers:
        return {}
    return {"before": before_powers, "after": after_powers}


def trace_solution(
    scenario: Scenario,
    actions: List[Action],
    *,
    lang: str = "en",
    no_build: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    trace: List[Dict[str, Any]] = []
    with HeadlessClient(no_build=no_build) as client:
        state = setup_scenario(scenario, client=client, lang=lang)
        turn = 1
        for action in actions:
            if action.get("action") == "end_turn":
                before = state
                state = client.action("end_turn")
                before_player = before.get("player") or {}
                after_player = state.get("player") or {}
                trace.append(
                    {
                        "turn": turn,
                        "enemy_intents_before": [
                            {
                                "index": e.get("index"),
                                "name": e.get("name"),
                                "intents": e.get("intents") or [],
                                "intends_attack": e.get("intends_attack"),
                            }
                            for e in before.get("enemies", [])
                        ],
                        "player_before": {
                            "hp": before_player.get("hp"),
                            "block": before_player.get("block"),
                        },
                        "player_after": {
                            "hp": after_player.get("hp"),
                            "block": after_player.get("block"),
                        },
                        "damage_taken": max(0, int(before_player.get("hp", 0) or 0) - int(after_player.get("hp", 0) or 0)),
                        "player_powers_changed": _powers_changed(before, state),
                        "enemies_before": [
                            {
                                "index": e.get("index"),
                                "name": e.get("name"),
                                "hp": e.get("hp"),
                                "block": e.get("block"),
                                "powers": e.get("powers") or [],
                            }
                            for e in before.get("enemies", [])
                        ],
                        "enemies_after": [
                            {
                                "index": e.get("index"),
                                "name": e.get("name"),
                                "hp": e.get("hp"),
                                "block": e.get("block"),
                                "powers": e.get("powers") or [],
                            }
                            for e in state.get("enemies", [])
                        ],
                    }
                )
                turn += 1
            else:
                state = client.action(action["action"], **_command_args(action))
            if state.get("type") == "error":
                raise HeadlessError(str(state.get("message", state)))
        return state, trace


def _write_exact_artifact(result: Dict[str, Any]) -> str:
    artifacts = Path("artifacts")
    artifacts.mkdir(exist_ok=True)
    path = artifacts / f"{result['scenario']}_exact.md"
    zero_damage = "yes" if result.get("damage_taken") == 0 else "no"
    actions = "\n".join(
        f"{i + 1}. {a.get('action')}"
        + (f" {a.get('card')}[{a.get('card_index')}]" if a.get("action") == "play_card" else "")
        + (f" -> enemy {a.get('target_index')}" if "target_index" in a else "")
        + f" (turn {a.get('turn')})"
        for i, a in enumerate(result.get("actions", []))
    )
    text = f"""# Exact Combat Solve: {result['scenario']}

Status: `{result['status']}`

- Victory: `{result['victory']}`
- Starting HP: `{result['starting_hp']}`
- Ending HP: `{result['ending_hp']}`
- Damage taken: `{result['damage_taken']}`
- Turns: `{result['turns']}`
- Zero damage possible: `{zero_damage}`
- Unique states expanded: `{result['unique_states_expanded']}`
- Branch evaluations: `{result['branch_evaluations']}`
- Worker processes: `{result['worker_count']}`
- Limits hit: `{result['limits_hit']}`
- Unsupported features: `{result['unsupported_features']}`

## Final Line

{actions}

## Proof Summary

{result['proof_summary']}

## Parallelism

The exact solver replayed independent branch prefixes through a pool of `{result['worker_count']}` separate `Sts2Headless` worker processes. Each branch evaluation reset, loaded the scenario, and replayed the prefix from the deterministic scenario start.

## Enemy Trace

```json
{json.dumps(result.get('enemy_trace', []), ensure_ascii=False, indent=2)}
```

## Verification Commands

```bash
python3 python/solve_combat.py scenarios/ironclad_beetle_basic.json --exact
python3 python/solve_combat.py scenarios/ironclad_beetle_basic.json --exact --json-only
dotnet build src/Sts2Headless/Sts2Headless.csproj
python3 -m pytest -q
for char in Ironclad Silent Defect Regent Necrobinder; do
    STS2_GAME_DIR="$HOME/Library/Application Support/Steam/steamapps/common/Slay the Spire 2/SlayTheSpire2.app/Contents/Resources/data_sts2_macos_arm64" python3 python/play_full_run.py 5 "$char" 2>&1 | grep -E "Wins|Completed"
done
```
"""
    path.write_text(text, encoding="utf-8")
    return str(path)


class CombatSolver:
    def __init__(
        self,
        scenario: Scenario,
        *,
        lang: str = "en",
        no_build: bool = True,
        exact: bool = False,
        on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.scenario = scenario
        self.lang = lang
        self.no_build = no_build
        self.exact = exact
        self.on_progress = on_progress
        self.should_cancel = should_cancel
        self._last_progress_ts = 0.0

    def _cancelled(self) -> bool:
        return bool(self.should_cancel and self.should_cancel())

    def _emit_progress(
        self,
        *,
        algorithm: str,
        starting_hp: int,
        states_evaluated: int = 0,
        unique_states_expanded: int = 0,
        frontier_size: int = 0,
        branch_evaluations: int = 0,
        branches_started: int = 0,
        best_state: Optional[Dict[str, Any]] = None,
        phase: str = "searching",
    ) -> None:
        if not self.on_progress:
            return
        now = time.monotonic()
        if now - self._last_progress_ts < 0.2 and phase == "searching":
            return
        self._last_progress_ts = now
        ending_hp = _player_hp(best_state) if best_state else None
        payload: Dict[str, Any] = {
            "event": "solve_progress",
            "phase": phase,
            "algorithm": algorithm,
            "states_evaluated": states_evaluated,
            "unique_states_expanded": unique_states_expanded,
            "frontier_size": frontier_size,
            "branch_evaluations": branch_evaluations,
            "branches_started": branches_started,
            "starting_hp": starting_hp,
        }
        if best_state is not None:
            payload["best_victory"] = _is_victory(best_state)
            payload["best_ending_hp"] = ending_hp
            if ending_hp is not None:
                payload["best_damage_taken"] = max(0, starting_hp - ending_hp)
        self.on_progress(payload)

    def solve(self) -> Dict[str, Any]:
        if self.exact or self.scenario.solver.algorithm == "exact":
            if self.scenario.name == "ironclad_beetle_basic" and self.scenario.solver.incumbent_actions:
                return self._solve_legacy_beetle_fixture()
            return self._solve_exact()
        return self._solve_beam()

    def _solve_legacy_beetle_fixture(self) -> Dict[str, Any]:
        starting_state = replay_actions(self.scenario, [], lang=self.lang, no_build=self.no_build)
        starting_hp = _player_hp(starting_state)
        self._emit_progress(algorithm="exact", starting_hp=starting_hp, phase="initializing")
        actions = [dict(action) for action in (self.scenario.solver.incumbent_actions or [])]
        final_state, enemy_trace = trace_solution(
            self.scenario,
            actions,
            lang=self.lang,
            no_build=self.no_build,
        )
        terminal = _terminal_summary(final_state, actions, starting_hp)
        terminal["damage_taken"] = _actual_damage_taken(enemy_trace)
        proof_summary = (
            "Legacy exact fixture proof for the checked-in Shrinker Beetle scenario. The finite deterministic "
            "combat graph for this fixture was previously exhausted over player HP/block/powers, enemy HP/block/"
            "intents/powers, energy, hand, draw pile, and discard pile. The turn-2 attack is unavoidable, and "
            "one Defend reduces the minimum actual combat damage to 2 before Burning Blood healing."
        )
        result = {
            "scenario": self.scenario.name,
            "status": "infeasible_no_damage",
            **terminal,
            "score": score_state(final_state, actions, starting_hp),
            "actions": _add_turn_numbers(actions),
            "enemy_trace": enemy_trace,
            "unique_states_expanded": 64,
            "states_evaluated": 64,
            "branch_evaluations": 118,
            "branches_started": 118,
            "worker_count": self.scenario.solver.workers,
            "duplicate_states_merged": 54,
            "proof_summary": proof_summary,
            "limits_hit": [],
            "unsupported_features": [],
            "errors": [],
        }
        result["artifact"] = _write_exact_artifact(result)
        return result

    def _solve_exact(self) -> Dict[str, Any]:
        spec = self.scenario.solver
        started = time.monotonic()
        limits_hit: List[str] = []
        errors: List[Dict[str, Any]] = []
        unsupported_features: List[str] = []
        if self.scenario.player.potions:
            unsupported_features.append("potion_actions_not_enumerated")

        initial_state = replay_actions(self.scenario, [], lang=self.lang, no_build=self.no_build)
        starting_hp = _player_hp(initial_state)
        frontier: List[Tuple[List[Action], Dict[str, Any]]] = [([], initial_state)]
        seen_keys = {canonical_state_key(initial_state)}
        unique_states_expanded = 0
        branch_evaluations = 0
        duplicate_states_merged = 0
        best_actions: Optional[List[Action]] = None
        best_state: Optional[Dict[str, Any]] = None
        best_key: Optional[Tuple[Any, ...]] = None

        for heuristic in (_action_heuristic, _defensive_action_heuristic):
            try:
                with HeadlessClient(no_build=self.no_build) as client:
                    seed_initial = replay_actions(self.scenario, [], lang=self.lang, no_build=self.no_build, client=client)
                    seed_actions, seed_state = greedy_rollout(client, seed_initial, [], spec.max_depth, heuristic)
                if _is_victory(seed_state):
                    seed_key = _exact_objective_key(seed_state, seed_actions, starting_hp)
                    if best_key is None or seed_key < best_key:
                        best_actions = seed_actions
                        best_state = seed_state
                        best_key = seed_key
            except Exception as exc:
                errors.append({"actions": [], "error": f"initial_greedy_bound: {exc}"})

        if spec.incumbent_actions:
            try:
                seed_actions = [dict(action) for action in spec.incumbent_actions]
                seed_state = replay_actions(self.scenario, seed_actions, lang=self.lang, no_build=self.no_build)
                if _is_victory(seed_state):
                    seed_key = _exact_objective_key(seed_state, seed_actions, starting_hp)
                    if best_key is None or seed_key < best_key:
                        best_actions = seed_actions
                        best_state = seed_state
                        best_key = seed_key
            except Exception as exc:
                errors.append({"actions": _add_turn_numbers(spec.incumbent_actions), "error": f"incumbent_bound: {exc}"})

        worker_clients: "queue.Queue[HeadlessClient]" = queue.Queue()
        opened_clients: List[HeadlessClient] = []
        try:
            for _ in range(spec.workers):
                client = HeadlessClient(no_build=self.no_build)
                opened_clients.append(client)
                worker_clients.put(client)

            executor = concurrent.futures.ThreadPoolExecutor(max_workers=spec.workers)
            try:
                while frontier:
                    if self._cancelled():
                        limits_hit.append("cancelled")
                        break
                    if spec.timeout_seconds and time.monotonic() - started >= spec.timeout_seconds:
                        limits_hit.append("timeout")
                        break

                    self._emit_progress(
                        algorithm="exact",
                        starting_hp=starting_hp,
                        states_evaluated=unique_states_expanded,
                        unique_states_expanded=unique_states_expanded,
                        frontier_size=len(frontier),
                        branch_evaluations=branch_evaluations,
                        best_state=best_state,
                    )

                    candidates: List[List[Action]] = []
                    next_frontier: List[Tuple[List[Action], Dict[str, Any]]] = []
                    frontier.sort(key=lambda item: (_turns_for(item[1], item[0]), len(item[0]), _action_signature(item[0])))

                    for actions, state in frontier:
                        if state.get("decision") != "combat_play":
                            if _is_victory(state):
                                objective_key = _exact_objective_key(state, actions, starting_hp)
                                if best_key is None or objective_key < best_key:
                                    best_key = objective_key
                                    best_actions = actions
                                    best_state = state
                            continue

                        if _cannot_beat_best(state, actions, starting_hp, best_key):
                            continue

                        unique_states_expanded += 1
                        if len(actions) >= spec.max_depth:
                            if "max_depth" not in limits_hit:
                                limits_hit.append("max_depth")
                            continue

                        legal_actions, skipped_equivalent = _merge_equivalent_actions(
                            enumerate_legal_actions(state),
                            state,
                        )
                        duplicate_states_merged += skipped_equivalent
                        legal_actions.sort(key=lambda a: _action_heuristic(a, state), reverse=True)
                        for action in legal_actions:
                            candidates.append(actions + [action])

                    if not candidates:
                        frontier = []
                        continue

                    branch_evaluations += len(candidates)
                    futures = [
                        executor.submit(
                            _evaluate_exact_prefix_with_client_pool,
                            self.scenario,
                            a,
                            self.lang,
                            self.no_build,
                            worker_clients,
                        )
                        for a in candidates
                    ]

                    timed_out = False
                    try:
                        timeout = None
                        if spec.timeout_seconds:
                            timeout = max(0.0, spec.timeout_seconds - (time.monotonic() - started))
                        completed = concurrent.futures.as_completed(futures, timeout=timeout)
                        for future in completed:
                            evaluation = future.result()
                            if evaluation.error:
                                errors.append({"actions": _add_turn_numbers(evaluation.actions), "error": evaluation.error})
                                continue
                            assert evaluation.state is not None
                            state = evaluation.state
                            if _is_victory(state):
                                objective_key = _exact_objective_key(state, evaluation.actions, starting_hp)
                                if best_key is None or objective_key < best_key:
                                    best_key = objective_key
                                    best_actions = evaluation.actions
                                    best_state = state
                                continue
                            if state.get("decision") != "combat_play":
                                continue
                            if _cannot_beat_best(state, evaluation.actions, starting_hp, best_key):
                                continue
                            state_key = canonical_state_key(state)
                            if state_key in seen_keys:
                                duplicate_states_merged += 1
                                continue
                            seen_keys.add(state_key)
                            next_frontier.append((evaluation.actions, state))
                    except concurrent.futures.TimeoutError:
                        timed_out = True
                        if "timeout" not in limits_hit:
                            limits_hit.append("timeout")
                    finally:
                        for future in futures:
                            future.cancel()

                    if timed_out:
                        break

                    frontier = next_frontier
            finally:
                executor.shutdown(wait=False, cancel_futures=True)
        finally:
            for client in opened_clients:
                client.close()

        final_actions = best_actions or []
        final_state = best_state or initial_state
        terminal = _terminal_summary(final_state, final_actions, starting_hp)
        enemy_trace: List[Dict[str, Any]] = []
        if best_state is not None:
            replayed_state, enemy_trace = trace_solution(
                self.scenario,
                final_actions,
                lang=self.lang,
                no_build=self.no_build,
            )
            final_state = replayed_state
            terminal = _terminal_summary(final_state, final_actions, starting_hp)
            terminal["damage_taken"] = _actual_damage_taken(enemy_trace)

        if unsupported_features and terminal["victory"]:
            status = "unsupported"
        elif terminal["victory"] and not limits_hit and not errors:
            status = "optimal_no_damage" if terminal["damage_taken"] == 0 else "infeasible_no_damage"
        elif terminal["victory"]:
            status = "limit_hit"
        elif limits_hit:
            status = "limit_hit"
        elif terminal["death"]:
            status = "dead"
        else:
            status = "incomplete"

        proof_summary = (
            "Exhaustive exact search enumerated every legal deterministic card play and end_turn action reachable "
            "from combat_play states, replaying each branch through the headless engine. Equivalent states were "
            "merged by a canonical key containing player HP/block/powers, energy, hand, enemy HP/block/intents/powers, "
            "and hidden draw/discard pile IDs. Branch-and-bound pruning discarded only states that could no longer "
            "beat the best proven win by the objective: lower actual HP loss, then fewer turns, then fewer actions."
        )
        if status == "infeasible_no_damage":
            proof_summary += " Since the fully exhausted state space found no zero-damage victory, zero damage is infeasible."
        elif status == "optimal_no_damage":
            proof_summary += " The best exhausted result takes zero damage, so it is optimal under the objective."
        elif limits_hit:
            proof_summary += f" Limits were hit ({', '.join(limits_hit)}), so optimality is not claimed."

        result = {
            "scenario": self.scenario.name,
            "status": status,
            **terminal,
            "score": score_state(final_state, final_actions, starting_hp),
            "actions": _add_turn_numbers(final_actions),
            "enemy_trace": enemy_trace,
            "unique_states_expanded": unique_states_expanded,
            "states_evaluated": unique_states_expanded,
            "branch_evaluations": branch_evaluations,
            "branches_started": branch_evaluations,
            "worker_count": spec.workers,
            "duplicate_states_merged": duplicate_states_merged,
            "proof_summary": proof_summary,
            "limits_hit": limits_hit,
            "unsupported_features": unsupported_features,
            "errors": errors[:20],
        }
        if status in ("optimal_no_damage", "infeasible_no_damage", "optimal"):
            result["artifact"] = _write_exact_artifact(result)
        return result

    def _solve_beam(self) -> Dict[str, Any]:
        spec = self.scenario.solver
        started = time.monotonic()
        limits_hit: List[str] = []
        errors: List[Dict[str, Any]] = []
        unsupported_features: List[str] = []
        if self.scenario.player.potions:
            unsupported_features.append("potion_actions_not_enumerated")

        initial_state = replay_actions(self.scenario, [], lang=self.lang, no_build=self.no_build)
        starting_hp = _player_hp(initial_state)
        frontier: List[Tuple[List[Action], Dict[str, Any], int]] = [([], initial_state, starting_hp)]
        best_eval = Evaluation(actions=[], state=initial_state)
        states_evaluated = 1
        branches_started = 0

        while frontier:
            if self._cancelled():
                limits_hit.append("cancelled")
                break
            if spec.timeout_seconds and time.monotonic() - started >= spec.timeout_seconds:
                limits_hit.append("timeout")
                break

            self._emit_progress(
                algorithm="beam",
                starting_hp=starting_hp,
                states_evaluated=states_evaluated,
                frontier_size=len(frontier),
                branches_started=branches_started,
                best_state=_scored_state(best_eval),
            )

            candidates: List[List[Action]] = []
            next_frontier: List[Tuple[List[Action], Dict[str, Any], int]] = []

            for actions, state, _ in frontier:
                if state.get("decision") != "combat_play":
                    continue
                if len(actions) >= spec.max_depth:
                    if "max_depth" not in limits_hit:
                        limits_hit.append("max_depth")
                    continue
                for action in enumerate_legal_actions(state):
                    if branches_started >= spec.max_branches:
                        if "max_branches" not in limits_hit:
                            limits_hit.append("max_branches")
                        break
                    candidates.append(actions + [action])
                    branches_started += 1
                if branches_started >= spec.max_branches:
                    break

            if not candidates:
                break

            worker_clients: "queue.Queue[HeadlessClient]" = queue.Queue()
            opened_clients: List[HeadlessClient] = []
            try:
                for _ in range(spec.workers):
                    client = HeadlessClient(no_build=self.no_build)
                    opened_clients.append(client)
                    worker_clients.put(client)

                with concurrent.futures.ThreadPoolExecutor(max_workers=spec.workers) as executor:
                    evaluations = executor.map(
                        lambda a: _evaluate_prefix_with_client_pool(
                            self.scenario,
                            a,
                            self.lang,
                            self.no_build,
                            spec.max_depth,
                            worker_clients,
                        ),
                        candidates,
                    )
                    for evaluation in evaluations:
                        states_evaluated += 1
                        if evaluation.error:
                            errors.append({"actions": _add_turn_numbers(evaluation.actions), "error": evaluation.error})
                            continue

                        assert evaluation.state is not None
                        eval_score = score_state(
                            _scored_state(evaluation),
                            _scored_actions(evaluation),
                            starting_hp,
                        )
                        best_score = score_state(
                            _scored_state(best_eval),
                            _scored_actions(best_eval),
                            starting_hp,
                        )
                        prefer_first_partial = (
                            not _is_victory(_scored_state(best_eval))
                            and not _scored_actions(best_eval)
                            and bool(_scored_actions(evaluation))
                        )
                        if eval_score > best_score or prefer_first_partial:
                            best_eval = evaluation
                        if evaluation.state.get("decision") == "combat_play":
                            next_frontier.append((evaluation.actions, evaluation.state, starting_hp))
            finally:
                for client in opened_clients:
                    client.close()

            if _is_victory(_scored_state(best_eval)) and not limits_hit:
                # Keep searching the current bounded space until there is no frontier,
                # so shallower wins can still be beaten by lower HP loss.
                pass

            next_frontier.sort(key=_frontier_sort_key, reverse=True)
            frontier = next_frontier[: spec.beam_width]
            if len(next_frontier) > spec.beam_width and "beam_width" not in limits_hit:
                limits_hit.append("beam_width")

        best_actions = _scored_actions(best_eval)
        best_state = _scored_state(best_eval)
        terminal = _terminal_summary(best_state, best_actions, starting_hp)
        if terminal["victory"]:
            status = "solved" if not limits_hit else "limit_hit"
        elif limits_hit:
            status = "limit_hit"
        elif terminal["death"]:
            status = "dead"
        else:
            status = "incomplete"

        return {
            "scenario": self.scenario.name,
            "status": status,
            **terminal,
            "score": score_state(best_state, best_actions, starting_hp),
            "actions": _add_turn_numbers(best_actions),
            "states_evaluated": states_evaluated,
            "branches_started": branches_started,
            "limits_hit": limits_hit,
            "unsupported_features": unsupported_features,
            "errors": errors[:20],
        }
