"""Bounded deterministic combat search driven by the real headless engine."""

from __future__ import annotations

import concurrent.futures
import queue
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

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
                key = ("play_card", card.get("id"), card.get("name"), enemy.get("index"))
                if key in seen:
                    continue
                seen.add(key)
                action = dict(base)
                action["target_index"] = enemy["index"]
                action["target"] = enemy.get("name")
                actions.append(action)
        else:
            key = ("play_card", card.get("id"), card.get("name"), None)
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


def greedy_rollout(
    client: HeadlessClient,
    state: Dict[str, Any],
    actions: List[Action],
    max_depth: int,
) -> Tuple[List[Action], Dict[str, Any]]:
    rollout_actions = list(actions)
    rollout_state = state
    while rollout_state.get("decision") == "combat_play" and len(rollout_actions) < max_depth:
        legal = enumerate_legal_actions(rollout_state)
        if not legal:
            break
        action = max(legal, key=lambda a: _action_heuristic(a, rollout_state))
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


class CombatSolver:
    def __init__(self, scenario: Scenario, *, lang: str = "en", no_build: bool = True) -> None:
        self.scenario = scenario
        self.lang = lang
        self.no_build = no_build

    def solve(self) -> Dict[str, Any]:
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
            if spec.timeout_seconds and time.monotonic() - started >= spec.timeout_seconds:
                limits_hit.append("timeout")
                break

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
