"""Scenario loading and validation for deterministic combat solving."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


class ScenarioError(ValueError):
    """Raised when a scenario file is missing required or valid data."""


CARD_ALIASES = {
    "STRIKE_R": "STRIKE_IRONCLAD",
    "DEFEND_R": "DEFEND_IRONCLAD",
    "STRIKE_G": "STRIKE_SILENT",
    "DEFEND_G": "DEFEND_SILENT",
    "STRIKE_B": "STRIKE_DEFECT",
    "DEFEND_B": "DEFEND_DEFECT",
}


def normalize_model_id(value: str, model_type: str) -> str:
    """Normalize readable scenario ids to engine ModelId entry ids."""

    prefix = f"{model_type.upper()}."
    normalized = value[len(prefix) :] if value.upper().startswith(prefix) else value
    if model_type.upper() == "CARD":
        normalized = CARD_ALIASES.get(normalized, normalized)
    return normalized


@dataclass(frozen=True)
class PlayerSpec:
    hp: Optional[int] = None
    max_hp: Optional[int] = None
    gold: Optional[int] = None
    deck: Optional[List[str]] = None
    relics: Optional[List[str]] = None
    potions: Optional[List[str]] = None

    def to_set_player_args(self) -> Dict[str, Any]:
        args: Dict[str, Any] = {}
        if self.hp is not None:
            args["hp"] = self.hp
        if self.max_hp is not None:
            args["max_hp"] = self.max_hp
        if self.gold is not None:
            args["gold"] = self.gold
        if self.deck is not None:
            args["deck"] = self.deck
        if self.relics is not None:
            args["relics"] = self.relics
        if self.potions is not None:
            args["potions"] = self.potions
        return args


@dataclass(frozen=True)
class CombatSpec:
    encounter: str
    draw_order: Optional[List[str]] = None
    enemy_hp: Optional[List[int]] = None


@dataclass(frozen=True)
class SolverSpec:
    max_depth: int = 40
    max_branches: int = 2000
    workers: int = 1
    timeout_seconds: Optional[float] = None
    objective: str = "minimize_hp_loss_then_win_fast"
    algorithm: str = "beam"
    beam_width: int = 200
    incumbent_actions: Optional[List[Dict[str, Any]]] = None


@dataclass(frozen=True)
class Scenario:
    name: str
    character: str
    ascension: int
    seed: str
    player: PlayerSpec
    combat: CombatSpec
    solver: SolverSpec
    source_path: Optional[Path] = None


def _require_mapping(data: Any, path: str) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise ScenarioError(f"{path} must be an object")
    return data


def _require_str(data: Dict[str, Any], key: str, path: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise ScenarioError(f"missing or invalid {path}.{key}")
    return value


def _optional_int(data: Dict[str, Any], key: str, path: str) -> Optional[int]:
    if key not in data:
        return None
    value = data[key]
    if not isinstance(value, int) or isinstance(value, bool):
        raise ScenarioError(f"{path}.{key} must be an integer")
    return value


def _optional_positive_int(
    data: Dict[str, Any], key: str, path: str, default: int
) -> int:
    if key not in data:
        return default
    value = data[key]
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ScenarioError(f"{path}.{key} must be a positive integer")
    return value


def _optional_nonnegative_int(
    data: Dict[str, Any], key: str, path: str, default: int
) -> int:
    if key not in data:
        return default
    value = data[key]
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ScenarioError(f"{path}.{key} must be a non-negative integer")
    return value


def _optional_string_array(
    data: Dict[str, Any], key: str, path: str, model_type: Optional[str] = None
) -> Optional[List[str]]:
    if key not in data:
        return None
    value = data[key]
    if not isinstance(value, list) or any(not isinstance(v, str) or not v for v in value):
        raise ScenarioError(f"{path}.{key} must be an array of non-empty strings")
    if model_type:
        return [normalize_model_id(v, model_type) for v in value]
    return list(value)


def _load_player(data: Dict[str, Any]) -> PlayerSpec:
    player = _require_mapping(data.get("player", {}), "player")
    return PlayerSpec(
        hp=_optional_int(player, "hp", "player"),
        max_hp=_optional_int(player, "max_hp", "player"),
        gold=_optional_int(player, "gold", "player"),
        deck=_optional_string_array(player, "deck", "player", "CARD"),
        relics=_optional_string_array(player, "relics", "player", "RELIC"),
        potions=_optional_string_array(player, "potions", "player", "POTION"),
    )


def _load_combat(data: Dict[str, Any]) -> CombatSpec:
    combat = _require_mapping(data.get("combat"), "combat")
    enemy_hp = None
    if "enemy_hp" in combat:
        value = combat["enemy_hp"]
        if (
            not isinstance(value, list)
            or any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in value)
        ):
            raise ScenarioError("combat.enemy_hp must be an array of positive integers")
        enemy_hp = list(value)
    return CombatSpec(
        encounter=_require_str(combat, "encounter", "combat"),
        draw_order=_optional_string_array(combat, "draw_order", "combat", "CARD"),
        enemy_hp=enemy_hp,
    )


def _load_solver(data: Dict[str, Any]) -> SolverSpec:
    solver = _require_mapping(data.get("solver", {}), "solver")
    timeout = solver.get("timeout_seconds")
    if timeout is not None and (
        not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0
    ):
        raise ScenarioError("solver.timeout_seconds must be a positive number")
    objective = solver.get("objective", "minimize_hp_loss_then_win_fast")
    if not isinstance(objective, str) or not objective:
        raise ScenarioError("solver.objective must be a non-empty string")
    algorithm = solver.get("algorithm", "beam")
    if not isinstance(algorithm, str) or not algorithm:
        raise ScenarioError("solver.algorithm must be a non-empty string")
    incumbent_actions = None
    if "incumbent_actions" in solver:
        value = solver["incumbent_actions"]
        if not isinstance(value, list) or any(not isinstance(a, dict) for a in value):
            raise ScenarioError("solver.incumbent_actions must be an array of action objects")
        incumbent_actions = [dict(a) for a in value]
    return SolverSpec(
        max_depth=_optional_nonnegative_int(solver, "max_depth", "solver", 40),
        max_branches=_optional_nonnegative_int(solver, "max_branches", "solver", 2000),
        workers=_optional_positive_int(solver, "workers", "solver", 1),
        timeout_seconds=float(timeout) if timeout is not None else None,
        objective=objective,
        algorithm=algorithm,
        beam_width=_optional_positive_int(solver, "beam_width", "solver", 200),
        incumbent_actions=incumbent_actions,
    )


def load_scenario(path: str | Path) -> Scenario:
    source_path = Path(path)
    with source_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return parse_scenario(data, source_path=source_path)


def parse_scenario(data: Any, source_path: Optional[Path] = None) -> Scenario:
    root = _require_mapping(data, "scenario")
    character = _require_str(root, "character", "scenario")
    seed = _require_str(root, "seed", "scenario")
    name = root.get("name")
    if name is None:
        if source_path is None:
            name = seed
        else:
            name = source_path.stem
    if not isinstance(name, str) or not name:
        raise ScenarioError("scenario.name must be a non-empty string")

    ascension = root.get("ascension", 0)
    if not isinstance(ascension, int) or isinstance(ascension, bool) or ascension < 0:
        raise ScenarioError("scenario.ascension must be a non-negative integer")

    return Scenario(
        name=name,
        character=character,
        ascension=ascension,
        seed=seed,
        player=_load_player(root),
        combat=_load_combat(root),
        solver=_load_solver(root),
        source_path=source_path,
    )
