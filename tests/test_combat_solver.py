import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / "python"
if str(PYTHON) not in sys.path:
    sys.path.insert(0, str(PYTHON))

import combat_solver
from combat_solver import CombatSolver, enumerate_legal_actions
from headless_client import HeadlessClient, setup_scenario
from scenario import ScenarioError, parse_scenario


def _base_scenario(**overrides):
    data = {
        "name": "unit",
        "character": "Ironclad",
        "seed": "unit_seed",
        "combat": {"encounter": "SHRINKER_BEETLE_WEAK"},
        "solver": {"max_depth": 4, "max_branches": 20, "workers": 1, "beam_width": 10},
    }
    data.update(overrides)
    return data


def test_scenario_loader_rejects_required_and_malformed_fields():
    with pytest.raises(ScenarioError, match="character"):
        parse_scenario(_base_scenario(character=None))

    with pytest.raises(ScenarioError, match="combat.encounter"):
        parse_scenario(_base_scenario(combat={}))

    with pytest.raises(ScenarioError, match="player.deck"):
        parse_scenario(_base_scenario(player={"deck": ["STRIKE_R", 7]}))

    with pytest.raises(ScenarioError, match="player.relics"):
        parse_scenario(_base_scenario(player={"relics": "BURNING_BLOOD"}))

    with pytest.raises(ScenarioError, match="player.potions"):
        parse_scenario(_base_scenario(player={"potions": [None]}))

    with pytest.raises(ScenarioError, match="combat.enemy_hp"):
        parse_scenario(_base_scenario(combat={"encounter": "SHRINKER_BEETLE_WEAK", "enemy_hp": [0]}))


def test_scenario_setup_reaches_combat_play():
    scenario = parse_scenario(
        _base_scenario(
            name="setup",
            player={
                "hp": 65,
                "max_hp": 80,
                "deck": ["STRIKE_R", "STRIKE_R", "DEFEND_R", "DEFEND_R", "BASH"],
                "relics": ["BURNING_BLOOD"],
                "potions": [],
            },
        )
    )
    with HeadlessClient() as client:
        state = setup_scenario(scenario, client=client)
    assert state["decision"] == "combat_play"
    assert state["enemies"]


def test_scenario_setup_can_override_enemy_hp():
    scenario = parse_scenario(
        _base_scenario(
            name="enemy_hp",
            player={
                "hp": 65,
                "max_hp": 80,
                "deck": ["STRIKE_R", "STRIKE_R", "DEFEND_R", "DEFEND_R", "BASH"],
                "relics": ["BURNING_BLOOD"],
                "potions": [],
            },
            combat={"encounter": "SHRINKER_BEETLE_WEAK", "enemy_hp": [12]},
        )
    )
    with HeadlessClient() as client:
        state = setup_scenario(scenario, client=client)
    assert state["enemies"][0]["hp"] == 12


def test_enumerate_legal_actions_includes_targeted_self_and_end_turn():
    state = {
        "decision": "combat_play",
        "energy": 3,
        "hand": [
            {
                "index": 0,
                "id": "CARD:STRIKE_R",
                "name": "Strike",
                "cost": 1,
                "type": "Attack",
                "can_play": True,
                "target_type": "AnyEnemy",
            },
            {
                "index": 1,
                "id": "CARD:DEFEND_R",
                "name": "Defend",
                "cost": 1,
                "type": "Skill",
                "can_play": True,
                "target_type": "Self",
            },
        ],
        "enemies": [{"index": 0, "name": "Beetle", "hp": 12}],
    }
    actions = enumerate_legal_actions(state)
    assert {"action": "play_card", "card_index": 0, "card_id": "CARD:STRIKE_R", "card": "Strike", "target_type": "AnyEnemy", "target_index": 0, "target": "Beetle"} in actions
    assert {"action": "play_card", "card_index": 1, "card_id": "CARD:DEFEND_R", "card": "Defend", "target_type": "Self"} in actions
    assert {"action": "end_turn"} in actions


def test_solver_is_deterministic_and_beats_naive_first_playable(monkeypatch):
    scenario = parse_scenario(_base_scenario(solver={"max_depth": 1, "max_branches": 5, "workers": 2}))

    def fake_replay(_scenario, actions, **_kwargs):
        if any(a.get("card") == "Strike" for a in actions):
            return {"decision": "card_reward", "player": {"hp": 10, "block": 0}}
        return {
            "decision": "combat_play",
            "round": 1,
            "energy": 3,
            "player": {"hp": 10, "block": 0},
            "hand": [
                {"index": 0, "id": "CARD:DEFEND_R", "name": "Defend", "cost": 1, "type": "Skill", "can_play": True, "target_type": "Self"},
                {"index": 1, "id": "CARD:STRIKE_R", "name": "Strike", "cost": 1, "type": "Attack", "can_play": True, "target_type": "AnyEnemy"},
            ],
            "enemies": [{"index": 0, "name": "Beetle", "hp": 6}],
        }

    monkeypatch.setattr(combat_solver, "replay_actions", fake_replay)
    first = CombatSolver(scenario).solve()
    second = CombatSolver(scenario).solve()
    assert first["actions"] == second["actions"]
    assert first["victory"] is True
    assert first["actions"][0]["card"] == "Strike"


def test_solver_reports_limit_hit_for_too_small_depth(monkeypatch):
    scenario = parse_scenario(_base_scenario(solver={"max_depth": 0, "max_branches": 5, "workers": 1}))

    def fake_replay(_scenario, actions, **_kwargs):
        return {
            "decision": "combat_play",
            "round": 1,
            "energy": 3,
            "player": {"hp": 10, "block": 0},
            "hand": [{"index": 0, "id": "CARD:STRIKE_R", "name": "Strike", "cost": 1, "type": "Attack", "can_play": True, "target_type": "AnyEnemy"}],
            "enemies": [{"index": 0, "name": "Beetle", "hp": 6}],
        }

    monkeypatch.setattr(combat_solver, "replay_actions", fake_replay)
    result = CombatSolver(scenario).solve()
    assert result["status"] == "limit_hit"
    assert "max_depth" in result["limits_hit"]
