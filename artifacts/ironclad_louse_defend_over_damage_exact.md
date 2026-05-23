# Exact Combat Solve: ironclad_louse_defend_over_damage

Status: `optimal_no_damage`

- Victory: `True`
- Starting HP: `20`
- Ending HP: `26`
- Damage taken: `0`
- Turns: `3`
- Zero damage possible: `yes`
- Unique states expanded: `62`
- Branch evaluations: `179`
- Worker processes: `4`
- Limits hit: `[]`
- Unsupported features: `[]`

## Final Line

1. play_card Impervious[4] (turn 1)
2. end_turn (turn 1)
3. play_card Bash[0] -> enemy 0 (turn 2)
4. end_turn (turn 2)
5. play_card Bludgeon[0] -> enemy 0 (turn 3)

## Proof Summary

Exhaustive exact search enumerated every legal deterministic card play and end_turn action reachable from combat_play states, replaying each branch through the headless engine. Equivalent states were merged by a canonical key containing player HP/block/powers, energy, hand, enemy HP/block/intents/powers, and hidden draw/discard pile IDs. Branch-and-bound pruning discarded only states that could no longer beat the best proven win by the objective: lower actual HP loss, then fewer turns, then fewer actions. The best exhausted result takes zero damage, so it is optimal under the objective.

## Parallelism

The exact solver replayed independent branch prefixes through a pool of `4` separate `Sts2Headless` worker processes. Each branch evaluation reset, loaded the scenario, and replayed the prefix from the deterministic scenario start.

## Enemy Trace

```json
[
  {
    "turn": 1,
    "enemy_intents_before": [
      {
        "index": 0,
        "name": "Louse Progenitor",
        "intents": [
          {
            "type": "Attack",
            "damage": 9
          },
          {
            "type": "Debuff"
          }
        ],
        "intends_attack": true
      }
    ],
    "player_before": {
      "hp": 20,
      "block": 30
    },
    "player_after": {
      "hp": 20,
      "block": 0
    },
    "damage_taken": 0,
    "player_powers_changed": {
      "before": [],
      "after": [
        {
          "name": "Frail",
          "description": "While Frail, gain 25% less Block from cards.",
          "amount": 2
        }
      ]
    },
    "enemies_before": [
      {
        "index": 0,
        "name": "Louse Progenitor",
        "hp": 40,
        "block": 0,
        "powers": [
          {
            "name": "Curl Up",
            "description": "When damaged, rolls up and gains block. (Once per combat)",
            "amount": 14
          }
        ]
      }
    ],
    "enemies_after": [
      {
        "index": 0,
        "name": "Louse Progenitor",
        "hp": 40,
        "block": 0,
        "powers": [
          {
            "name": "Curl Up",
            "description": "When damaged, rolls up and gains block. (Once per combat)",
            "amount": 14
          }
        ]
      }
    ]
  },
  {
    "turn": 2,
    "enemy_intents_before": [
      {
        "index": 0,
        "name": "Louse Progenitor",
        "intents": [
          {
            "type": "Defend"
          },
          {
            "type": "Buff"
          }
        ],
        "intends_attack": false
      }
    ],
    "player_before": {
      "hp": 20,
      "block": 0
    },
    "player_after": {
      "hp": 20,
      "block": 0
    },
    "damage_taken": 0,
    "player_powers_changed": {
      "before": [
        {
          "name": "Frail",
          "description": "While Frail, gain 25% less Block from cards.",
          "amount": 2
        }
      ],
      "after": [
        {
          "name": "Frail",
          "description": "While Frail, gain 25% less Block from cards.",
          "amount": 1
        }
      ]
    },
    "enemies_before": [
      {
        "index": 0,
        "name": "Louse Progenitor",
        "hp": 32,
        "block": 14,
        "powers": [
          {
            "name": "Vulnerable",
            "description": "Vulnerable creatures take 50% more damage from Attacks.",
            "amount": 2
          }
        ]
      }
    ],
    "enemies_after": [
      {
        "index": 0,
        "name": "Louse Progenitor",
        "hp": 32,
        "block": 14,
        "powers": [
          {
            "name": "Vulnerable",
            "description": "Vulnerable creatures take 50% more damage from Attacks.",
            "amount": 1
          },
          {
            "name": "Strength",
            "description": "Strength adds additional damage to Attacks.",
            "amount": 5
          }
        ]
      }
    ]
  }
]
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
