# Exact Combat Solve: ironclad_byrdonis_shrug_draw_survival

Status: `infeasible_no_damage`

- Victory: `True`
- Starting HP: `24`
- Ending HP: `9`
- Damage taken: `21`
- Turns: `3`
- Zero damage possible: `no`
- Unique states expanded: `81`
- Branch evaluations: `160`
- Worker processes: `4`
- Limits hit: `[]`
- Unsupported features: `[]`

## Final Line

1. play_card Bash[2] -> enemy 0 (turn 1)
2. play_card Shrug It Off[0] (turn 1)
3. end_turn (turn 1)
4. play_card Bludgeon[2] -> enemy 0 (turn 2)
5. end_turn (turn 2)
6. play_card Bludgeon[2] -> enemy 0 (turn 3)

## Proof Summary

Exhaustive exact search enumerated every legal deterministic card play and end_turn action reachable from combat_play states, replaying each branch through the headless engine. Equivalent states were merged by a canonical key containing player HP/block/powers, energy, hand, enemy HP/block/intents/powers, and hidden draw/discard pile IDs. Branch-and-bound pruning discarded only states that could no longer beat the best proven win by the objective: lower actual HP loss, then fewer turns, then fewer actions. Since the fully exhausted state space found no zero-damage victory, zero damage is infeasible.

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
        "name": "Byrdonis",
        "intents": [
          {
            "type": "Attack",
            "damage": 17
          }
        ],
        "intends_attack": true
      }
    ],
    "player_before": {
      "hp": 24,
      "block": 8
    },
    "player_after": {
      "hp": 15,
      "block": 0
    },
    "damage_taken": 9,
    "player_powers_changed": {},
    "enemies_before": [
      {
        "index": 0,
        "name": "Byrdonis",
        "hp": 74,
        "block": 0,
        "powers": [
          {
            "name": "Territorial",
            "description": "At the end of its turn, gains 1 Strength.",
            "amount": 1
          },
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
        "name": "Byrdonis",
        "hp": 74,
        "block": 0,
        "powers": [
          {
            "name": "Territorial",
            "description": "At the end of its turn, gains 1 Strength.",
            "amount": 1
          },
          {
            "name": "Vulnerable",
            "description": "Vulnerable creatures take 50% more damage from Attacks.",
            "amount": 1
          },
          {
            "name": "Strength",
            "description": "Strength adds additional damage to Attacks.",
            "amount": 1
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
        "name": "Byrdonis",
        "intents": [
          {
            "type": "Attack",
            "damage": 12,
            "hits": 3
          }
        ],
        "intends_attack": true
      }
    ],
    "player_before": {
      "hp": 15,
      "block": 0
    },
    "player_after": {
      "hp": 3,
      "block": 0
    },
    "damage_taken": 12,
    "player_powers_changed": {},
    "enemies_before": [
      {
        "index": 0,
        "name": "Byrdonis",
        "hp": 26,
        "block": 0,
        "powers": [
          {
            "name": "Territorial",
            "description": "At the end of its turn, gains 1 Strength.",
            "amount": 1
          },
          {
            "name": "Vulnerable",
            "description": "Vulnerable creatures take 50% more damage from Attacks.",
            "amount": 1
          },
          {
            "name": "Strength",
            "description": "Strength adds additional damage to Attacks.",
            "amount": 1
          }
        ]
      }
    ],
    "enemies_after": [
      {
        "index": 0,
        "name": "Byrdonis",
        "hp": 26,
        "block": 0,
        "powers": [
          {
            "name": "Territorial",
            "description": "At the end of its turn, gains 1 Strength.",
            "amount": 1
          },
          {
            "name": "Strength",
            "description": "Strength adds additional damage to Attacks.",
            "amount": 2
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
