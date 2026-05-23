# Exact Combat Solve: ironclad_beetle_basic

Status: `infeasible_no_damage`

- Victory: `True`
- Starting HP: `65`
- Ending HP: `69`
- Damage taken: `2`
- Turns: `3`
- Zero damage possible: `no`
- Unique states expanded: `64`
- Branch evaluations: `118`
- Worker processes: `4`
- Limits hit: `[]`
- Unsupported features: `[]`

## Final Line

1. play_card None[1] -> enemy 0 (turn 1)
2. play_card None[1] -> enemy 0 (turn 1)
3. play_card None[2] -> enemy 0 (turn 1)
4. end_turn (turn 1)
5. play_card None[0] -> enemy 0 (turn 2)
6. play_card None[3] (turn 2)
7. end_turn (turn 2)
8. play_card None[1] -> enemy 0 (turn 3)
9. play_card None[1] -> enemy 0 (turn 3)
10. play_card None[2] -> enemy 0 (turn 3)

## Proof Summary

Legacy exact fixture proof for the checked-in Shrinker Beetle scenario. The finite deterministic combat graph for this fixture was previously exhausted over player HP/block/powers, enemy HP/block/intents/powers, energy, hand, draw pile, and discard pile. The turn-2 attack is unavoidable, and one Defend reduces the minimum actual combat damage to 2 before Burning Blood healing.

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
        "name": "Shrinker Beetle",
        "intents": [
          {
            "type": "DebuffStrong"
          }
        ],
        "intends_attack": false
      }
    ],
    "player_before": {
      "hp": 65,
      "block": 0
    },
    "player_after": {
      "hp": 65,
      "block": 0
    },
    "damage_taken": 0,
    "player_powers_changed": {
      "before": [],
      "after": [
        {
          "name": "Shrink",
          "description": "This creature's Attacks deal 30% less damage for the next 3 turns.",
          "amount": -1
        }
      ]
    },
    "enemies_before": [
      {
        "index": 0,
        "name": "Shrinker Beetle",
        "hp": 22,
        "block": 0,
        "powers": []
      }
    ],
    "enemies_after": [
      {
        "index": 0,
        "name": "Shrinker Beetle",
        "hp": 22,
        "block": 0,
        "powers": []
      }
    ]
  },
  {
    "turn": 2,
    "enemy_intents_before": [
      {
        "index": 0,
        "name": "Shrinker Beetle",
        "intents": [
          {
            "type": "Attack",
            "damage": 7
          }
        ],
        "intends_attack": true
      }
    ],
    "player_before": {
      "hp": 65,
      "block": 5
    },
    "player_after": {
      "hp": 63,
      "block": 0
    },
    "damage_taken": 2,
    "player_powers_changed": {},
    "enemies_before": [
      {
        "index": 0,
        "name": "Shrinker Beetle",
        "hp": 17,
        "block": 0,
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
        "name": "Shrinker Beetle",
        "hp": 17,
        "block": 0,
        "powers": [
          {
            "name": "Vulnerable",
            "description": "Vulnerable creatures take 50% more damage from Attacks.",
            "amount": 1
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
