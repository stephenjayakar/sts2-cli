# Combat Solver Observed Solutions

This note records solver runs observed while implementing `goal.md`. These are empirical results from the real headless engine, not hand-simulated combat.

## `ironclad_beetle_basic`

Scenario file: `scenarios/ironclad_beetle_basic.json`

Observed command:

```bash
python3 python/solve_combat.py scenarios/ironclad_beetle_basic.json --json-only
```

Observed outcome:

- Status: `limit_hit`
- Victory: `true`
- Final decision: `card_reward`
- Starting HP: `65`
- Ending HP: `64`
- Damage taken: `1`
- Turns: `3`
- States evaluated: `21`
- Branches started: `20`
- Limits hit: `beam_width`, `max_branches`

Observed winning action line:

```json
[
  {
    "turn": 1,
    "action": "play_card",
    "card": "Strike",
    "card_id": "CARD.STRIKE_IRONCLAD",
    "card_index": 1,
    "target_index": 0,
    "target": "Shrinker Beetle"
  },
  {
    "turn": 1,
    "action": "play_card",
    "card": "Strike",
    "card_id": "CARD.STRIKE_IRONCLAD",
    "card_index": 1,
    "target_index": 0,
    "target": "Shrinker Beetle"
  },
  {
    "turn": 1,
    "action": "play_card",
    "card": "Strike",
    "card_id": "CARD.STRIKE_IRONCLAD",
    "card_index": 2,
    "target_index": 0,
    "target": "Shrinker Beetle"
  },
  {
    "turn": 1,
    "action": "end_turn"
  },
  {
    "turn": 2,
    "action": "play_card",
    "card": "Bash",
    "card_id": "CARD.BASH",
    "card_index": 0,
    "target_index": 0,
    "target": "Shrinker Beetle"
  },
  {
    "turn": 2,
    "action": "play_card",
    "card": "Strike",
    "card_id": "CARD.STRIKE_IRONCLAD",
    "card_index": 0,
    "target_index": 0,
    "target": "Shrinker Beetle"
  },
  {
    "turn": 2,
    "action": "end_turn"
  },
  {
    "turn": 3,
    "action": "play_card",
    "card": "Bash",
    "card_id": "CARD.BASH",
    "card_index": 3,
    "target_index": 0,
    "target": "Shrinker Beetle"
  },
  {
    "turn": 3,
    "action": "play_card",
    "card": "Strike",
    "card_id": "CARD.STRIKE_IRONCLAD",
    "card_index": 1,
    "target_index": 0,
    "target": "Shrinker Beetle"
  }
]
```

Replay verification:

- Replaying this emitted action list from the same scenario reached `card_reward`.
- Replayed ending HP was `64`, matching the solver output.
- Running the scenario twice with the same seed and draw order produced the same action list and same outcome.

Important interpretation:

- The status is `limit_hit` because the configured search budget is intentionally bounded and hit both `beam_width` and `max_branches`.
- The result is still a valid winning line, but it is not a global optimality claim.

## `quick_probe`

This was a temporary probe scenario used to test smaller decks and solver speed. It used:

- Character: `Ironclad`
- Encounter: `SHRINKER_BEETLE_WEAK`
- Deck: `BASH`, four `STRIKE_R`
- Starting HP: `65`
- Solver budget: `max_depth=8`, `max_branches=20`, `workers=4`, `beam_width=8`

Observed outcome:

- Status: `limit_hit`
- Victory: `true`
- Final decision: `card_reward`
- Ending HP: `64`
- Damage taken: `1`
- Turns: `3`
- States evaluated: `21`
- Branches started: `20`
- Limits hit: `max_branches`, `beam_width`

Observed winning action line:

```json
[
  {"turn": 1, "action": "play_card", "card": "Bash", "card_index": 0, "target_index": 0},
  {"turn": 1, "action": "play_card", "card": "Strike", "card_index": 0, "target_index": 0},
  {"turn": 1, "action": "end_turn"},
  {"turn": 2, "action": "play_card", "card": "Bash", "card_index": 4, "target_index": 0},
  {"turn": 2, "action": "play_card", "card": "Strike", "card_index": 0, "target_index": 0},
  {"turn": 2, "action": "end_turn"},
  {"turn": 3, "action": "play_card", "card": "Bash", "card_index": 2, "target_index": 0}
]
```

This run was useful because it confirmed the rollout-assisted solver could find a winning line quickly with a small branch budget.

## Early Limit-Hit Smoke Run

An intentionally tiny smoke run used `max_depth=1` and `max_branches=1`.

Observed outcome:

- Status: `limit_hit`
- Victory: `false`
- States evaluated: `2`
- Branches started: `1`
- Limits hit: `max_branches`, `max_depth`

Observed partial line:

```json
[
  {
    "turn": 1,
    "action": "play_card",
    "card": "Defend",
    "card_id": "CARD.DEFEND_IRONCLAD",
    "card_index": 0,
    "target_type": "Self"
  }
]
```

This confirmed that small budgets report `limit_hit` instead of crashing or claiming a solved result.

