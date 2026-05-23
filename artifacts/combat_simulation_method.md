# Combat Simulation Method

This project's combat scenarios are not simulated by a Python reimplementation of Slay the Spire 2 combat. Python drives the real game engine through `Sts2Headless`, then searches over engine-produced states.

## Components

- `src/Sts2Headless/RunSimulator.cs`: owns the real run/combat lifecycle, enters encounters, applies actions, detects decision points, and serializes combat state.
- `src/Sts2Headless/Program.cs`: JSON command router used by the Python client.
- `python/headless_client.py`: starts and talks to the headless process.
- `python/scenario.py`: loads checked-in scenario JSON files.
- `python/combat_solver.py`: enumerates legal actions and searches deterministic combat branches.
- `python/solve_combat.py`: CLI for one or more scenario files.
- `python/visualize_combat_results.py`: renders solver JSON results as standalone HTML reports.

## Scenario Setup

A scenario JSON specifies:

- character, ascension, seed;
- player HP, max HP, gold, deck, relics, and potions;
- combat encounter ID, such as `BYRDONIS_ELITE`;
- optional deterministic setup like `enemy_hp`;
- solver limits and worker count.

Setup flow:

1. Python loads the scenario.
2. `HeadlessClient` starts `Sts2Headless`.
3. The headless engine creates a real run with the requested character and seed.
4. The player deck/relics/HP are configured through debug/test hooks.
5. The requested combat room is entered with the real encounter model.
6. Optional deterministic overrides, such as enemy HP, are applied.
7. The engine returns a serialized `combat_play` decision state.

For Byrdonis scenarios, `enemy_hp: [82]` matches the native engine HP for `BYRDONIS_ELITE`. Enemy intents, powers, Strength gain, attacks, card effects, draw/discard behavior, Burning Blood healing, and post-combat rewards still come from the engine.

## State Serialization

The headless state includes the fields needed for exact deterministic search:

- player HP, block, relics, powers, potions, and deck summary;
- current hand, card IDs, costs, target types, playability, and dynamic stats;
- energy and max energy;
- enemy HP, block, powers, intents, and attack damage;
- draw and discard pile IDs;
- character-specific deterministic fields, such as orbs, stars, and Osty;
- `combat_damage_taken`, tracked separately from end-of-combat healing.

`combat_damage_taken` is important because Burning Blood can increase final HP after combat. Exact objective ranking uses actual combat damage, not `starting_hp - ending_hp`.

## Exact Search

Exact mode repeatedly expands `combat_play` states.

At each state, the solver enumerates deterministic legal actions:

- play each playable non-status/non-curse card;
- include target choices for `AnyEnemy` cards;
- end turn.

Potion actions are intentionally not enumerated unless their deterministic behavior is supported. Scenarios with potions are marked unsupported for optimality claims.

Each child branch is evaluated by replaying the full action prefix through the real engine from the deterministic scenario start. This is slower than an in-memory Python simulator, but it keeps card effects, enemy behavior, relics, powers, and turn progression authoritative.

## Merging And Pruning

Exact mode remains sound by only using conservative reductions:

- Equivalent sibling actions are merged when card model ID, cost, type, target type, stats, and target match.
- Canonical state merging keeps combat damage taken, player HP/block/powers/potions, energy, unordered equivalent hand contents, draw/discard pile IDs, enemy HP/block/intents/powers, and character-specific deterministic fields.
- Branch-and-bound prunes only when a state cannot beat the current best proven victory by the exact objective.

The exact objective is:

1. minimize actual combat damage;
2. then minimize turns;
3. then minimize action count;
4. then deterministic action signature.

Initial greedy rollouts and optional incumbent actions may provide an upper bound, but they do not prove optimality. A solver result only claims optimality when exhaustive search finishes with `limits_hit: []` and no unsupported features.

## Parallelism

There are two levels of parallelism:

- Branch-level: one exact solve can replay child prefixes through multiple `Sts2Headless` worker processes.
- Scenario-level: `python/solve_combat.py` can solve multiple scenario files concurrently with `--scenario-workers`.

Example:

```bash
python3 python/solve_combat.py \
  scenarios/ironclad_byrdonis_baseline.json \
  scenarios/ironclad_byrdonis_bash_vulnerable_race.json \
  scenarios/ironclad_byrdonis_bash_defend_survival.json \
  scenarios/ironclad_byrdonis_shrug_draw_survival.json \
  --exact --json-only --scenario-workers 4
```

Single-scenario output is one JSON object. Multi-scenario output is a JSON list in input order.

## Result Semantics

Important exact statuses:

- `optimal_no_damage`: exhaustive search proved a zero-actual-damage victory is optimal.
- `infeasible_no_damage`: exhaustive search proved no zero-actual-damage victory exists and reports the best nonzero-damage line.
- `limit_hit`: timeout, depth, branch, worker, or other limit was hit; no optimality claim is valid.
- `unsupported`: unsupported mechanics were present, so no optimality claim is valid.

Required evidence for an optimality claim:

- `victory: true`;
- `limits_hit: []`;
- `unsupported_features: []`;
- replayable action list;
- enemy trace;
- state and branch counts;
- worker count;
- proof summary.

## Reports

Solver JSON can be rendered to HTML:

```bash
python3 python/solve_combat.py scenarios/ironclad_byrdonis_baseline.json --exact --json-only > /tmp/byrdonis.json
python3 python/visualize_combat_results.py \
  /tmp/byrdonis.json \
  -o artifacts/ironclad_byrdonis_baseline_strategy_visualizer.html \
  --title "Ironclad Byrdonis 82 HP Exact Strategy"
open artifacts/ironclad_byrdonis_baseline_strategy_visualizer.html
```

The visualizer ranks strategies by victory, actual combat damage, turns, action count, and score. It displays the chosen action line and enemy turn trace for inspection.

## Current Byrdonis Suite

The current checked-in Byrdonis suite uses native 82 HP and real `BYRDONIS_ELITE` behavior:

- `ironclad_byrdonis_baseline`: triple Bludgeon damage race.
- `ironclad_byrdonis_bash_vulnerable_race`: Bash setup into Bludgeon damage.
- `ironclad_byrdonis_bash_defend_survival`: low-HP line where Defend matters.
- `ironclad_byrdonis_shrug_draw_survival`: low-HP line where Shrug It Off's block/draw changes the optimal damage result.

The suite result JSON is `artifacts/ironclad_byrdonis_strategy_suite_results.json`, and the visual report is `artifacts/ironclad_byrdonis_strategy_suite_visualizer.html`.
