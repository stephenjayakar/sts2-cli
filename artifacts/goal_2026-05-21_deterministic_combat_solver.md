# Goal: deterministic combat scenario solver

Build a first usable interface for defining a Slay the Spire 2 combat scenario, running many deterministic candidate play lines against the real headless game engine, and reporting the best line found.

This is not expected to solve the full game. The first target is a narrow, testable combat solver for deterministic situations: known character/deck/relics/potions, known encounter, fixed seed, fixed draw order when requested, and card/potion actions whose outcomes are deterministic enough to replay.

## Existing Context

The repo already exposes a JSON protocol through `src/Sts2Headless/Program.cs` and `src/Sts2Headless/RunSimulator.cs`.

Useful existing commands:

- `start_run`: starts a seeded run for a character and ascension.
- `set_player`: can set hp, max hp, gold, relics, deck, and potions.
- `enter_room`: can directly enter a combat encounter by id.
- `set_draw_order`: can reorder the current combat draw pile.
- `action`: supports `play_card`, `end_turn`, `use_potion`, and other game decisions.
- `write_continue_save` / `load_save`: can serialize and reload native game saves.

The process currently appears to hold one active run at a time. Treat multi-game solving as process-level parallelism first: spawn one headless process per worker or branch, load/create the same scenario in each worker, and compare outcomes outside the engine process. Do not try to run multiple active games inside one `RunSimulator` until a safer engine-level snapshot design exists.

## Desired User Workflow

A user should be able to write a scenario file such as:

```json
{
  "name": "ironclad_beetle_basic",
  "character": "Ironclad",
  "ascension": 0,
  "seed": "scenario_ironclad_beetle_basic",
  "player": {
    "hp": 65,
    "max_hp": 80,
    "gold": 99,
    "deck": ["STRIKE_R", "STRIKE_R", "STRIKE_R", "DEFEND_R", "DEFEND_R", "BASH"],
    "relics": ["BURNING_BLOOD"],
    "potions": []
  },
  "combat": {
    "encounter": "SHRINKER_BEETLE_WEAK",
    "draw_order": ["BASH", "STRIKE_R", "DEFEND_R"]
  },
  "solver": {
    "max_depth": 40,
    "max_branches": 2000,
    "workers": 4,
    "objective": "minimize_hp_loss_then_win_fast"
  }
}
```

Then run:

```bash
python3 python/solve_combat.py scenarios/ironclad_beetle_basic.json
```

And receive machine-readable JSON plus a compact human summary:

```json
{
  "scenario": "ironclad_beetle_basic",
  "status": "solved",
  "victory": true,
  "starting_hp": 65,
  "ending_hp": 62,
  "damage_taken": 3,
  "turns": 2,
  "score": 999697,
  "actions": [
    {"turn": 1, "action": "play_card", "card": "Bash", "card_index": 0, "target_index": 0},
    {"turn": 1, "action": "play_card", "card": "Strike", "card_index": 0, "target_index": 0},
    {"turn": 1, "action": "end_turn"},
    {"turn": 2, "action": "play_card", "card": "Strike", "card_index": 0, "target_index": 0}
  ],
  "final_decision": "card_reward",
  "states_evaluated": 128,
  "limits_hit": []
}
```

## Scope For The First Implementation

Implement a minimal but real solver loop that uses the existing headless engine as the source of truth.

Required:

- Add a scenario schema and loader.
- Add example scenario files under `scenarios/`.
- Add a Python CLI, probably `python/solve_combat.py`.
- Create scenario setup by calling `start_run`, skipping Neow/map flow as needed or using the existing test/debug commands, then `set_player`, `enter_room`, and optional `set_draw_order`.
- Enumerate legal deterministic combat actions from each `combat_play` state:
  - playable cards in hand;
  - target choices for cards with `target_type == "AnyEnemy"`;
  - `end_turn`;
  - optionally deterministic potion use only when target and effect are not random.
- Search candidate lines with a bounded algorithm:
  - start with BFS, DFS with pruning, beam search, or another simple deterministic search;
  - make the algorithm pluggable enough that MCTS can be added later;
  - enforce `max_depth`, `max_branches`, timeout, and worker limits.
- Score outcomes in a deterministic, explainable way:
  - winning is always better than dying;
  - among wins, prefer less HP lost;
  - then fewer turns/actions;
  - then more remaining block/energy only as tie breakers if useful.
- Emit structured result JSON containing actions, final state summary, metrics, limits hit, and errors.
- Support multiple concurrent branches by spawning independent headless processes. Keep worker count configurable and default conservative.

Explicitly out of scope for the first pass:

- Full-run pathing, rewards, shops, events, and long-term deck-building decisions.
- Random card generation, random potion outcomes, random target effects, or anything that cannot be replayed deterministically from the scenario.
- Perfect optimality claims when branch limits or timeouts are hit.
- In-process engine cloning unless the save/load approach proves inadequate and the codebase clearly supports a safer snapshot API.

## Important Design Constraints

- Use the real game engine for state transitions. Do not reimplement card effects in Python.
- Treat the JSON decision state as the public solver interface.
- Preserve deterministic replay: every action in the reported solution must be runnable again from the same scenario and reach the same combat result.
- Keep scenario files stable and readable. Prefer model ids for setup fields (`STRIKE_R`, `BURNING_BLOOD`, `SHRINKER_BEETLE_WEAK`) and localized display names only in output.
- Avoid relying on hand card indices across states except for the immediate next action. Store both the action index used and the card identity/name for reporting.
- Handle errors from invalid cards, unknown encounters, and unsupported random effects with clear messages.

## Suggested Architecture

Add a small Python package/module structure:

- `python/scenario.py`
  - validates and normalizes scenario JSON;
  - exposes a typed-ish dict/dataclass representation;
  - reports missing/unknown required fields clearly.
- `python/headless_client.py`
  - wraps stdin/stdout JSON communication with `Sts2Headless`;
  - supports start, send action, close, and maybe load/save helpers;
  - can be reused by tests and future tools.
- `python/combat_solver.py`
  - owns action enumeration, branch expansion, scoring, and result selection;
  - keeps algorithm choices isolated behind a simple interface.
- `python/solve_combat.py`
  - CLI entrypoint;
  - loads scenario;
  - runs the solver;
  - prints result JSON and optional human summary.

If process startup is too slow for branch expansion, first make correctness work with re-creating the scenario per branch. Then consider checkpoints:

1. Create the scenario once.
2. Save a checkpoint before combat or at deterministic branch points if supported.
3. For each branch worker, load the checkpoint and replay the branch action prefix.

Do not assume `write_continue_save` can save mid-combat until verified. Current implementation rolls non-map rooms back to a pre-room checkpoint, which may still be useful for scenario setup but not for arbitrary mid-combat branch cloning.

## Solver Strategy For Milestone 1

Use an explicit search tree over legal actions.

State identity can initially be action-prefix based. More advanced transposition detection can come later after there is a reliable canonical state key.

Recommended first algorithm:

1. Maintain a priority queue or beam of partial action lines.
2. For each line, create/load the scenario, replay the line, and inspect the resulting decision.
3. If combat ended, score the terminal outcome.
4. If still in `combat_play`, enumerate next legal actions.
5. Prune obviously useless actions:
   - unplayable cards;
   - status/curse cards unless marked playable and useful by the engine;
   - duplicate actions that play equivalent same-name cards against the same target when the immediate state appears identical;
   - continuing past max depth/branch limits.
6. Return the best terminal line, or the best partial line with `status: "limit_hit"` if no terminal line was found.

This is intentionally simple. Once scenario setup and replay are reliable, add MCTS/rollouts or policy-guided beam ordering.

## Acceptance Criteria

- `python3 python/solve_combat.py <scenario.json>` runs a deterministic combat scenario end to end.
- The solver can evaluate at least two different candidate play lines for a simple combat.
- The result includes:
  - victory/death/limit status;
  - starting and ending HP;
  - damage taken;
  - turns/actions;
  - chosen action list;
  - states evaluated;
  - any limits hit or unsupported features.
- Running the same scenario twice with the same seed and draw order produces the same chosen action list and outcome.
- At least one test scenario demonstrates that the solver chooses a better line than the naive first-playable-card policy.
- Existing combat tests still pass.

## Tests To Add

Add focused tests rather than a huge regression suite for the first pass:

- Scenario loader rejects missing `character`, missing `combat.encounter`, and malformed deck/relic/potion arrays.
- Scenario setup reaches `combat_play` for a known encounter.
- Legal action enumeration includes playable targeted attacks, playable self cards, and `end_turn`.
- Solver output is deterministic for a fixture scenario.
- Solver reports `limit_hit` instead of crashing when `max_depth` or `max_branches` is too small.

Run at least:

```bash
~/.dotnet-arm64/dotnet build src/Sts2Headless/Sts2Headless.csproj
pytest tests/test_combat.py
pytest tests/test_save_load.py
```

If broader behavior is touched, run the full existing pytest suite and the regression command documented in `CLAUDE.md`.

## Open Questions To Resolve While Implementing

- Which card/relic/potion ids are the most stable public identifiers for scenario authors?
- Can the engine serialize an exact mid-combat state, or only a pre-room/native run checkpoint?
- Should scenario setup skip Neow through normal actions or add a cleaner debug command for direct combat setup?
- What random effects are detectable from JSON state alone, and how should unsupported actions be marked?
- What output format is best for downstream agents: one JSON object only, JSONL trace, or both?

## Non-Goals

- Do not claim global optimality unless the full deterministic search space was actually exhausted.
- Do not build a custom combat simulator.
- Do not add UI before the CLI and JSON output are reliable.
- Do not make solver policy depend on localized card text.
