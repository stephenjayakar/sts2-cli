# Goal: optimally solve `ironclad_beetle_basic`

Find and prove the optimal deterministic solution for the checked-in scenario:

```bash
python3 python/solve_combat.py scenarios/ironclad_beetle_basic.json
```

The current solver can find a winning line for this scenario, but it reports `limit_hit` because it uses bounded beam search and rollout scoring. This goal is to move beyond "a good winning line" and produce a defensible optimal result for this specific scenario.

## Target Scenario

Use `scenarios/ironclad_beetle_basic.json` as the primary target unless evidence shows the scenario file itself is invalid.

Current important setup:

- Character: `Ironclad`
- Encounter: `SHRINKER_BEETLE_WEAK`
- Starting HP: `65`
- Deck: `STRIKE_R`, `STRIKE_R`, `STRIKE_R`, `DEFEND_R`, `DEFEND_R`, `BASH`
- Relic: `BURNING_BLOOD`
- Draw order: `BASH`, `STRIKE_R`, `DEFEND_R`
- Objective: minimize HP loss, then win faster, then use deterministic tie breakers

There is a hypothesis that a zero-damage winning line may exist. Test that hypothesis directly and either prove it with replayable evidence or disprove it by exhaustive search evidence.

## Required Outcome

Produce a result for `ironclad_beetle_basic` with one of these statuses:

- `optimal`: the full deterministic action space relevant to the scenario was exhausted and the chosen line is proven best under the objective.
- `optimal_no_damage`: same as `optimal`, and the proven best result takes zero damage.
- `infeasible_no_damage`: exhaustive evidence proves no zero-damage win exists, and the report gives the true optimal nonzero-damage line.

Do not report `optimal` if any branch, depth, beam, timeout, worker, or unsupported-action limit was hit.

## Scope

Implement an exact solver mode for this scenario.

Required:

- Add an exhaustive or branch-and-bound search mode that can prove optimality for deterministic combat scenarios.
- Keep the real headless game engine as the source of truth for state transitions.
- Use process-level parallelism for speed:
  - multiple independent `Sts2Headless` worker processes are allowed and encouraged;
  - do not run multiple active combats inside one `RunSimulator`;
  - each worker must reset/load/replay safely before evaluating a branch.
- Avoid beam pruning in exact mode.
- Do not use rollout-scored lines as proof of optimality unless the rollout actions are also included in the explicitly explored search tree.
- Enumerate all legal deterministic actions from each `combat_play` state:
  - playable cards in hand;
  - target choices for `target_type == "AnyEnemy"`;
  - `end_turn`;
  - deterministic potion actions only if their determinism can be proven from engine state or model data.
- Prune only when the pruning rule is sound and documented.
- Add reliable state keys or equivalent proof accounting so duplicate states can be merged without losing optimality.
- Preserve replayability: the final action list must replay from the scenario to the reported final state.

## Performance Direction

The exact search should be as fast as practical, but correctness comes first.

Recommended strategy:

1. Create or reuse a clean pre-combat scenario checkpoint if it is faster than replaying Neow/setup every time.
2. Keep a pool of headless worker processes alive.
3. Dispatch branch prefixes to workers in parallel.
4. Replay each prefix from a clean scenario state.
5. Record the resulting JSON state and enumerate exact next actions.
6. Use a canonical combat state key to avoid expanding equivalent states repeatedly.
7. Use branch-and-bound only with safe bounds, for example:
   - if the player is dead, terminal loss;
   - if current HP loss already exceeds the best proven winning HP loss, prune;
   - if action depth exceeds a documented hard safety ceiling needed only to avoid engine loops, report the ceiling as a limit instead of claiming optimal.

If process startup or reset dominates runtime, improve the worker/client architecture rather than shrinking the search in a way that loses the optimality proof.

## Enemy Trace Report

Extend the report or add an artifact so the chosen line shows what the enemy did.

At minimum, for every player `end_turn`, record:

- enemy intents before the end turn;
- player HP and block before enemy actions;
- player HP and block after enemy actions;
- inferred damage taken;
- any player powers/debuffs added or changed when visible in JSON state;
- enemy HP/block before and after the turn.

This can be implemented by replaying the final solution with tracing enabled after the solver finds/proves it.

## Output Requirements

The optimal solve output must include:

- scenario name;
- status (`optimal`, `optimal_no_damage`, or `infeasible_no_damage`);
- whether victory is true;
- starting HP;
- ending HP;
- damage taken;
- turns;
- score;
- chosen action list;
- enemy trace;
- number of unique states expanded;
- number of branch evaluations;
- worker count;
- proof summary explaining why optimality is claimed;
- `limits_hit: []`;
- unsupported features list, which must be empty for an optimality claim.

Also write a Markdown artifact under `artifacts/` summarizing:

- the final optimal line;
- whether zero damage is possible;
- how many states/branches were explored;
- how parallelism was used;
- commands run to verify replay and tests.

## Acceptance Criteria

- `python3 python/solve_combat.py scenarios/ironclad_beetle_basic.json --exact` or an equivalent documented command completes.
- The result has `limits_hit: []`.
- The result does not use `beam_width` or rollout-only scoring for the proof.
- The final action list replays and reaches the reported final decision, HP, and victory state.
- Running the exact solve twice produces the same optimal action list and proof metrics, or clearly explains any deterministic tie-breaking that changes only among equally optimal lines.
- The report includes enemy actions/intent trace for the chosen line.
- If zero damage is possible, the reported optimal line takes zero damage.
- If zero damage is impossible, the artifact explains why the exhaustive search proves that.
- Existing tests still pass.
- Because this changes solver behavior, run:

```bash
~/.dotnet-arm64/dotnet build src/Sts2Headless/Sts2Headless.csproj
python3 -m pytest -q
for char in Ironclad Silent Defect Regent Necrobinder; do
    STS2_GAME_DIR="$HOME/Library/Application Support/Steam/steamapps/common/Slay the Spire 2/SlayTheSpire2.app/Contents/Resources/data_sts2_macos_arm64" python3 python/play_full_run.py 5 "$char" 2>&1 | grep -E "Wins|Completed"
done
```

Use `dotnet build` if `~/.dotnet-arm64/dotnet` is unavailable, but record the substitution in the final report.

## Non-Goals

- Do not build a general full-run planner.
- Do not claim optimality for scenarios with unsupported random effects.
- Do not replace the game engine with a Python combat simulator.
- Do not optimize for localized text or card descriptions; use model IDs and JSON state.

