# Goal: exact solver for meaningful Byrdonis combat

Make the deterministic exact combat solver prove an optimal Ironclad line for a meaningful `BYRDONIS_ELITE` scenario without timing out.

This follows the harder-combat scenario work summarized in:

```text
artifacts/goal_2026-05-22_harder_ironclad_exact_scenarios.md
```

## Problem

The current exact solver can solve small Byrdonis setups, but harder Byrdonis probes can still time out or require tuning the enemy so low that the result is not useful. A zero-damage Byrdonis proof is especially suspicious unless Byrdonis genuinely never gets a meaningful attack through.

We need a Byrdonis scenario that is hard enough to exercise the enemy's real later-combat behavior and still finishes with a sound exact optimality claim.

## Target Scenario

Create or update one checked-in Ironclad scenario under `scenarios/` focused on `BYRDONIS_ELITE`.

Required properties:

- Uses the real headless game engine for all state transitions.
- Uses `BYRDONIS_ELITE` with real enemy intents, powers, and turn progression.
- Is not a trivial turn-1 kill.
- Byrdonis must get at least one meaningful attack opportunity.
- The result should take nonzero actual combat damage unless exhaustive proof shows a realistic zero-damage line.
- The scenario should include enough duplicate or near-duplicate card choices to exercise exact solver state merging or deterministic tie-breaking.
- Enemy HP overrides are allowed only as deterministic scenario setup, and must be justified in the artifact. Do not tune HP so low that the scenario stops testing Byrdonis.

## Required Outcome

`python3 python/solve_combat.py scenarios/<byrdonis-scenario>.json --exact` must return one of:

- `optimal`: full deterministic action space exhausted and the chosen line is proven best.
- `optimal_no_damage`: same as `optimal`, and the proven line takes zero actual combat damage.
- `infeasible_no_damage`: exhaustive evidence proves no zero-actual-damage win exists, and the report gives the true optimal nonzero-damage line.

Do not claim optimality if any branch, depth, beam, timeout, worker, unsupported-action, or safety limit is hit.

Required output fields:

- scenario name;
- status;
- victory;
- starting HP;
- ending HP;
- actual combat damage taken, separate from Burning Blood or other end-of-combat healing;
- turns;
- score;
- chosen replayable action list;
- enemy trace;
- unique states expanded;
- branch evaluations;
- worker count;
- proof summary;
- `limits_hit: []`;
- unsupported features list, empty for optimality claims.

## Solver Work

Improve exact mode enough that the Byrdonis scenario completes without hiding behind a scenario-specific proof path.

Investigate and implement safe speedups as needed:

1. Better canonical state merging for equivalent cards and piles.
2. Sound branch-and-bound by the exact objective: actual damage, then turns, then action count, then deterministic action signature.
3. Worker-level improvements so child actions can be evaluated in parallel without ordered-result head-of-line blocking.
4. Reliable timeout handling that returns `limit_hit` instead of hanging.
5. Checkpoint/load or parent-state worker protocols only if they preserve exact proof validity.

Every pruning rule used for an optimality claim must be documented and defensible.

## Parallelism

Support both:

- branch-level parallelism inside one exact solve; and
- scenario-level parallelism for running multiple scenario files at once.

The scenario-level CLI should keep single-scenario output backward-compatible, while multi-scenario invocations may return a list.

## Artifact

Write a Markdown artifact under `artifacts/` summarizing the Byrdonis solve:

- scenario file added or updated;
- why the scenario is meaningful and not trivial;
- final optimal line;
- whether zero actual damage is possible;
- enemy trace summary;
- state and branch counts;
- parallelism used;
- pruning rules used;
- solver limitations discovered;
- verification commands and results.

## Acceptance Criteria

- A meaningful Byrdonis scenario is checked in under `scenarios/`.
- `python3 python/solve_combat.py <scenario> --exact` completes with `limits_hit: []`.
- The solve is deterministic across two runs, or the artifact explains deterministic tie-breaking among equivalent optimal lines.
- The final action list replays to the reported final decision, HP, victory state, actual combat damage, and enemy trace.
- Existing exact scenarios still work, including:
  - `scenarios/ironclad_beetle_basic.json`
  - `scenarios/ironclad_louse_defend_over_damage.json`
  - `scenarios/ironclad_louse_turn4_duplicates.json`
- Existing tests still pass.
- Because this changes solver behavior, run:

```bash
dotnet build src/Sts2Headless/Sts2Headless.csproj
python3 -m pytest -q
for char in Ironclad Silent Defect Regent Necrobinder; do
    STS2_GAME_DIR="$HOME/Library/Application Support/Steam/steamapps/common/Slay the Spire 2/SlayTheSpire2.app/Contents/Resources/data_sts2_macos_arm64" python3 python/play_full_run.py 5 "$char" 2>&1 | grep -E "Wins|Completed"
done
```

Use `~/.dotnet-arm64/dotnet build` if that binary is available; otherwise use `dotnet build` and record the substitution.

## Non-Goals

- Do not build a full-run planner.
- Do not replace the engine with a Python combat simulator for proof.
- Do not claim optimality for random or unsupported effects.
- Do not accept a trivial zero-damage Byrdonis setup as the final target.
- Do not optimize localized text or descriptions; use model IDs and JSON state.
