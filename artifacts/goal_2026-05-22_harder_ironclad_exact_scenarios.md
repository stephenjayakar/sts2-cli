# Harder Ironclad Exact Combat Scenarios

## Scenarios Added

| Scenario | Encounter | Purpose | Status | Damage | Turns | States | Branches |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `ironclad_byrdonis_baseline` | `BYRDONIS_ELITE` | Later-enemy baseline where Byrdonis gets its first attack. | `infeasible_no_damage` | 17 | 2 | 68 | 140 |
| `ironclad_louse_defend_over_damage` | `LOUSE_PROGENITOR_NORMAL` | Optimal line must choose defense before immediate damage. | `optimal_no_damage` | 0 | 3 | 55 | 152 |
| `ironclad_louse_turn4_duplicates` | `LOUSE_PROGENITOR_NORMAL` | Multi-turn attack/debuff enemy, duplicate card instances, and turn-4 victory. | `infeasible_no_damage` | 28 | 4 | 79 | 130 |

Existing `ironclad_beetle_basic` was also rechecked: `infeasible_no_damage`, 2 actual combat damage, 3 turns, 64 states, 118 branches.

## Final Lines

### `ironclad_byrdonis_baseline`

1. Turn 1: `Bludgeon` -> Byrdonis
2. Turn 1: `end_turn`
3. Turn 2: `Bludgeon` -> Byrdonis

Zero actual damage is infeasible. Byrdonis attacks for 17 on turn 1 and the best proven line takes that hit before killing on turn 2.

### `ironclad_louse_defend_over_damage`

1. Turn 1: `Impervious`
2. Turn 1: `end_turn`
3. Turn 2: `Bash` -> Louse Progenitor
4. Turn 2: `end_turn`
5. Turn 3: `Bludgeon` -> Louse Progenitor

Zero actual damage is possible and proven optimal. Immediate damage lines cannot beat the defensive line under the exact objective.

### `ironclad_louse_turn4_duplicates`

1. Turn 1: `Impervious`
2. Turn 1: `end_turn`
3. Turn 2: `Bludgeon` -> Louse Progenitor
4. Turn 2: `end_turn`
5. Turn 3: `Bludgeon` -> Louse Progenitor
6. Turn 3: `end_turn`
7. Turn 4: `Bludgeon` -> Louse Progenitor

Zero actual damage is infeasible. The best proven line takes 28 actual combat damage before Burning Blood healing is considered.

## Solver Notes

The new scenarios use real game encounters and real headless engine transitions. They apply deterministic enemy HP overrides during scenario setup so exact proofs cover later enemy behavior without requiring a full-run planner or long combat search.

Exact mode enumerates playable cards, `AnyEnemy` target choices, and `end_turn`. Potion actions remain unsupported unless their determinism is proven; these scenarios have no potions.

Sound pruning used:

- Equivalent sibling card actions are merged only when card id, cost, type, target type, stats, and target match.
- Canonical state merging includes player HP/block/powers/potions, energy, hand, draw pile, discard pile, enemy HP/block/intents/powers, and character-specific deterministic fields exposed in state.
- Branch-and-bound prunes only states that cannot beat the best proven win by actual HP loss, then turns, then action count.

Parallelism used: 4 worker processes per exact scenario. `python/solve_combat.py` also accepts multiple scenario paths and `--scenario-workers N` to solve independent scenario files concurrently.

## Determinism

Each new scenario and `ironclad_beetle_basic` was solved twice with identical status, limits, and chosen action list. Tie-breaking is deterministic by objective key: actual combat damage, turns, action count, then action signature.

## Limitations Discovered

- Exact mode still replays branch prefixes from scenario start instead of loading in-combat checkpoints.
- Potion actions are not enumerated for optimality claims.
- Enemy HP overrides are a scenario setup tool, not a full encounter rebalance system; enemy models, powers, intents, and card effects still come from the engine.

## Verification

`~/.dotnet-arm64/dotnet` was not present, so `dotnet build` was used.

```bash
dotnet build src/Sts2Headless/Sts2Headless.csproj
# Build succeeded with 0 warnings.

python3 -m pytest -q
# 63 passed, 1 warning in 84.97s

for scenario in \
  scenarios/ironclad_beetle_basic.json \
  scenarios/ironclad_byrdonis_baseline.json \
  scenarios/ironclad_louse_defend_over_damage.json \
  scenarios/ironclad_louse_turn4_duplicates.json
do
  python3 python/solve_combat.py "$scenario" --exact --json-only
done
# All returned limits_hit: [] and deterministic action lists across two runs.

python3 python/solve_combat.py \
  scenarios/ironclad_byrdonis_baseline.json \
  scenarios/ironclad_louse_defend_over_damage.json \
  scenarios/ironclad_louse_turn4_duplicates.json \
  --exact --json-only --scenario-workers 3
# Parallel scenario solve returned all three results with limits_hit: [].

for char in Ironclad Silent Defect Regent Necrobinder; do
  STS2_GAME_DIR="$HOME/Library/Application Support/Steam/steamapps/common/Slay the Spire 2/SlayTheSpire2.app/Contents/Resources/data_sts2_macos_arm64" \
    python3 python/play_full_run.py 5 "$char" 2>&1 | grep -E "Wins|Completed"
done
# Ironclad: Wins: 0/5, Completed: 5/5
# Silent: Wins: 0/5, Completed: 5/5
# Defect: Wins: 0/5, Completed: 5/5
# Regent: Wins: 0/5, Completed: 5/5
# Necrobinder: Wins: 0/5, Completed: 5/5
```
