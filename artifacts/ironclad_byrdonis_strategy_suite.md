# Ironclad Byrdonis 82 HP Strategy Suite

All scenarios use the real `BYRDONIS_ELITE` encounter with native `82` HP, real intents, Territorial Strength gain, and real headless engine transitions.

## Scenarios

| Scenario | Deck focus | Starting HP | Status | Damage | Turns | States | Branches |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `ironclad_byrdonis_baseline` | Triple Bludgeon damage race | 30 | `infeasible_no_damage` | 29 | 3 | 33 | 63 |
| `ironclad_byrdonis_bash_vulnerable_race` | Bash vulnerable setup into Bludgeon | 38 | `infeasible_no_damage` | 29 | 3 | 28 | 52 |
| `ironclad_byrdonis_bash_defend_survival` | Low-HP Bash plus Defend survival | 25 | `infeasible_no_damage` | 24 | 3 | 81 | 160 |
| `ironclad_byrdonis_shrug_draw_survival` | Low-HP Bash plus Shrug It Off draw/block | 24 | `infeasible_no_damage` | 21 | 3 | 81 | 160 |

## Parallel Solve

```bash
python3 python/solve_combat.py \
  scenarios/ironclad_byrdonis_baseline.json \
  scenarios/ironclad_byrdonis_bash_vulnerable_race.json \
  scenarios/ironclad_byrdonis_bash_defend_survival.json \
  scenarios/ironclad_byrdonis_shrug_draw_survival.json \
  --exact --json-only --scenario-workers 4 > artifacts/ironclad_byrdonis_strategy_suite_results.json
```

All four results returned `limits_hit: []` and `unsupported_features: []`.

## Visual Report

```bash
python3 python/visualize_combat_results.py \
  artifacts/ironclad_byrdonis_strategy_suite_results.json \
  -o artifacts/ironclad_byrdonis_strategy_suite_visualizer.html \
  --title "Ironclad Byrdonis 82 HP Strategy Suite"
```

The HTML report ranks the lines by actual combat damage, then turns, action count, and solver score.
