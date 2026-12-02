# STS2 Zero-Rust Defect Blitz A5 Solver — Public Release Guide

This release packages the **100% zero-`rust_sim`** Slay the Spire 2 Defect Blitz (Ascension 5) solver.
It runs directly against your own Steam copy of `sts2.dll` via `Sts2Headless` with **no Rust simulator (`rust_sim` / `sts2_sim`) and no Rust toolchain required**.

## Architecture

- **Macro Brain (Python / PyTorch CPU):** 33-Model Round-9 Causal Macro Jury
  - 2 `RealMacroValueV2` ensembles (`real_macro_value_v2_r6.pt`, `real_macro_value_v2_r8.pt`)
  - 3 `CounterfactualMacroQ` Set-Transformer ensembles (`counterfactual_macro_q_r7.pt`, `counterfactual_macro_q_r8.pt`, `counterfactual_macro_q_r9.pt`)
  - Evaluates card drafts, shop bundles, upgrades, removals, relics, events, and boss/pathing choices.
- **Combat Brain (In-Engine C# inside `Sts2Headless`):** `v5` Complete-Turn Beam Search + Common-Random-Numbers (CRN) Rollout Search (`STS2_ENGINE_SEARCH=1`)
  - Stage 1 performs complete-turn beam search inside the real `sts2.dll` engine (`beam_calls`, `beam_node_evals`, instant `beam_lethals` detection, and action-queue replay via `queue_hits`), followed by Stage 2 parallel CRN rollouts across sidecar `Sts2Headless` workers.
  - Guided by pure-C# neural evaluators: Triple 16-Head `RichAz v3` (`rich_az_v3_r6/r7/r8_mh16.bin`) + `InRustAzNet` (`in_rust_az_r8_h128.bin`).

## Verified Zero-Rust Benchmark Results (`v5`, `0` `rust_sim`)

Evaluated with `rust_sim` physically removed (`import sts2_sim` verified `ModuleNotFoundError`) and all 33 Macro Jury + 4 Combat neural models active:

- **Local Smoke Proof (`blitz_dev_0..11`, `N=12`, A5):** `9 / 12` (`75.0%`) wins.
- **Blitz Ascension 0 (`blitz_dev_0..199`, `N=200`):** **`100 / 200` (`50.0%`)** wins — `0` errors/crashes/timeouts.
- **Blitz Ascension 5 (`blitz_dev_0..199`, `N=200`, `c4d-highcpu-192` Spot, `28` game workers × `4` search workers, `876.6s` wall-clock):**
  - **Win Rate:** **`63 / 200` (`31.5%`, 95% Wilson CI `[25.5%, 38.2%]`)** — `0` errors/crashes/timeouts (`+1.5pp` over `v4` `60/200 = 30.0%`).
  - **Act 1 Split:** Overgrowth `32 / 98` (`32.7%`), Underdocks `31 / 102` (`30.4%`).
  - **Act Deaths:** Act 1: `22`, Act 2: `47`, Act 3: `68`.
  - **Engine Search Reliability:** `56,715` calls, **`0` fallbacks, `0` errors, `0` timeouts**, `27,620` queue hits, `1,245` beam lethals (`19,603` beam calls, `18,350` Stage-2 calls, `906,881` beam node evals).

---

## Prerequisites

1. **Legitimate Steam copy of *Slay the Spire 2*** (user-supplied; **no MegaCrit binaries are distributed in this package**).
2. **.NET 9+ SDK** (`dotnet --version`).
3. **Python 3.10+** with minimal runtime dependencies:
   ```bash
   pip install -r requirements_zero_rust.txt
   ```
   > **Tip:** CPU-only PyTorch is sufficient and much smaller:
   > ```bash
   > pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1"
   > pip install "numpy>=1.24"
   > ```

---

## Setup: Supply Your Steam `sts2.dll` & Build `Sts2Headless`

Run `setup.sh` from the repository root to copy the required DLLs from your Steam installation into `lib/`, apply the minimal headless IL patches to `lib/sts2.dll`, and build `Sts2Headless`:

```bash
# Option A: Auto-detect your Steam installation
./setup.sh

# Option B: Pass your Steam game directory explicitly
./setup.sh "/path/to/Slay the Spire 2/data_sts2_windows_x86_64"

# Option C: Supply via environment variable
STS2_GAME_DIR="/path/to/Slay the Spire 2/data_sts2_windows_x86_64" ./setup.sh
```

> **Windows users:** Run `./setup.sh` inside Git Bash or WSL. At runtime, `eval_parallel.py` and `Sts2Headless` automatically resolve `lib/` (or any directory set in `STS2_GAME_DIR` / `STS2_LIB`).

### Recommended: Build Release Binary

`play_zero_rust.py` automatically prefers the compiled `Release` binary over `Debug` or `dotnet run`, eliminating startup overhead for every sidecar worker:

```bash
dotnet build -c Release src/Sts2Headless/Sts2Headless.csproj
```

Verify your resolved configuration and model paths:

```bash
python python/solver/play_zero_rust.py --print-config
```

---

## Quickstart: Running the Solver (`play_zero_rust.py`)

### 1. Play from Scratch (`--seed`)

```bash
# Play a single seed (Defect Blitz A5, default settings)
python python/solver/play_zero_rust.py --seed blitz_dev_0

# Play a specific list of seeds with 8 combat search workers
python python/solver/play_zero_rust.py --seeds blitz_dev_0 blitz_dev_1 --search-workers 8

# Run a 10-seed batch across 2 parallel game workers (each using 4 search workers)
python python/solver/play_zero_rust.py --runs 10 --seed-prefix blitz_dev_ --workers 2 --search-workers 4
```

### 2. Take Over from an Existing Steam Save (`--continue`)

You can hand any in-progress Steam `current_run.save` to the solver.

> **Back up your save first:** Copy your Steam `current_run.save` (typically under `%APPDATA%\SlayTheSpire2\steam\<steam_id>\profile1\saves\` on Windows or `~/.local/share/SlayTheSpire2/steam/<steam_id>/profile1/saves/` on Linux) to a working copy before running. `play_zero_rust.py` **never** modifies your `--continue` file in place and refuses to write `--save-out` to the same path unless `--allow-in-place` is explicitly passed.

```bash
# Play a copied Steam save all the way to victory or defeat (input file is untouched)
python python/solver/play_zero_rust.py --continue my_run_copy.save

# Advance 3 floors cleanly and write a native continue save you can load back into Steam
python python/solver/play_zero_rust.py \
    --continue my_run_copy.save \
    --max-floors 3 \
    --save-out my_run_continued.save
```

### Common CLI Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--seed SEED` | — | Run a single named seed |
| `--seeds S1 S2 ...` | — | Run an explicit list of seeds |
| `--continue PATH` | — | Continue from an existing STS2 save file (`current_run.save`); never modified in place |
| `--save-out PATH` | — | Optional path to write a native continue save when stopping (e.g. with `--max-floors`) |
| `--max-floors N` | — | Stop cleanly after advancing `N` floors (and write `--save-out` if provided) |
| `--allow-in-place` | off | Explicitly allow `--save-out` to overwrite `--continue` in place (not recommended) |
| `--runs N` | `1` | Number of seeds when using `--seed-prefix` |
| `--seed-prefix PREFIX` | `blitz_dev_` | Seed prefix for batch runs |
| `--start-index N` | `0` | Starting index for `--seed-prefix` |
| `--character NAME` | `Defect` | Character (`Defect`, etc.) |
| `--mode MODE` | `Blitz` | Game mode (`Blitz`, `Standard`) |
| `--ascension N` | `5` | Ascension level |
| `--act1 ACT` | `random` | Act 1 override (`random`, etc.) |
| `--workers N` | `1` | Outer parallel game processes |
| `--search-workers N` | `8` | Sidecar `Sts2Headless` workers per game (`1..16`) |
| `--a3b-rollouts N` | `48` | CRN rollouts on Act 3 Boss |
| `--boss-rollouts N` | `36` | CRN rollouts on Act 1 & Act 2 Bosses |
| `--elite-rollouts N` | `24` | CRN rollouts on Elites |
| `--monster-rollouts N` | `16` | CRN rollouts on normal Monsters |
| `--macro-weight W` | `550.0` | Macro Jury weight (`STS2_MACRO_VALUE_V2_WEIGHT`) |
| `--no-engine-search` | off | Disable in-engine C# combat search (fallback to `combat.py`) |
| `--no-macro-jury` | off | Disable 33-Model Macro Jury |
| `--timeout SEC` | `60.0` | Per-action IPC timeout in seconds |
| `--max-steps N` | `2000` | Maximum actions per run |
| `--print-config` | off | Print resolved environment & engine command, then exit |
---

## Tuning Speed vs. Strength

Total concurrent `Sts2Headless` processes = `--workers × (1 + --search-workers)`.
For best throughput without CPU contention, keep:

```text
workers * (1 + search_workers) <= logical CPU cores
```

### Recommended Presets

| Profile | Command Flags | Notes |
| :--- | :--- | :--- |
| **Fast / Laptop (4–8 cores)** | `--search-workers 2 --a3b-rollouts 32 --boss-rollouts 24 --elite-rollouts 16 --monster-rollouts 8` | Low CPU/RAM footprint; quick interactive runs |
| **Balanced / Desktop (Default, 8–16 cores)** | `--search-workers 8 --a3b-rollouts 48 --boss-rollouts 36 --elite-rollouts 24 --monster-rollouts 16` | Champion default configuration |
| **Max Strength / High-Core (16+ cores)** | `--search-workers 16 --a3b-rollouts 128 --boss-rollouts 64 --elite-rollouts 48 --monster-rollouts 24` | Deepest CRN combat search on bosses & elites |
| **Batch Eval (e.g. 16-core machine)** | `--workers 2 --search-workers 6` | Runs 2 seeds concurrently (14 engine processes) |

---

## What Is and Isn't Distributed

### Included in Clean-Room Public Releases

- `src/Sts2Headless/` — C# headless engine host, in-engine CRN combat search, pure-C# neural evaluators
- `src/GodotStubs/` — minimal Godot API stubs enabling headless `sts2.dll` execution
- `src/sts2-cli.slnx` — .NET solution file
- `setup.sh` & `scripts/extract_localization.py` — local Steam DLL setup & localization extractor
- `localization_eng/` — English localization JSON tables
- `results/evolved_card_tiers.json` — evolved Defect Blitz card tier priors
- `python/solver/` — minimal runtime solver modules (`play_zero_rust.py`, `agent.py`, `macro.py`, `combat.py`, `engine_search.py`, `eval_parallel.py`, `knowledge.py`, `rollout.py`, `train_real_macro_value_v2.py`, `train_counterfactual_macro_q.py`)
- `models/` *(packaged in [Release `defect-blitz-v0.113.1-models`](https://github.com/stephenjayakar/sts2-cli/releases/tag/defect-blitz-v0.113.1-models) as [`sts2-defect-blitz-v0.113.1-models.tar.gz`](https://github.com/stephenjayakar/sts2-cli/releases/download/defect-blitz-v0.113.1-models/sts2-defect-blitz-v0.113.1-models.tar.gz) — unpack via `tar -xzf sts2-defect-blitz-v0.113.1-models.tar.gz` in the repo root, ~97 MB)* — the 9 active runtime model weight files:
  - `real_macro_value_v2_r6.pt`, `real_macro_value_v2_r8.pt`
  - `counterfactual_macro_q_r7.pt`, `counterfactual_macro_q_r8.pt`, `counterfactual_macro_q_r9.pt`
  - `rich_az_v3_r6_mh16.bin`, `rich_az_v3_r7_mh16.bin`, `rich_az_v3_r8_mh16.bin`
  - `in_rust_az_r8_h128.bin`
- `requirements_zero_rust.txt`, `docs/ZERO_RUST_RELEASE.md`, `LICENSE`

### Explicitly Excluded (Clean-Room Policy)

- **Zero MegaCrit / Steam binaries:** no `sts2.dll`, `*.dll`, `*.exe`, `*.so`, `*.dylib`, `*.pck`, `lib/`, `bin/`, or `obj/`.
- **Zero Rust simulator:** no `rust_sim/` source code, `Cargo.toml`, or compiled `sts2_sim` native extensions.
- **Zero training data or private artifacts:** no `data/`, `.venv_gpu/`, `__pycache__/`, `.pytest_cache/`, or local benchmark logs.

---

## Reproducing a Clean-Room Release Bundle

Maintainers can export and verify a clean-room public folder directly from a full dev checkout:

```bash
# Export code + trained weights and run full clean-room + isolated runtime verification
python python/solver/export_public_release.py \
    --out /tmp/sts2_zero_rust_release \
    --include-models \
    --verify

# Code-only export (omit --include-models)
python python/solver/export_public_release.py \
    --out /tmp/sts2_zero_rust_code_only \
    --verify
```
