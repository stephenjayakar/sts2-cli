# How to Run the Model

This guide explains how to run the Defect Blitz solver locally against your own copy of Slay the Spire 2 using `Sts2Headless` (no Rust simulator required).

## 1. Overview and Caveats

- **Target mode and version:** Built and tuned for **Defect in Blitz mode** on **Ascension 5** against Slay the Spire 2 **`v0.113.1`**.
- **Fair play on the real engine:** Every decision runs directly against the game's own `sts2.dll` inside `Sts2Headless`. During combat search, the engine reshuffles the hidden draw pile and reseeds RNG on every simulated branch, so the solver has no hidden-information lookahead.
- **Verified win rates (zero `rust_sim`):** **`50.0%`** (`100/200` wins, `0` errors) on Defect Blitz **Ascension 0** and **`31.5%`** (`63/200` wins, `0` errors) on Defect Blitz **Ascension 5** using the C# in-engine search included here.
- **Why this release uses C# search:** A private, unreleased Rust rewrite of the game logic reaches `50.3%` across `1,800` real runs via ~1,000x faster rollouts. That simulator is not released because reimplementing game logic is a legal grey area. This public release runs 100% on your local `sts2.dll`.
- **Patch drift:** Future Slay the Spire 2 patches may change card/enemy behavior, save schemas, or engine internals, which will shift win rates or require rebuilding against the updated `sts2.dll`.

## 2. Prerequisites and Setup

You need:

- A legitimate Steam installation of **Slay the Spire 2** (`v0.113.1`)
- **.NET 9 SDK** (`dotnet --version` should report `9.x`)
- **Python 3.10+**

### Step 1: Copy game DLLs into `lib/`

On Linux, macOS, or Windows (Git Bash / MSYS2):

```bash
./setup.sh
```

If Steam is installed in a non-default location, pass the game directory explicitly:

```bash
./setup.sh "/path/to/Slay the Spire 2"
```

On Windows PowerShell without Git Bash, copy `sts2.dll` and its companion DLLs (`SmartFormat.dll`, `SmartFormat.ZString.dll`, `Sentry.dll`, `Sentry.Godot.dll`, `Steamworks.NET.dll`, `MonoMod.Backports.dll`, `MonoMod.ILHelpers.dll`, `0Harmony.dll`, `System.IO.Hashing.dll`) from your Steam `Slay the Spire 2` installation folder into `lib/`.

### Step 2: Install Python dependencies

CPU-only PyTorch is sufficient (combat search runs in C# inside `Sts2Headless`; the macro jury runs on CPU in Python):

```bash
pip install -r requirements_zero_rust.txt
```

For a smaller CPU-only PyTorch install:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1"
pip install "numpy>=1.24"
```

### Step 3: Build `Sts2Headless`

```bash
dotnet build -c Release src/Sts2Headless/Sts2Headless.csproj
```

## 3. Model Weights (9 files, 96.91 MB)

Download `sts2-defect-blitz-v0.113.1-models.tar.gz` (and optionally `SHA256SUMS.txt`) from the [GitHub Release (`defect-blitz-v0.113.1-models`)](https://github.com/stephenjayakar/sts2-cli/releases/tag/defect-blitz-v0.113.1-models) and unpack it from the root of this repo so all 9 files land directly in `models/`:

```bash
curl -L -o sts2-defect-blitz-v0.113.1-models.tar.gz \
  https://github.com/stephenjayakar/sts2-cli/releases/download/defect-blitz-v0.113.1-models/sts2-defect-blitz-v0.113.1-models.tar.gz
tar -xzf sts2-defect-blitz-v0.113.1-models.tar.gz
```

**Macro Jury (5 PyTorch checkpoints):**
- `models/real_macro_value_v2_r6.pt`
- `models/real_macro_value_v2_r8.pt`
- `models/counterfactual_macro_q_r7.pt`
- `models/counterfactual_macro_q_r8.pt`
- `models/counterfactual_macro_q_r9.pt`

**Combat Evaluators (4 binary weight files):**
- `models/rich_az_v3_r6_mh16.bin`
- `models/rich_az_v3_r7_mh16.bin`
- `models/rich_az_v3_r8_mh16.bin`
- `models/in_rust_az_r8_h128.bin`

Verify that `play_zero_rust.py` detects the engine and all model files:

```bash
python python/solver/play_zero_rust.py --print-config
```

## 4. Option A: Play from Scratch (Fresh Seed / Batch Eval)

Run a single seed (defaults: `--character Defect --mode Blitz --ascension 5 --search-workers 8`):

```bash
python python/solver/play_zero_rust.py --seed blitz_dev_0
```

Run a single seed with 4 search workers (recommended on laptops or 4-8 core machines):

```bash
python python/solver/play_zero_rust.py --seed blitz_dev_0 --search-workers 4
```

Run a different ascension level (for example, Ascension 0):

```bash
python python/solver/play_zero_rust.py --seed blitz_dev_0 --ascension 0 --search-workers 4
```

Run a batch of seeds in parallel (`--workers` controls concurrent games; `--search-workers` controls C# rollout workers per game):

```bash
python python/solver/play_zero_rust.py --runs 10 --seed-prefix blitz_dev_ --workers 2 --search-workers 4
```

### High-core-count machines

`play_zero_rust.py` automatically sets `DOTNET_gcServer=0` and `DOTNET_GCHeapCount=1` so .NET does not allocate one GC heap per logical core. On machines with many cores (32+) or tight memory limits, you can also cap per-process managed heap size:

```bash
DOTNET_gcServer=0 DOTNET_GCHeapHardLimit=0x30000000 python python/solver/play_zero_rust.py --seed blitz_dev_0 --search-workers 8
```

## 5. Option B: Play from an Existing Save (`--continue`)

You can hand an in-progress Slay the Spire 2 save to the solver, let it play the rest of the run (or a fixed number of floors), and write out a new save file you can load back in Steam.

### Save file locations

- **Windows:** `%APPDATA%\SlayTheSpire2\steam\<steam_id>\profile1\saves\current_run.save`
- **Linux / SteamOS:** `~/.local/share/SlayTheSpire2/steam/<steam_id>/profile1/saves/current_run.save`
- **macOS:** `~/Library/Application Support/SlayTheSpire2/steam/<steam_id>/profile1/saves/current_run.save`

### Copy the save first

Always copy `current_run.save` before running the solver. As a safety guard, `play_zero_rust.py` refuses to overwrite `--continue` in place unless you explicitly pass `--allow-in-place`.

### Play from a save and write a new save

Play the entire remaining run from a copied save:

```bash
python python/solver/play_zero_rust.py --continue copy_of_run.save --save-out continued.save --search-workers 4
```

Play a fixed number of floors (for example, 3 floors) and stop cleanly so you can copy `continued.save` back into your Steam saves folder and resume playing:

```bash
python python/solver/play_zero_rust.py --continue copy_of_run.save --save-out continued.save --max-floors 3 --search-workers 4
```

### Save-continuation caveats

- Slay the Spire 2 saves at room and map boundaries, not mid-turn.
- Singleplayer runs only.
- The save file must match the `v0.113.1` save schema.

## 6. Troubleshooting and Performance Notes

- **Expected speed:** Roughly 2-3 minutes per full Blitz run with `--search-workers 4` (faster with `--search-workers 8` on 8+ core CPUs).
- **Memory usage:** Roughly 1-2 GB RAM total for one game with 4-8 search workers.
- **Verifying zero Rust dependency:** Run `python python/solver/play_zero_rust.py --print-config` and confirm `STS2_USE_RUST_MCTS=0`, `STS2_USE_RUST_MACRO_MCTS=0`, and `STS2_USE_RUST_SHOP_MCTS=0`. No `sts2_sim` or `rust_sim` package is needed or imported.
- **Rollout tuning:** If a run feels too slow on older hardware, you can lower rollout counts with `--monster-rollouts`, `--elite-rollouts`, `--boss-rollouts`, and `--a3b-rollouts` (defaults: `16`, `24`, `36`, `48`).
