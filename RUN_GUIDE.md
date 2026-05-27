# fcm_lda_zscores — Run Guide

End-to-end guide for running the FCM → LDA → z-scores pipeline. Covers
every CLI flag, every workflow, every common error.

If you want the conceptual overview (what FCM does, what the data files
mean), read `MANUAL.md` first. This guide is operational: it tells you
what to type and what to expect.


## Contents

1. [Quick start](#quick-start)
2. [Prerequisites](#prerequisites)
3. [Project structure](#project-structure)
4. [Input data](#input-data)
5. [Configuration files](#configuration-files)
6. [The main orchestrator: `run_fcm_agent.py`](#the-main-orchestrator-run_fcm_agentpy)
7. [Interactive confirmation UI](#interactive-confirmation-ui)
8. [Standalone tools](#standalone-tools)
9. [Authentication (only if using `--agent`)](#authentication-only-if-using---agent)
10. [Common workflows](#common-workflows)
11. [Troubleshooting](#troubleshooting)
12. [The k-picking criteria](#the-k-picking-criteria)
13. [GUI (Streamlit) — single-user](#gui-streamlit--single-user)
14. [Multi-user deployment (Phase 2)](#multi-user-deployment-phase-2--not-yet-built)


---

## Quick start

```bash
# one-time install
pip install -r requirements_agent.txt

# from the project root
python run_fcm_agent.py --varnames all
```

That runs the full pipeline: sweep → numeric k-pick → confirmation prompt →
final FCM → LDA → z-scores → verify outputs.

You'll be prompted for two things during the run:

- **Z-scores filename suffix** — at the very start (or pass `--suffix _v1`
  to skip the prompt). Files come out as `<varname>_zscores<suffix>.csv`.
- **Per-variable k confirmation** — after the picker has proposed k for
  each variable.

### GUI alternative

If you prefer a graphical interface, a Streamlit web UI is also
available:

```bash
python3.10 -m streamlit run streamlit_app.py --client.toolbarMode=minimal
```

Opens a browser at `http://localhost:8501` with a 5-step wizard that
prompts for everything (variables, depth, picker settings, suffix,
review) — same controls as the CLI plus inline elbow/boxplot previews
during per-variable review. Single-user only in this version —
multi-user deployment notes at the bottom of this file.

Full GUI walkthrough including troubleshooting, prerequisites, and
known limitations is in [`GUI_GUIDE.md`](GUI_GUIDE.md).

The deliverable is `data/zscores/<varname>/<varname>_zscores<suffix>.csv`,
one file per variable.


---

## Prerequisites

### Python

- **Python ≥ 3.10** (uses `Path.stem.removeprefix`, modern type hints).
- All deps in one shot:

  ```bash
  pip install -r requirements_agent.txt
  ```

  Which installs:
  - `ruamel.yaml` (round-trip YAML so config comments are preserved)
  - `pyyaml` (used by `run_parallel.py`)
  - `pandas`, `numpy` (used by `calc_zscores.py`)
  - `claude-agent-sdk` (only needed if you pass `--agent`)
  - `streamlit` (only needed if you run the GUI)

### R

Required for the FCM and LDA phases. Install these R packages once,
interactively, before running anything:

```r
install.packages(c(
  "ppclust", "factoextra", "cluster", "fclust", "FactoMineR",
  "MASS", "ggplot2", "tidyr", "dplyr", "yaml", "rstudioapi"
))
```


---

## Project structure

```
fcm_lda_zscores/
  fcmeans.R               step 1 -- Fuzzy C-Means clustering
  lda.R                   step 2 -- Linear Discriminant Analysis
  calc_zscores.py         step 3 -- apply scaling matrix to raw data
  run_parallel.py         original orchestrator
  run_fcm_agent.py        end-to-end orchestrator with k-picker (CLI)
  streamlit_app.py        end-to-end orchestrator with k-picker (GUI)
  agents/
    numeric_k_picker.py   pure-Python k picker (default)
    fcm_k_picker.py       LLM-based k picker (opt-in via --agent)
  data/
    config/
      config_fcm.yml      step-1 config + chosen_classes registry
      config_lda.yml      step-2 config
      config_zscores.yml  step-3 config (suffix lives here)
    input/
      <data_file>.csv               source dataset (one file)
      new_VARX_<varname>.csv        per-target predictor flag table
    out_fcm/<varname>/    step-1 outputs (incl. cluster_sizes.csv)
    lda/<varname>/        step-2 outputs
    zscores/<varname>/    step-3 outputs (FINAL DELIVERABLES)
```


---

## Input data

The pipeline reads from `data/input/` and produces outputs under
`data/out_fcm/`, `data/lda/`, `data/zscores/`. You provide two kinds
of files: one source data CSV that holds all observations, and one
per-target VARX file that lists which columns are predictors for that
target.

### The source data CSV

A single CSV under `data/input/`, named in two configs (they must
match):

- `config_fcm.yml :: filename`
- `config_zscores.yml :: data_filename`

Example: `1to9_SV_fall23.csv`.

**Required columns:**

1. **Plot identifier.** A column named in `config_zscores.yml :: plot_id`
   (default `PLOT_ID`). One row per plot/observation. Must be unique.
2. **Every target variable as its own column.** If you list `BPH` in
   `varnames`, the data file must have a `BPH` column. Numeric.
3. **Every predictor referenced in every VARX file.** If
   `new_VARX_BPH.csv` flags `B1st_cover_above3` as `X`, the data file
   must have a `B1st_cover_above3` column.

**Format expectations:**

- Standard CSV (comma-delimited, double-quoted strings, single header
  row). UTF-8 encoding preferred; CP1252 may cause R issues on Windows.
- No blank lines; no embedded newlines in cells.
- Column names case-sensitive. `BPH` ≠ `bph`.
- Numeric columns must be numeric — no embedded text like `"NA"` or
  `"--"`. Use empty cells for missing values, but avoid missing values
  in target/predictor columns where possible.
- No leading/trailing whitespace in column names.

**Common shapes:**

```
PLOT_ID,BPH,GVPH,HL,M3D,B1st_cover_above3,Belev_AAD_2plus,...
P0001,1234.5,567.8,12.3,3.45,0.12,0.87,...
P0002,1567.2,612.1,11.8,3.20,0.18,0.79,...
...
```

The actual data file typically has hundreds to thousands of columns
(target columns + every predictor referenced anywhere). The pipeline
only reads the columns it needs per varname.

### Per-target VARX files

One CSV per target variable: `data/input/new_VARX_<varname>.csv`.
These declare which columns are predictors for that target's LDA.

**Required columns:**

```
id,varName,IO
1,B1st_cover_above3,X
2,Belev_AAD_2plus,X
3,Belev_mean,X
...
123,BPH,Y
124,some_unused_column,N
...
```

- `id` — integer, just for ordering. Not used by the pipeline; pick
  sequential values.
- `varName` — the column name in the source data CSV. Must match
  exactly (case-sensitive).
- `IO` — single character:
  - `X` = predictor for LDA
  - `Y` = the target (must equal `<varname>`; exactly one row per file)
  - `N` = ignored (kept for bookkeeping)

Only `X` rows are used as LDA predictors. The single `Y` row is the
target that FCM clusters. `N` rows do nothing.

Typical predictor counts: 50–200 X-flagged rows per file.

### Adding a new target variable

If you want to add `MYNEWVAR` to the pipeline:

1. **Make sure the column exists.** Open the source CSV and verify
   `MYNEWVAR` is a column with reasonable variance.
2. **Decide the predictors.** Typically via Boruta or another feature
   selection step. The result is a list of column names from the
   source data that you'll mark as `X`.
3. **Create the VARX file.** Save as `data/input/new_VARX_MYNEWVAR.csv`
   with the three columns above. Make one row `Y, MYNEWVAR, Y` (the
   target itself), and one `X` row per predictor.
4. **Pick it up.** Either:
   - Add `MYNEWVAR` to `config_fcm.yml :: varnames` and run normally, OR
   - Use `--varnames all` (CLI) or "All discovered" (GUI), which
     autodiscovers from `new_VARX_*.csv` files. This is the easier
     path because it can't go out of sync with the filesystem.

The pipeline writes outputs under `data/out_fcm/MYNEWVAR/`,
`data/lda/MYNEWVAR/`, `data/zscores/MYNEWVAR/`.

### What gets read and when

| Phase | Reads | Writes |
|---|---|---|
| FCM sweep | source CSV (target column only) | `<v>_fcm_elbow.png`, `<v>_dfMeanMemb.csv`, `<v>_cluster_sizes.csv`, `<v>_fcm_class_<k>.png` (one per k) |
| K-picker | dfMeanMemb.csv + cluster_sizes.csv | nothing (returns proposals in memory) |
| Final FCM | source CSV + `chosen_classes[v]` from config | `<v>_fcm.csv` (raw data + cluster column) |
| LDA | `<v>_fcm.csv` + `new_VARX_<v>.csv` + source CSV columns | `<v>_lda.csv` (scaling matrix), `<v>_lda_LD*.png` |
| Z-scores | `<v>_lda.csv` + source CSV (predictor columns) | `<v>_zscores<suffix>.csv` (final deliverable) |

### Input-data gotchas

- **VARX column name doesn't exist in source data.** LDA warns
  `N X-flagged predictor(s) ... not in <fcm_file>, dropping: ...` and
  continues with whatever does match. Either fix the VARX or fix the
  data file.
- **Target column doesn't exist in source data.** FCM crashes with a
  cryptic error. Make sure every name in `varnames` is also a column
  in the source CSV.
- **Target column is constant or near-constant.** FCM crashes with
  `Error in sample.int(n, 1, prob = prbx) : too few positive
  probabilities`. Skip or fix that variable.
- **Non-numeric values in numeric columns.** Silent garbage results.
  Validate the CSV before running.
- **Mismatched data file vs VARX vintage.** If you regenerated the
  source CSV but didn't regenerate the VARX files, predictor names
  may have drifted. Check the LDA warnings.
- **PLOT_ID column missing or non-unique.** z-scores step crashes or
  silently produces wrong rows. Make sure plot_id is unique.


---

## Configuration files

Three YAML files under `data/config/`. The orchestrator (CLI or GUI)
edits all three automatically; you rarely need to touch them by hand.

### `config_fcm.yml`

```yaml
data_path:    "./data/input"
out_path:     "./data/out_fcm"
filename:     "1to9_SV_fall23.csv"     # the source data file

varnames:                              # synced by orchestrator
  - BPH
  - GVPH
  - HL
  ...

optimization: false                    # toggled by orchestrator
centres_min: 4                         # k sweep range
centres_max: 20
nstart: 5                              # FCM random starts
seed: 42                               # reproducibility

chosen_classes:                        # written by orchestrator after
  BPH: 5                                 # confirmation
  GVPH: 17
  ...
```

You typically only edit `filename` (when changing data files) and
`centres_min`/`centres_max` (if you want a different sweep range).

### `config_lda.yml`

```yaml
input_path:   "./data/input"
out_fcm_path: "./data/out_fcm"
lda_path:     "./data/lda"
varnames:                              # synced by orchestrator
  - BPH
  - ...
train_frac: 0.7
seed: 1
```

### `config_zscores.yml`

```yaml
input_path:    "./data/input"
lda_path:      "./data/lda"
zscores_path:  "./data/zscores"
data_filename: "1to9_SV_fall23.csv"
varnames:                              # synced by orchestrator
  - BPH
  - ...
plot_id: "PLOT_ID"
suffix:  "_ti"                         # synced by orchestrator from
                                        # --suffix CLI flag, GUI wizard,
                                        # or interactive prompt
```

The `suffix` is orchestrator-managed — both the CLI (`--suffix` or
interactive prompt) and the GUI (wizard step) write it into this
config. You can still edit it manually if you prefer.


---

## The main orchestrator: `run_fcm_agent.py`

The single command you'll use 95% of the time.

### Synopsis

```bash
python run_fcm_agent.py [--varnames ...] [--suffix STRING] [--agent]
                        [--tolerance-pct N] [--min-cluster-size N]
                        [--uptick-threshold N]
                        [--skip-sweep] [--skip-final] [--skip-downstream]
                        [--auto-confirm] [--model NAME] [--verbose]
```

### Default behavior (no flags)

```bash
python run_fcm_agent.py
```

1. **Resolve suffix.** If `--suffix` is given, use it. If not, and z-scores
   will run, and `--auto-confirm` is not set, prompt for it. With
   `--auto-confirm`, keep whatever's currently in `config_zscores.yml`.
2. Read `varnames` from `config_fcm.yml`. Force `optimization: true` and
   sync the varname list + suffix into all three configs.
3. Run the FCM **optimization sweep** — writes elbow PNG, dfMeanMemb,
   cluster_sizes CSV, and per-k boxplots to `data/out_fcm/<varname>/`.
4. Run the **numeric k-picker**. One proposed `k` per varname.
5. **Interactive confirmation**: shows each proposal one at a time.
6. Write accepted `{varname: k}` into `chosen_classes`; flip
   `optimization: false`.
7. Run the **final FCM fit**.
8. Run **LDA**.
9. Run **z-scores**.
10. Verify every output file exists.

### Flags

#### `--varnames VARNAME [VARNAME ...]` *or* `--varnames all`

Choose which variables to process. Three modes:

| Form | Meaning |
|---|---|
| (omit) | Use the `varnames` list in `config_fcm.yml` as-is |
| `--varnames BPH HL` | Just these two varnames |
| `--varnames all` | Autodiscover from `data/input/new_VARX_*.csv` |

```bash
python run_fcm_agent.py --varnames BPH HL
python run_fcm_agent.py --varnames all
```

#### `--suffix STRING`

Z-scores filename suffix. Files come out as
`<varname>_zscores<suffix>.csv`.

Behavior:
- **Provided on CLI** → used as-is, written into `config_zscores.yml`.
- **Omitted AND z-scores will run AND not `--auto-confirm`** → orchestrator
  prompts you interactively before any work starts.
- **Omitted AND `--auto-confirm`** → keeps whatever's currently in
  `config_zscores.yml`.
- **Omitted AND `--skip-final` or `--skip-downstream`** → no prompt
  (z-scores won't run, so it's not needed).

Common values: `""` (no suffix), `"_v1"`, `"_t15"`, `"_lowtol"`, etc.

```bash
python run_fcm_agent.py --varnames all --suffix _v1
python run_fcm_agent.py --varnames all --suffix ""       # empty
```

Restrictions: must not contain `/` or `\`. The prompt re-asks if you
violate this.

#### `--agent`

Use the LLM-based k-picker (Claude Agent SDK) instead of the default
numeric picker. Costs subscription quota; uses vision.

```bash
python run_fcm_agent.py --varnames BPH HL --agent
```

#### `--tolerance-pct N`  *(numeric picker only)*

C2 in-band threshold, percent relative drop from `best_memb`. Default
`1.5`. Lower = stricter; higher = more permissive.

```bash
python run_fcm_agent.py --varnames all --tolerance-pct 1.0   # strict
python run_fcm_agent.py --varnames all --tolerance-pct 2.5   # permissive
```

#### `--min-cluster-size N`  *(numeric picker only)*

C1 degenerate-cluster threshold. A k is rejected if any cluster has
fewer than this many observations. Default `3`.

```bash
python run_fcm_agent.py --varnames SPH --min-cluster-size 2
```

#### `--uptick-threshold N`  *(numeric picker only)*

C5(a) minimum absolute rise to count as a meaningful uptick. Default
`0.0`.

```bash
python run_fcm_agent.py --varnames all --uptick-threshold 0.002
```

#### `--skip-sweep`

Reuse existing elbow plots in `data/out_fcm/`. Skips the R sweep.
Useful for iterating on calibration.

```bash
python run_fcm_agent.py --varnames all --skip-sweep --tolerance-pct 2.0
```

#### `--skip-final`

Stop after writing `chosen_classes`. Skips final FCM, LDA, and z-scores.
**Also skips the suffix prompt** since z-scores won't run.

```bash
python run_fcm_agent.py --varnames all --skip-final
```

#### `--skip-downstream`

Stop after the final FCM fit. Skips LDA and z-scores. **Also skips the
suffix prompt.**

```bash
python run_fcm_agent.py --varnames all --skip-downstream
```

#### `--auto-confirm`

Skip the interactive per-variable confirmation prompt AND the suffix
prompt. With this flag set and no `--suffix`, the orchestrator uses
whatever's in `config_zscores.yml`.

```bash
python run_fcm_agent.py --varnames all --auto-confirm --suffix _batch
```

**Warning:** the picker is correct ~70% of the time on first
calibration. Don't `--auto-confirm` until you've validated the
defaults on your data.

#### `--model NAME`  *(only with `--agent`)*

Override the model the LLM agent uses.

```bash
python run_fcm_agent.py --varnames BPH --agent --model claude-haiku-4-5-20251001
```

#### `--verbose` *or* `-v`  *(only with `--agent`)*

Print every message in the agent's stream.

```bash
python run_fcm_agent.py --varnames BPH --agent --verbose
```


---

## Interactive confirmation UI

### The suffix prompt (start of run)

If you didn't pass `--suffix` and z-scores will run, you see this at the
very top:

```
Z-scores output filenames will be <varname>_zscores<suffix>.csv.
Current suffix in config_zscores.yml: '_ti'
Enter z-scores suffix [enter to keep '_ti']:
```

Type a new suffix or press enter to keep the current one. The orchestrator
writes the resolved value into `config_zscores.yml` before any work
starts, so a partial-failure rerun without `--suffix` will use the value
you just set as its new default.

### The per-variable k confirmation (after picker)

After the picker proposes a `k` per varname, the orchestrator shows
each one in turn:

```
[1/16] BPH
  picker proposed: k=5   confidence: high
  reasoning:
      best_memb=0.8479 at k=5; no sustained plateau (k>=5 not all
      in-band); no in-band upticks; default to best_memb's k;
      rejected degenerate k=[19, 20]
  plots: .../out_fcm/BPH/BPH_fcm_elbow.png
         .../out_fcm/BPH/BPH_fcm_class_<k>.png
  Action [enter=accept k=5 | <int>=override | s=skip | b=back | q=abort | ?=help]:
```

Commands:

| Input | Effect |
|---|---|
| `<enter>` | Accept the proposed k as-is |
| `<integer>` | Override with a different k |
| `s` | Skip this varname; chosen_classes NOT updated for it |
| `b` | Go back to re-review the previous varname |
| `q` | Abort the entire run; no file changes |
| `?` | Show help |

After all proposals are reviewed you get a final summary table and one
last yes/no prompt before any config is written.


---

## Standalone tools

### `python -m agents.numeric_k_picker`

Run just the numeric picker against existing sweep outputs. No R, no
LLM, no config edits.

```bash
python -m agents.numeric_k_picker \
  --varnames BPH HL MTHTLD \
  --out-root ./data/out_fcm \
  --tolerance-pct 1.5 \
  --min-cluster-size 3
```

Flags: `--varnames` (required), `--out-root`, `--centres-min`,
`--centres-max`, `--tolerance-pct`, `--min-cluster-size`,
`--uptick-threshold`.

### `python -m agents.fcm_k_picker`

Run just the LLM agent picker. Costs quota.

```bash
python -m agents.fcm_k_picker \
  --varnames BPH HL --out-root ./data/out_fcm --verbose
```

### `python run_parallel.py {fcm,lda,zscores,all}`

The original orchestrator. Doesn't run the k-picker. Reads varnames and
suffix from the configs as-is.

```bash
python run_parallel.py fcm         # all varnames in config
python run_parallel.py lda
python run_parallel.py zscores
python run_parallel.py all

python run_parallel.py fcm --varname BPH    # one varname only
```

Useful for re-running one phase after a partial failure without going
through the full orchestrator. **The suffix in `config_zscores.yml` is
what gets used** — `run_parallel.py` doesn't accept `--suffix`.

### Direct script calls

```bash
Rscript fcmeans.R --varname BPH
Rscript lda.R     --varname BPH
python calc_zscores.py --varname BPH
```


---

## Authentication (only if using `--agent`)

The LLM picker needs to talk to Claude. Two options:

### Option 1: Claude.ai subscription

If you have a Claude Pro or Max plan:

```bash
python -m claude_agent_sdk._cli login
```

(or `claude login` if Claude Code is installed system-wide)

### Option 2: API key

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

Add to `~/.bashrc` to persist. Get a key at
https://console.anthropic.com/settings/keys; add credits at
https://console.anthropic.com/settings/billing.

### "group_zero_credit_limit" error

The Anthropic org you're authenticated against has spending limit set
to $0. Switch accounts or ask the org admin to raise the cap.


---

## Common workflows

### First time on fresh data

```bash
# 1. Put the data file in data/input/
# 2. Update config_fcm.yml :: filename and config_zscores.yml :: data_filename
#    to match (same value in both).
# 3. Make sure data/input/new_VARX_<varname>.csv exists per varname.
# 4. Run:
python run_fcm_agent.py --varnames all --suffix _v1
```

### Interactive run via GUI

```bash
streamlit run streamlit_app.py
```

Wizard prompts step-by-step for variables, depth, picker settings,
suffix, and review. See the [GUI section](#gui-streamlit--single-user)
below.

### Calibrate the numeric picker without burning compute

```bash
python run_fcm_agent.py --varnames all --skip-sweep --skip-final --tolerance-pct 1.0
python run_fcm_agent.py --varnames all --skip-sweep --skip-final --tolerance-pct 2.0
```

(`--skip-final` skips z-scores so no suffix prompt is needed.)

### Re-run only z-scores after a partial failure

```bash
python run_parallel.py zscores
```

This uses whatever suffix is currently in `config_zscores.yml`, which is
the one set by your last `run_fcm_agent.py` call.

### Test the LLM agent on one varname

```bash
python run_fcm_agent.py --varnames BPH --skip-sweep --skip-final --agent --verbose
```

### Headless / unattended run

```bash
python run_fcm_agent.py --varnames all --auto-confirm --suffix _batch
```

Specify `--suffix` explicitly here so the run is fully deterministic.

### A/B test two tolerance values

Use `--suffix` to give each variant a distinct filename so they don't
overwrite each other:

```bash
# Variant A (default 1.5%)
python run_fcm_agent.py --varnames all --skip-sweep --auto-confirm --suffix _t15

# Variant B (loosened to 2.5%)
python run_fcm_agent.py --varnames all --skip-sweep --auto-confirm \
  --tolerance-pct 2.5 --suffix _t25
```

You end up with `<varname>_zscores_t15.csv` and `<varname>_zscores_t25.csv`
side by side for comparison.


---

## Troubleshooting

### "ModuleNotFoundError: No module named 'pandas'" / 'yaml' / 'numpy'

Your Python env is missing pipeline deps:

```bash
pip install -r requirements_agent.txt
```

If you have multiple Python envs (system, pyenv, conda), make sure the
one running `run_fcm_agent.py` is the one you installed deps into. The
orchestrator invokes subprocesses with the *same* interpreter
(`sys.executable`), so they share env.

### "cannot open file './data/input/<filename>.csv'"

`config_fcm.yml :: filename` and `config_zscores.yml :: data_filename`
must point at a file that exists in `data/input/`. Either fix the
config or put the file there. Both should usually be the same file.

### "VARX file not found for 'X'"

`varnames` includes a variable name that doesn't have a
`data/input/new_VARX_<X>.csv` file. Either create the file or use
`--varnames all` which only picks varnames with VARX files.

### Sweep crashes with "too few positive probabilities"

`fcm()` is trying to fit a column that has zero or near-zero variance.
Most often happens for variables where the data file doesn't actually
have that column, or the column is constant. Use `--varnames all` to
skip these automatically, or remove the offending varname from the
list.

### "Agent loop ended with an upstream error" (when using `--agent`)

Auth or billing problem. See
[Authentication](#authentication-only-if-using---agent).

### Numeric picker proposes `k=4` with reasoning "all k failed C1"

Every k from 5 to centres_max had at least one degenerate cluster. Try
`--min-cluster-size 2` to allow smaller clusters.

### Numeric picker keeps picking the same too-low k

Try `--tolerance-pct 2.5` (looser).

### Numeric picker keeps walking to k=20 (the max)

Try `--tolerance-pct 1.0` (tighter).

### "IndentationError" / "unterminated string literal" in agent files

The file on disk got corrupted by an editor autosave race. Pull a
fresh copy from the latest commit and `rm -rf agents/__pycache__`
before re-running.

### Z-scores files have an unexpected suffix

Your last `run_fcm_agent.py` call set the suffix; subsequent
`run_parallel.py zscores` calls use the same one. To change, either:

- Re-run `python run_fcm_agent.py ... --suffix <new>` (it persists into
  the config), or
- Edit `config_zscores.yml :: suffix` directly.

### LDA warns "N X-flagged predictor(s) not in <fcm_file>, dropping"

Your VARX file lists predictor column names that aren't in the source
data CSV. The LDA continues with whatever matches; the warning is
informational but worth investigating — usually means the VARX was
generated against an older data file. Either update the VARX to drop
the missing names, or update the data file to include them.


---

## The k-picking criteria

These are the rules the numeric picker implements. Useful for
understanding proposal reasoning and deciding when to override.

### C1 — No degenerate clusters (hard)

Any k where at least one cluster has fewer than `min_cluster_size`
observations (default 3) is rejected. The picker reads this from
`<varname>_cluster_sizes.csv`, produced by the modified `fcmeans.R`
during the sweep.

### C2 — Default to `best_memb`'s k; walk higher only on evidence

`best_memb` = max(mean_membership) among C1+C4 survivors.

In-band set: `k` where
`(best_memb - this_memb) / best_memb * 100 ≤ tolerance_pct` (default 1.5).

Default pick = the k where `best_memb` occurs. Walk higher only if C5(a)
or C5(b) applies.

### C3 — Membership identifies candidates, not the winner

The membership curve flags candidates (local maxima, plateaus,
shoulders). The actual winner is chosen by C2 + C5.

### C4 — Ignore k=4 by default

k=4 is almost always too few clusters. Only proposed as fallback if
every higher k violates C1.

### C5(a) — Uptick rule

Walk to a higher k `k'` if `k'` is an in-band local maximum (rises by
at least `uptick_threshold` from its predecessor, doesn't drop into the
next k). Highest qualifying uptick wins.

### C5(b) — Sustained plateau

If every clean k above `best_k` is in-band (no gaps), walk to the
highest clean k.


---

## Quick reference card

```
# Run everything (default), with prompt for suffix
python run_fcm_agent.py

# Skip the suffix prompt by specifying it
python run_fcm_agent.py --varnames all --suffix _v1

# Process only varnames that have a VARX file
python run_fcm_agent.py --varnames all --suffix _v1

# Iterate on calibration without re-sweeping (no z-scores -> no suffix needed)
python run_fcm_agent.py --varnames all --skip-sweep --skip-final \
  --tolerance-pct 1.5

# Use LLM agent (subscription quota)
python run_fcm_agent.py --varnames BPH HL --agent --verbose --suffix _agent

# A/B test two tolerances -> distinct filenames
python run_fcm_agent.py --varnames all --skip-sweep --auto-confirm \
  --tolerance-pct 1.5 --suffix _t15
python run_fcm_agent.py --varnames all --skip-sweep --auto-confirm \
  --tolerance-pct 2.5 --suffix _t25

# Manual phase reruns (uses suffix from config_zscores.yml)
python run_parallel.py fcm
python run_parallel.py lda
python run_parallel.py zscores

# Standalone picker tests (no config writes)
python -m agents.numeric_k_picker --varnames BPH HL --out-root ./data/out_fcm
python -m agents.fcm_k_picker --varnames BPH HL --out-root ./data/out_fcm

# GUI alternative
streamlit run streamlit_app.py

# Interactive UI commands (per varname): enter, <int>, s, b, q, ?
```


---

## GUI (Streamlit) — single-user

`streamlit_app.py` is a Streamlit web UI wrapping the same backend as
the CLI. Useful for occasional users who'd rather click than type, and
for visually reviewing the elbow + boxplots during k-picking.

### Quick launch

From the project root:

```bash
python3.10 -m streamlit run streamlit_app.py --client.toolbarMode=minimal
```

Open the Local URL it prints (typically `http://localhost:8501`).

> **Python 3.10+ required.** The GUI crashes on import under Python 3.8
> or 3.9 (uses `str.removeprefix` and modern type hints). If `python3`
> resolves to 3.8 on your machine, install 3.10 with
> `sudo apt install python3.10 python3.10-venv` and use `python3.10 -m`
> for both the install and the launch.

> **Use `python -m streamlit`, not bare `streamlit`.** The bare command
> relies on `~/.local/bin` being on PATH, which it often isn't after a
> fresh `pip install --user`. The `python -m` form sidesteps that.

> **`--client.toolbarMode=minimal`** hides Streamlit's Deploy button so
> users can't accidentally trigger the "Deploy to cloud" modal. Set it
> permanently via `.streamlit/config.toml`:
>
> ```toml
> [client]
> toolbarMode = "minimal"
> ```

### Full documentation

For everything else — wizard step-by-step, execution phases,
per-variable review, troubleshooting, and known limitations — see
[`GUI_GUIDE.md`](GUI_GUIDE.md). It's the single source of truth for
the GUI; this file only carries the launch summary so the CLI guide
stays focused.


---

## Multi-user deployment (Phase 2 — not yet built)

If/when this needs to support 5–10 team members concurrently, the
following work is required:

1. **Per-run isolation.** Each run gets its own config snapshot and
   output directory (e.g. `runs/<timestamp>-<user>/`), so concurrent
   runs don't clobber each other. The CLI/GUI backend has to point R
   and Python subprocesses at the per-run config and output dirs.
2. **Job queue.** A background worker (or `concurrent.futures` pool)
   so the UI doesn't block while the sweep runs. Implies persistent
   job state (SQLite or a JSON file) so the UI can show "your run is
   #3 in the queue, started 4 min ago."
3. **Auth.** Decision needed:
   - LAN-only with shared password (simplest).
   - Reverse proxy + Forsite SSO (proper).
   - Tailscale / VPN-gated access (middle ground).
4. **Hosting.** A Forsite internal Linux server or VM, running
   Streamlit under `systemd` or in Docker behind nginx/Caddy. Talk to
   IT.
5. **Authorization for the `--agent` path.** Either a shared service
   account with Anthropic API credits, or restrict `--agent` to admin
   users only.

None of these are blockers for now — Phase 1 GUI runs locally on your
laptop and lets you validate the UX before any infra investment.
