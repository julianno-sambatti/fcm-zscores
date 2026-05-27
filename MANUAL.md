# fcm_lda_zscores -- user manual

A three-stage pipeline that turns a tabular dataset into per-observation
discriminant scores ("z-scores") for one or more target variables:

```
              FCM clustering              LDA on clusters           dot product
target -----> <varname>_fcm.csv ------>  <varname>_lda.csv -----> <varname>_zscores.csv
              (cluster labels)           (scaling matrix)         (LD scores per row)
```

The same predictors flow through all three stages; you switch which target
to model by editing config, not code.


## Project layout

```
fcm_lda_zscores/
  fcmeans.R               step 1 -- Fuzzy C-Means clustering
  lda.R                   step 2 -- Linear Discriminant Analysis
  calc_zscores.py         step 3 -- apply scaling matrix to raw data
  run_parallel.py         orchestrator: runs all three for many varnames
  data/
    config/
      config_fcm.yml      step-1 config + chosen_classes registry
      config_lda.yml      step-2 config
      config_zscores.yml  step-3 config
    input/
      <data_file>.csv               source dataset (one file, all variables)
      new_VARX_<varname>.csv        per-target predictor flag table
    out_fcm/<varname>/    step-1 outputs
    lda/<varname>/        step-2 outputs
    zscores/<varname>/    step-3 outputs
```


## Dependencies

R packages (install once, interactively, before running anything):

```r
install.packages(c(
  "ppclust", "factoextra", "cluster", "fclust", "FactoMineR",
  "MASS", "ggplot2", "tidyr", "dplyr", "yaml", "rstudioapi"
))
```

Python packages:

```
pip install pandas numpy pyyaml
```

The R scripts deliberately do not call `install.packages()` themselves --
parallel installs on Windows hit lock contention and silently half-fail.


## Input files

### The data file

A single CSV under `data/input/` (filename set in `config_fcm.yml :: filename`)
that holds every target column AND every predictor column for every
varname you want to model. One row per observation. Must contain the
column named in `config_zscores.yml :: plot_id` (default `PLOT_ID`).

### Per-varname VARX

For each target you want to run LDA on, a file
`data/input/new_VARX_<varname>.csv` with three columns:

```
id,varName,IO
1,B1st_cover_above3,X
2,Belev_AAD_2plus,X
...
123,BPH,Y
124,some_other_variable,N
```

`X` flags a predictor, `Y` flags the target (must match `<varname>`),
`N` excludes a column. The pipeline only uses the X-flagged predictors for
LDA; the FCM step clusters on the target column itself.


## Configuration files

Three YAML files under `data/config/`. The ones you edit between runs are
`varnames`, `optimization`, `chosen_classes` (in `config_fcm.yml`), and
`suffix` (in `config_zscores.yml`).

### `config_fcm.yml` -- the only one with run-mode logic

```yaml
data_path:    "./data/input"
out_path:     "./data/out_fcm"
filename:     "1to9_leg_efi.csv"

# Which variables this run processes. Edit when you change run scope.
varnames:
  - BPH
  - GVPH
  - HL

# Phase switch. true = sweep cluster counts; false = fit with chosen k.
optimization: true

# Sweep range (used only when optimization is true)
centres_min: 4
centres_max: 20

nstart: 5
seed:   42

# Map of varname -> chosen k. Append-only; entries for varnames not in
# the current `varnames` list are simply unused. Edit after looking at
# elbow plots.
chosen_classes:
  BPH:  18
  GVPH: 14
  HL:   12
  ...
```

### `config_lda.yml`

```yaml
input_path:   "./data/input"
out_fcm_path: "./data/out_fcm"
lda_path:     "./data/lda"

varnames:
  - BPH
  - GVPH
  - HL

train_frac: 0.7      # held-out fraction for the diagnostic accuracy print
seed: 1              # diagnostic-split seed only; final coefs use full data
```

VARX file and FCM input file are auto-derived as
`new_VARX_<varname>.csv` and `<varname>_fcm.csv`.

### `config_zscores.yml`

```yaml
input_path:    "./data/input"
lda_path:      "./data/lda"
zscores_path:  "./data/zscores"

data_filename: "1to9_leg_efi.csv"

varnames:
  - BPH
  - GVPH
  - HL

plot_id: "PLOT_ID"
suffix:  "_ti"        # appended to the output filename: <varname>_zscores_ti.csv
```


## Standard workflow

The full sequence to produce z-scores for a fresh set of variables:

1. **Decide your varname set.** Add it to `varnames` in all three YAML
   files (or just `config_fcm.yml` if you'll run the others one varname at
   a time later). Make sure `data/input/new_VARX_<varname>.csv` exists for
   every variable you list.

2. **Optimization sweep.** In `config_fcm.yml`:

   ```yaml
   optimization: true
   ```

   Then:

   ```
   python3 run_parallel.py fcm
   ```

   This fans out one R process per varname, capped at `cpu_count() - 1`.
   For each varname `V` it produces, under `data/out_fcm/V/`:

   - `V_fcm_elbow.png` -- mean and median max-membership vs cluster count.
   - `V_fcm_class_<k>.png` -- one boxplot per k tested, clusters ordered
     by ascending median target value so adjacent boxes are comparable.
   - `V_dfMeanMemb.csv` -- the same numbers as the elbow plot, in tabular
     form.

   No `V_fcm.csv` yet -- this phase is purely diagnostic.

3. **Pick chosen_classes.** Look at each elbow plot; the inflection point
   is a sensible k. Cross-check with the boxplots (more clusters should
   give visibly tighter boxes and clearer ordering). Update the
   `chosen_classes` block in `config_fcm.yml`. The map is append-only, so
   stale entries from old runs are harmless; just add new ones.

4. **Final FCM fit.** Same config, flip the switch:

   ```yaml
   optimization: false
   ```

   Then:

   ```
   python3 run_parallel.py fcm
   ```

   Each varname produces, under `data/out_fcm/V/`:

   - `V_fcm.csv` -- raw data plus a `V_fcm_class` column with the cluster id.
   - `V_fcm_class_<k>.png` -- the final boxplot at the chosen k.

5. **LDA.**

   ```
   python3 run_parallel.py lda
   ```

   Each varname produces, under `data/lda/V/`:

   - `V_lda.csv` -- the scaling-coefficient matrix (predictors x LD axes).
   - `V_lda_LD1_LD2.png`, `V_lda_LD2_LD3.png` -- LD scatter plots.

   Each subprocess prints a `test accuracy:` line -- a 70/30 holdout
   diagnostic. The saved coefficients themselves come from a refit on the
   full dataset, so the accuracy is informational only.

6. **z-scores.**

   ```
   python3 run_parallel.py zscores
   ```

   Each varname produces, under `data/zscores/V/`:

   - `V_zscores<suffix>.csv` -- columns `PLOT_ID, V, LD1_V, LD2_V, ...`,
     one row per observation in the source data file.

   This is the deliverable.

7. **One-shot mode.** If you trust the pipeline state, you can run all
   three phases in sequence:

   ```
   python3 run_parallel.py all
   ```

   Aborts the rest of the chain if any phase has failures.


## Single-variable runs

The orchestrator can target a single varname, useful for debugging:

```
python3 run_parallel.py fcm --varname BPH
python3 run_parallel.py lda --varname BPH
python3 run_parallel.py zscores --varname BPH
```

You can also call the scripts directly without the orchestrator:

```
Rscript fcmeans.R --varname BPH
Rscript lda.R     --varname BPH
python3 calc_zscores.py --varname BPH
```

A direct script call without `--varname` works only if `varnames` in the
relevant config has exactly one entry.


## Throttling

```
python3 run_parallel.py fcm --max-workers 4
```

Default is `cpu_count() - 1`. Lower it on a laptop running other things;
raise it if your machine has plenty of cores and the FCM step is the
bottleneck.


## Reading the output

### `<varname>_fcm.csv` (step 1)

Original data plus one new column, `<varname>_fcm_class`, holding the
cluster id (1..k) for each row.

### `<varname>_lda.csv` (step 2)

```
var,LD1,LD2,...,LD<k-1>
B1st_cover_above3,-0.018,0.003,...
...
```

Each row is a predictor; each LD column is the linear combination weight
for that LD axis. `calc_zscores.py` does a dot product of the predictor
vector by these coefficients to produce the z-scores.

### `<varname>_zscores<suffix>.csv` (step 3)

```
PLOT_ID,<varname>,LD1_<varname>,LD2_<varname>,...
```

Same row order as the source data file. `<varname>` column passes through
the original target value unchanged.


## Common errors and what they mean

### "VARX file not found for 'X' at: ..."

You added X to `varnames` but `data/input/new_VARX_X.csv` doesn't exist.
Either create the file (run Boruta or however you produced the others),
or remove X from the `varnames` list.

### "FCM output not found for 'X' at: ..."

LDA was started but FCM final-fit hasn't run yet for X. Make sure
`config_fcm.yml :: optimization` is `false`, run `python3
run_parallel.py fcm`, then re-run LDA.

### "chosen_classes has no entry for 'X'..."

X is in `varnames` but you haven't picked a k for it yet. Look at
`data/out_fcm/X/X_fcm_elbow.png`, decide a k, add `X: <k>` to
`chosen_classes` in `config_fcm.yml`.

### `WARNING: N X-flagged predictor(s) ... not in <fcm_file>, dropping: ...`

Some predictor names in the VARX file aren't columns in the data file --
typically because the VARX was generated against an older or different
data file. The script warns and runs LDA with whatever does match.
Either update the VARX to drop the missing names, or update the data
file to include them, depending on which is canonical.

### Orchestrator says "all N succeeded" but no output files appear

Past failure mode -- shouldn't happen with the current scripts. If it
recurs, it usually means an R script was truncated mid-write (a quirk
of the file mount). Verify by running the affected script directly and
inspecting the last lines:

```
Rscript fcmeans.R --varname BPH
```

If R complains about an unexpected EOF, the script is corrupted and
needs to be re-saved.


## Reproducibility

The pipeline is deterministic given:

- `config_fcm.yml :: seed` (default 42) -- FCM cluster initialization.
- `config_lda.yml :: seed` (default 1) -- the diagnostic 70/30 split.
- `nstart` -- number of random starts inside fcm().

Same configs + same data + same seeds = byte-identical zscores file
across runs. (Verified by running each phase twice and diffing the
output.)


## When you change the data file

If you update `1to9_leg_efi.csv` (columns added, rows changed, etc.):

1. Delete the relevant `data/out_fcm/<varname>/<varname>_fcm.csv` files
   (or just nuke `data/out_fcm/` and re-run from scratch).
2. Run optimization sweep again, since cluster counts may shift.
3. Update `chosen_classes` if the elbows look different.
4. Final fit, LDA, zscores.

If you only change predictor columns (no target changes), you can
sometimes skip step 1, but redoing FCM is cheap so do it anyway.


## When you add a new target variable

1. Generate a `new_VARX_<varname>.csv` (typically via Boruta) and put it
   in `data/input/`.
2. Add the varname to `varnames` in all three configs.
3. Run optimization sweep, pick k, add `chosen_classes[<varname>]`.
4. Final fit, LDA, zscores.

Existing variables are unaffected -- their per-varname subfolders aren't
touched by other variables' runs.
