# Streamlit GUI Guide

Standalone walkthrough for `streamlit_app.py` — the web-based wizard around the FCM → LDA → z-scores pipeline. Same backend as the CLI in `run_fcm_agent.py`; pick whichever interface you prefer.

For pipeline concepts (what FCM does, what z-scores mean) see `MANUAL.md`. For everything the CLI can do, see `RUN_GUIDE.md`. This file focuses entirely on the GUI.

## Contents

1. [Prerequisites](#prerequisites)
2. [Launching the app](#launching-the-app)
3. [Troubleshooting the launch](#troubleshooting-the-launch)
4. [The wizard](#the-wizard)
5. [Execution phases](#execution-phases)
6. [Per-variable review](#per-variable-review)
7. [Finishing up](#finishing-up)
8. [Common runtime issues](#common-runtime-issues)
9. [Limitations of the current version](#limitations-of-the-current-version)

---

## Prerequisites

- **Python 3.10 or newer.** Python 3.8/3.9 will crash on import — `streamlit_app.py` uses features (modern type hints, `Path.stem` operations) that only work on 3.10+. If you're on WSL Ubuntu 20.04 the system Python is 3.8; install a newer one:

  ```bash
  sudo apt update && sudo apt install -y python3.10 python3.10-venv
  ```

- **Project dependencies.** From the project root:

  ```bash
  python3.10 -m pip install --user -r requirements_agent.txt
  ```

  This installs `streamlit`, `pandas`, `numpy`, `pyyaml`, `ruamel.yaml`, and the optional `claude-agent-sdk` (only needed if you'll use the cloud LLM picker).

- **R packages.** The GUI shells out to `fcmeans.R` and `lda.R`, so the R packages listed in `MANUAL.md` must be installed first. The GUI itself can't install them for you.

- **Input data in `data/input/`.** The variable-selection step looks for files matching `new_VARX_<name>.csv` and offers each match as a selectable target variable.

## Launching the app

From the project root:

```bash
python3.10 -m streamlit run streamlit_app.py --client.toolbarMode=minimal
```

Streamlit prints two URLs (Local and Network); open the Local one in your browser. It's typically `http://localhost:8501`.

A few notes on the launch command:

- **Use `python3.10 -m streamlit`, not bare `streamlit`.** The bare command relies on `~/.local/bin` being on PATH — easy to forget after a fresh install. The `python -m` form always works.
- **`--client.toolbarMode=minimal`** hides Streamlit's Deploy/Settings buttons. Without it, anyone can accidentally click "Deploy" in the top-right corner and get a deploy-to-cloud modal that overlays the app and is confusing to dismiss.
- **To leave the flag out permanently**, create `.streamlit/config.toml` next to the app with:

  ```toml
  [client]
  toolbarMode = "minimal"
  ```

  Then plain `streamlit run streamlit_app.py` will also hide the toolbar.

To stop the server, focus the terminal and press **Ctrl+C**.

## Troubleshooting the launch

| Symptom | Likely cause | Fix |
|---|---|---|
| `streamlit: command not found` | `~/.local/bin` not on PATH after `pip install --user` | Use `python3.10 -m streamlit run ...`, or add `export PATH="$HOME/.local/bin:$PATH"` to `~/.bashrc` |
| `AttributeError: 'str' object has no attribute 'removeprefix'` | Python 3.8 (removeprefix is 3.9+) | Install Python 3.10+ and re-run with `python3.10 -m streamlit run ...` |
| Blank white page after the URL loads | Streamlit app code crashed before rendering, or there are no module-level calls to render | Check the terminal where Streamlit is running — Python tracebacks print there |
| A grey overlay with "Deploy this app using..." appears | The Deploy button was clicked | Press **Esc** or click outside the modal. Relaunch with `--client.toolbarMode=minimal` to remove the button |
| Port 8501 already in use | Previous Streamlit didn't shut down cleanly | `ps aux | grep streamlit` then `kill <PID>`, or launch on a different port: `python3.10 -m streamlit run streamlit_app.py --server.port 8502` |

If the page is blank, the **terminal** is where the answer lives. Streamlit prints `Uncaught app exception` followed by a Python traceback every time render code crashes, and the page stays blank until the next save.

## The wizard

Setup is a 4- or 5-step wizard. Step 3 (k-picker settings) drops out if the depth you choose doesn't run the picker.

### Step 0 — Welcome

A short description of what the app does and a **Begin** button. Click it.

### Step 1 — Which variables?

A radio with three modes:

- **All discovered** — every `new_VARX_<name>.csv` in `data/input/` becomes a target variable. Default.
- **From `config_fcm.yml`** — whatever's currently listed under `varnames:` in the FCM config.
- **Pick manually** — multiselect dropdown over discovered varnames.

Click **Next** when the variable list looks right. The list is committed to all three configs (`config_fcm.yml`, `config_lda.yml`, `config_zscores.yml`) at run time so every stage operates on the same set.

### Step 2 — How far should the pipeline run?

A single radio with five depths (each row implies everything above it):

| Depth | What runs |
|---|---|
| Just the sweep | `fcmeans.R` across all candidate k values; produces elbow + boxplot PNGs |
| Sweep + k-picker | + picks a k per variable and writes `chosen_classes` to `config_fcm.yml` (no fits) |
| + Final FCM fit | + cluster assignments per variable (`data/out_fcm/<varname>/<varname>_fcm.csv`) |
| + LDA | + LDA scaling matrices (`data/lda/<varname>/<varname>_lda.csv`) |
| Full pipeline (default) | + final z-scores (`data/zscores/<varname>/<varname>_zscores<suffix>.csv`) |

Plus a checkbox: **Reuse existing sweep outputs**. Skips the slow R sweep when elbow PNGs already exist. Don't tick it on a first run for new data.

### Step 3 — K-picker settings *(shown only if the picker will run)*

A radio with three picker engines:

- **Numeric** — Python, deterministic, free. Default.
- **Local LLM (Ollama)** — runs on your machine. Needs Ollama installed and a model pulled (`ollama pull qwen2.5:7b`). See `SETUP_LOCAL_LLM.md`.
- **Cloud LLM (Claude)** — uses your Claude API quota.

Below the picker choice, the numeric and local options expose three knobs:

- **Tolerance % (C2 band)** — lower = stricter; more often defaults to `best_memb`'s k.
- **Min cluster size (C1)** — reject k where any cluster has fewer obs.
- **Uptick threshold (C5a)** — minimum absolute rise to count as a real uptick.

The cloud picker hides the knobs (its agent uses its own heuristics).

Finally, an **Auto-confirm** checkbox. Off by default (recommended). On = skip the per-variable review and accept every proposal.

### Step 4 — Z-scores filename suffix

A free-text input. The default is `_v1`. Whatever you type ends up in `config_zscores.yml` and the output files become `<varname>_zscores<suffix>.csv`.

This is always shown — even when z-scores aren't running this turn — because the suffix is the only thing that distinguishes variant runs you might want to compare side by side.

### Step 5 — Review and run

A summary table of every setting you picked (variables, depth, picker, suffix). The **▶ Run pipeline** button at the bottom kicks off execution. **Back** still works if you want to change something.

## Execution phases

Once the pipeline starts, the main panel transitions through:

```
starting → sweeping → picking → reviewing → final_fcm → lda → zscores → done
```

You'll only see the phases your chosen depth runs. Each shows a spinner with the current status and the count of variables it's processing. The sidebar shows the current phase name; the only sidebar control during execution is **Reset**, which aborts the run and returns to the wizard.

The sweep and final-fit phases call `fcmeans.R` as a subprocess. They take minutes, not seconds, for large datasets — that's expected. **Don't close the browser tab during a phase**; the connection is what drives the spinner.

## Per-variable review

If you didn't tick **Auto-confirm**, after the picker proposes a k for every variable the GUI walks you through them one at a time.

For each variable you see:

- **Proposed k** plus a confidence indicator (🟢 high / 🟡 medium / 🔴 low / ✋ manual / ⏭️ skip).
- **Reasoning** text from the picker.
- The **elbow plot** and the **boxplot at the proposed k**, side by side.
- **Cluster sizes** for the proposed k, with a warning if any cluster is below `min_cluster_size`.

The buttons below the plots are:

| Button | What it does |
|---|---|
| **Accept k=N** | Take the proposal and move to the next variable |
| **Override k → number input + Override** | Set a different k; the cluster-size preview updates live as you change the number |
| **Skip** | Mark this variable as skipped (it won't get a fit) |
| **Back** | Return to the previous variable (re-decide) |
| **Abort** | Reset the whole run; return to the wizard |

When you've decided for every variable, you get a summary table. **Commit & continue** writes the decisions to `chosen_classes` in `config_fcm.yml` and proceeds to the next phase. **Abort** still works here.

## Finishing up

The **done** page lists every output that was produced (paths to `out_fcm/`, `lda/`, `zscores/` as applicable), and shows an expandable **Run log** with the captured stdout + stderr of every subprocess. Useful when something looks wrong downstream.

**Run again** resets the wizard but keeps your last config values as defaults, so you can iterate on a small change quickly.

## Common runtime issues

**The sweep failed (`exit 1`)** — open the run log expander. Almost always it's a missing R package, or a `new_VARX_<varname>.csv` file with the wrong column names. The full R stderr is in the log.

**`Local LLM picker failed`** — Ollama isn't running, or the model isn't pulled, or the host URL is wrong. From a fresh terminal: `ollama serve` and `ollama pull qwen2.5:7b`. The walkthrough is in `SETUP_LOCAL_LLM.md`.

**`Agent failed`** — only happens with the cloud picker. Either `claude-agent-sdk` isn't installed (`pip install claude-agent-sdk`) or your Claude API quota is exhausted.

**Page reloads itself every few seconds with new content** — that's `streamlit run` watching the source files. If it's distracting, launch with `--server.runOnSave=false`.

**Modal/popup won't dismiss** — refresh the browser (Ctrl+Shift+R). If that doesn't help, kill Streamlit (Ctrl+C in the terminal) and relaunch.

## Limitations of the current version

- **Single user only.** Two people running the GUI at the same time will race on the YAML configs and `data/out_fcm/` directory. Don't share the URL with the team yet — see the "Multi-user deployment" section at the bottom of `RUN_GUIDE.md` for the path forward.
- **Long phases block the UI.** No queue, no background workers. A long sweep means a long spinner. Closing the tab during a phase kills the run.
- **No run history.** The GUI doesn't remember past sessions. The `chosen_classes` registry in `config_fcm.yml` persists, but the GUI's own state is per-session.
- **WSL clipboard quirks.** If the URL doesn't auto-open, copy-paste it into a Windows browser manually. `wslview http://localhost:8501` also works on most setups.
