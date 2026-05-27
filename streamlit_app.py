"""
streamlit_app.py
================
GUI for the FCM -> LDA -> z-scores pipeline. Wizard-style setup, then
phase-by-phase execution with inline plots during the per-variable review.

Run from the project root:
    streamlit run streamlit_app.py

Single-user v1. Same configs/dirs as the CLI.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
from agents.numeric_k_picker import (  # noqa: E402
    KProposal,
    cluster_sizes_for_k,
    propose_k_for_varnames_numeric,
)

CONFIG_DIR = PROJECT_ROOT / "data" / "config"
CONFIG_FCM = CONFIG_DIR / "config_fcm.yml"
CONFIG_LDA = CONFIG_DIR / "config_lda.yml"
CONFIG_ZS = CONFIG_DIR / "config_zscores.yml"
DATA_INPUT = PROJECT_ROOT / "data" / "input"
OUT_FCM = PROJECT_ROOT / "data" / "out_fcm"
OUT_ZS = PROJECT_ROOT / "data" / "zscores"
RUN_PARALLEL = PROJECT_ROOT / "run_parallel.py"


# ---------------------------------------------------------------------------
# YAML helpers
# ---------------------------------------------------------------------------
try:
    from ruamel.yaml import YAML

    _yaml = YAML()
    _yaml.preserve_quotes = True
    _yaml.indent(mapping=2, sequence=4, offset=2)
    _USING_RUAMEL = True
except ImportError:
    import yaml as _pyyaml

    _USING_RUAMEL = False


def _load_yaml(path: Path):
    if _USING_RUAMEL:
        with path.open("r", encoding="utf-8") as fh:
            return _yaml.load(fh)
    with path.open("r", encoding="utf-8") as fh:
        return _pyyaml.safe_load(fh)


def _save_yaml(path: Path, cfg) -> None:
    if _USING_RUAMEL:
        with path.open("w", encoding="utf-8") as fh:
            _yaml.dump(cfg, fh)
        return
    with path.open("w", encoding="utf-8") as fh:
        _pyyaml.safe_dump(cfg, fh, sort_keys=False)


def sync_varnames(varnames):
    for path in (CONFIG_FCM, CONFIG_LDA, CONFIG_ZS):
        if not path.is_file():
            continue
        cfg = _load_yaml(path)
        cfg["varnames"] = list(varnames)
        _save_yaml(path, cfg)


def set_suffix(suffix):
    if CONFIG_ZS.is_file():
        cfg = _load_yaml(CONFIG_ZS)
        cfg["suffix"] = suffix
        _save_yaml(CONFIG_ZS, cfg)


def write_chosen_classes(decisions):
    cfg = _load_yaml(CONFIG_FCM)
    chosen = cfg.get("chosen_classes") or {}
    for v, k in decisions.items():
        chosen[v] = int(k)
    cfg["chosen_classes"] = chosen
    cfg["optimization"] = False
    _save_yaml(CONFIG_FCM, cfg)


def set_optimization(flag):
    cfg = _load_yaml(CONFIG_FCM)
    cfg["optimization"] = bool(flag)
    _save_yaml(CONFIG_FCM, cfg)


def run_phase(phase, varnames=None):
    cmd = [sys.executable, str(RUN_PARALLEL), phase]
    if varnames and len(varnames) == 1:
        cmd += ["--varname", varnames[0]]
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def discover_varnames():
    # Files match `new_VARX_<name>.csv`, so every stem starts with the prefix.
    # Plain slice (Python 3.8-compatible; str.removeprefix needs 3.9+).
    prefix = "new_VARX_"
    return sorted(
        p.stem[len(prefix):]
        for p in DATA_INPUT.glob(f"{prefix}*.csv")
    )


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
# Pipeline depth options. Each one implies which downstream phases run.
DEPTH_OPTIONS = [
    ("sweep_only",   "Just the sweep (diagnostic plots only)"),
    ("through_pick", "Sweep + k-picker (commit chosen_classes; no fits)"),
    ("through_fcm",  "+ Final FCM fit (cluster assignments)"),
    ("through_lda",  "+ LDA (scaling matrix)"),
    ("full",         "Full pipeline (final deliverable: z-scores)"),
]
DEPTH_KEYS = [d[0] for d in DEPTH_OPTIONS]
DEPTH_LABELS = {k: v for k, v in DEPTH_OPTIONS}


def _will_run_zscores(depth):
    return depth == "full"


def _will_run_lda(depth):
    return depth in ("through_lda", "full")


def _will_run_final_fcm(depth):
    return depth in ("through_fcm", "through_lda", "full")


def _will_run_picker(depth):
    return depth in ("through_pick", "through_fcm", "through_lda", "full")


def _will_run_sweep(depth, reuse):
    return not reuse  # always run sweep unless reusing


DEFAULTS = {
    "phase": "idle",
    "setup_step": 0,
    "varnames": [],
    "proposals": [],
    "decisions": {},
    "review_idx": 0,
    "config": {
        "depth": "full",
        "reuse_sweep": False,
        "tolerance_pct": 1.5,
        "min_cluster_size": 3,
        "uptick_threshold": 0.0,
        "suffix": "_v1",
        "use_agent": False,
        "use_local": False,
        "local_model": "qwen2.5:7b",
        "local_host": "http://localhost:11434",
        "auto_confirm": False,
    },
    "log": [],
    "error": "",
}

for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def reset_state():
    st.session_state.phase = "idle"
    st.session_state.setup_step = 0
    st.session_state.varnames = []
    st.session_state.proposals = []
    st.session_state.decisions = {}
    st.session_state.review_idx = 0
    st.session_state.log = []
    st.session_state.error = ""
    # Keep last config values as defaults for the next wizard pass.


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(page_title="FCM pipeline", page_icon="🌲", layout="wide")


# ---------------------------------------------------------------------------
# Sidebar — minimal: title and reset
# ---------------------------------------------------------------------------
def render_sidebar():
    st.sidebar.title("FCM Pipeline")
    st.sidebar.caption("FCM → LDA → z-scores")
    st.sidebar.markdown("---")
    phase = st.session_state.phase
    if phase != "idle":
        st.sidebar.info(f"Phase: **{phase}**")
        if st.sidebar.button("Reset", help="Abort and return to setup wizard"):
            reset_state()
            st.rerun()
    else:
        st.sidebar.caption(f"Setup step: {st.session_state.setup_step + 1} of 5")
        if st.session_state.setup_step > 0:
            if st.sidebar.button("Restart wizard"):
                st.session_state.setup_step = 0
                st.rerun()
    st.sidebar.markdown("---")
    st.sidebar.caption("CLI equivalent: `python run_fcm_agent.py`")
    st.sidebar.caption("See RUN_GUIDE.md for help.")


# ---------------------------------------------------------------------------
# Wizard steps (rendered when phase == "idle")
# ---------------------------------------------------------------------------
def render_wizard():
    step = st.session_state.setup_step
    cfg = st.session_state.config

    # Conditional step list — only include picker if it'll actually run.
    # Suffix is ALWAYS shown so the user can see/set the value that
    # gets persisted to config_zscores.yml (even if z-scores aren't
    # running this time, the suffix is used for the NEXT run).
    depth = cfg["depth"]
    show_picker = _will_run_picker(depth)

    # Indexed flow. Order: welcome, varnames, depth, picker?, suffix, review.
    flow = ["welcome", "varnames", "depth"]
    if show_picker:
        flow.append("picker")
    flow.append("suffix")
    flow.append("review")

    if step >= len(flow):
        step = len(flow) - 1
        st.session_state.setup_step = step

    name = flow[step]
    n_steps = len(flow) - 1  # exclude welcome from numbering

    if name == "welcome":
        _render_welcome()
    elif name == "varnames":
        _render_step_varnames(step_num=1, total=n_steps)
    elif name == "depth":
        _render_step_depth(step_num=2, total=n_steps)
    elif name == "picker":
        _render_step_picker(step_num=3, total=n_steps)
    elif name == "suffix":
        idx = flow.index("suffix")
        _render_step_suffix(step_num=idx, total=n_steps)
    elif name == "review":
        _render_step_review(step_num=n_steps, total=n_steps)


def _step_header(step_num, total, title):
    st.markdown(f"### Step {step_num} of {total} — {title}")


def _nav_buttons(can_back=True, can_next=True, next_label="Next →",
                 next_disabled=False, on_next=None, on_back=None):
    cols = st.columns([1, 1, 6])
    with cols[0]:
        if can_back and st.button("← Back", key=f"back_{st.session_state.setup_step}"):
            if on_back:
                on_back()
            else:
                st.session_state.setup_step = max(0, st.session_state.setup_step - 1)
            st.rerun()
    with cols[1]:
        if can_next and st.button(next_label, type="primary",
                                  disabled=next_disabled,
                                  key=f"next_{st.session_state.setup_step}"):
            if on_next:
                on_next()
            st.rerun()


def _render_welcome():
    st.title("FCM → LDA → z-scores")
    st.write("This wizard will walk you through configuring a run.")
    st.markdown(
        "- **What it does.** Clusters target variables with Fuzzy C-Means, "
        "fits LDA against the clusters, and computes z-scores you can use "
        "downstream.\n"
        "- **5 quick steps.** Variables, pipeline depth, picker settings, "
        "filename suffix, review.\n"
        "- **Same outputs as the CLI.** Files land in `data/out_fcm/`, "
        "`data/lda/`, and `data/zscores/`."
    )
    if st.button("Begin", type="primary"):
        st.session_state.setup_step = 1
        st.rerun()


def _render_step_varnames(step_num, total):
    _step_header(step_num, total, "Which variables?")
    st.caption("Which target variables should the pipeline process?")

    discovered = discover_varnames()
    mode = st.radio(
        "Source",
        ["All discovered", "From config_fcm.yml", "Pick manually"],
        horizontal=True,
        key="varnames_mode",
    )

    selected = []
    if mode == "All discovered":
        selected = discovered
        st.info(f"**{len(discovered)} varnames** with a `new_VARX_<name>.csv` "
                f"file in `data/input/`:")
        st.write(", ".join(discovered))
    elif mode == "From config_fcm.yml":
        cfg = _load_yaml(CONFIG_FCM) if CONFIG_FCM.is_file() else {}
        selected = list(cfg.get("varnames") or [])
        st.info(f"**{len(selected)} varnames** currently listed in `config_fcm.yml`.")
        st.write(", ".join(selected) if selected else "(empty)")
    else:
        selected = st.multiselect("Pick from discovered varnames",
                                  discovered, default=[])
        st.caption(f"{len(selected)} selected.")

    def go_next():
        st.session_state.varnames = list(selected)
        st.session_state.setup_step += 1

    _nav_buttons(next_disabled=not selected, on_next=go_next)


def _render_step_depth(step_num, total):
    _step_header(step_num, total, "How far should the pipeline run?")
    st.caption("Each row includes everything above it. Pick where to stop.")

    cur = st.session_state.config["depth"]
    cur_idx = DEPTH_KEYS.index(cur) if cur in DEPTH_KEYS else 4
    choice = st.radio(
        "Pipeline depth",
        DEPTH_KEYS,
        index=cur_idx,
        format_func=lambda k: DEPTH_LABELS[k],
        key="depth_radio",
    )
    reuse = st.checkbox(
        "Reuse existing sweep outputs (skip the slow R sweep)",
        value=st.session_state.config["reuse_sweep"],
        help="If you've already run the sweep on this data, leave this on "
             "to save 5-15 minutes.",
        key="reuse_checkbox",
    )

    if not any(OUT_FCM.glob("*/*_fcm_elbow.png")) and reuse:
        st.warning("⚠ No existing elbow plots found in `data/out_fcm/`. "
                   "'Reuse' will fail on the picker step. Uncheck it for "
                   "first-time runs.")

    def go_next():
        st.session_state.config["depth"] = choice
        st.session_state.config["reuse_sweep"] = reuse
        st.session_state.setup_step += 1

    _nav_buttons(on_next=go_next)


def _render_step_picker(step_num, total):
    _step_header(step_num, total, "K-picker settings")
    cfg = st.session_state.config

    PICKER_OPTIONS = [
        "Numeric (Python, free, deterministic)",
        "Local LLM (Ollama, runs on this machine)",
        "Cloud LLM (Claude, uses subscription quota)",
    ]
    if cfg.get("use_agent"):
        cur_picker_idx = 2
    elif cfg.get("use_local"):
        cur_picker_idx = 1
    else:
        cur_picker_idx = 0
    picker = st.radio(
        "Which picker?",
        PICKER_OPTIONS,
        index=cur_picker_idx,
        key="picker_radio",
    )
    use_agent = picker.startswith("Cloud")
    use_local = picker.startswith("Local")

    tolerance = cfg["tolerance_pct"]
    mcs = cfg["min_cluster_size"]
    uthr = cfg["uptick_threshold"]
    auto = cfg["auto_confirm"]
    local_model = cfg.get("local_model", "qwen2.5:7b")
    local_host = cfg.get("local_host", "http://localhost:11434")

    if use_local:
        st.markdown("**Local LLM (Ollama) settings**")
        c1, c2 = st.columns(2)
        with c1:
            local_model = st.text_input(
                "Ollama model", value=local_model,
                help="Model name. Pull it first with `ollama pull <model>`. "
                     "Tested: qwen2.5:7b, llama3.1:8b, phi3.5:3.8b.",
                key="local_model_input",
            )
        with c2:
            local_host = st.text_input(
                "Ollama host", value=local_host,
                help="URL of the Ollama server. Default is local.",
                key="local_host_input",
            )
        st.caption("See SETUP_LOCAL_LLM.md for the install walkthrough.")

    if not use_agent:
        st.markdown("**Numeric / local picker knobs**")
        c1, c2, c3 = st.columns(3)
        with c1:
            tolerance = st.slider(
                "Tolerance % (C2 band)", 0.1, 5.0, float(tolerance), 0.1,
                help="Lower = stricter; more often defaults to best_memb's k.",
            )
        with c2:
            mcs = st.number_input(
                "Min cluster size (C1)", 1, 50, int(mcs), 1,
                help="Reject k where any cluster has fewer obs than this.",
            )
        with c3:
            uthr = st.number_input(
                "Uptick threshold (C5a)", 0.0, 0.1, float(uthr), 0.0005,
                format="%.4f",
                help="Minimum absolute rise to count as a real uptick.",
            )

    st.markdown("**Confirmation mode**")
    auto = st.checkbox(
        "Auto-confirm all picker proposals (no per-variable review)",
        value=auto,
        help="Recommended OFF until you've validated the calibration "
             "on your data.",
        key="auto_checkbox",
    )

    def go_next():
        cfg["use_agent"] = use_agent
        cfg["use_local"] = use_local
        cfg["local_model"] = local_model
        cfg["local_host"] = local_host
        cfg["tolerance_pct"] = float(tolerance)
        cfg["min_cluster_size"] = int(mcs)
        cfg["uptick_threshold"] = float(uthr)
        cfg["auto_confirm"] = bool(auto)
        st.session_state.setup_step += 1

    _nav_buttons(on_next=go_next)


def _render_step_suffix(step_num, total):
    _step_header(step_num, total, "Z-scores filename suffix")
    cfg = st.session_state.config
    will_run_zs = _will_run_zscores(cfg["depth"])
    if will_run_zs:
        st.caption("Final z-scores files will be named "
                   "`<varname>_zscores<suffix>.csv`. Use a unique suffix "
                   "per variant if you want to compare runs side by side.")
    else:
        st.caption("Z-scores won't run this time, but the value you set "
                   "here is written to `config_zscores.yml` and will be "
                   "used the next time z-scores run (whether via the GUI, "
                   "the CLI, or `run_parallel.py zscores`).")
    current = cfg.get("suffix", "_v1")
    suffix = st.text_input("Suffix (can be empty)", value=current,
                           help="Examples: '', '_v1', '_t15', '_lowtol'")
    if "/" in suffix or "\\" in suffix:
        st.error("Suffix must not contain '/' or '\\'.")
        valid = False
    else:
        valid = True
    if suffix:
        st.caption(f"Preview: `BPH_zscores{suffix}.csv`")
    else:
        st.caption("Preview: `BPH_zscores.csv` (no suffix)")

    def go_next():
        cfg["suffix"] = suffix
        st.session_state.setup_step += 1

    _nav_buttons(next_disabled=not valid, on_next=go_next)


def _render_step_review(step_num, total):
    _step_header(step_num, total, "Review and run")
    cfg = st.session_state.config
    varnames = st.session_state.varnames
    depth = cfg["depth"]

    st.markdown("**Selected configuration**")
    rows = [
        ("Variables", f"{len(varnames)}: " + ", ".join(varnames[:5]) +
         (" ..." if len(varnames) > 5 else "")),
        ("Pipeline depth", DEPTH_LABELS[depth]),
        ("Reuse sweep", "yes" if cfg["reuse_sweep"] else "no"),
    ]
    if _will_run_picker(depth):
        if cfg["use_agent"]:
            rows.append(("Picker", "LLM agent (Claude)"))
        else:
            rows.append(("Picker",
                         f"Numeric — tolerance={cfg['tolerance_pct']}%, "
                         f"min_cluster_size={cfg['min_cluster_size']}, "
                         f"uptick_threshold={cfg['uptick_threshold']}"))
        rows.append(("Per-variable review",
                     "skipped (auto-confirm)" if cfg["auto_confirm"]
                     else "interactive"))
    if _will_run_zscores(depth):
        rows.append(("Z-scores suffix", repr(cfg["suffix"])))

    st.table(rows)

    def go_run():
        st.session_state.phase = "starting"

    _nav_buttons(next_label="▶ Run pipeline", on_next=go_run)


# ---------------------------------------------------------------------------
# Execution phases (post-setup)
# ---------------------------------------------------------------------------
def render_main():
    st.title("FCM → LDA → z-scores pipeline")
    phase = st.session_state.phase

    routes = {
        "idle":      render_wizard,
        "starting":  render_starting,
        "sweeping":  render_sweeping,
        "picking":   render_picking,
        "reviewing": render_reviewing,
        "final_fcm": render_final_fcm,
        "lda":       render_lda,
        "zscores":   render_zscores,
        "done":      render_done,
        "error":     render_error,
    }
    fn = routes.get(phase)
    if fn is None:
        st.error(f"unknown phase: {phase}")
    else:
        fn()


def render_starting():
    cfg = st.session_state.config
    varnames = st.session_state.varnames

    st.write("Preparing run...")
    with st.spinner("Syncing config files..."):
        sync_varnames(varnames)
        # Write suffix unconditionally so config_zscores.yml stays in
        # sync with the user's last stated choice, even when z-scores
        # aren't running this turn.
        set_suffix(cfg["suffix"])
        set_optimization(True)
    st.success(f"Synced {len(varnames)} varnames into all three configs.")

    if cfg["reuse_sweep"]:
        st.info("Skipping sweep — reusing existing elbow plots.")
        st.session_state.phase = (
            "picking" if _will_run_picker(cfg["depth"]) else "done"
        )
    else:
        st.session_state.phase = "sweeping"
    st.rerun()


def render_sweeping():
    varnames = st.session_state.varnames
    cfg = st.session_state.config
    st.subheader("Phase 1: FCM optimization sweep")
    st.caption("Running fcmeans.R across all selected varnames. Slow — minutes, not seconds.")
    with st.spinner(f"Sweeping {len(varnames)} varnames..."):
        rc, log = run_phase("fcm", varnames if len(varnames) == 1 else None)
    st.session_state.log.append(("sweep", rc, log))
    if rc != 0:
        st.session_state.error = f"Sweep failed (exit {rc})."
        st.session_state.phase = "error"
        st.rerun()
    st.success("Sweep complete.")
    if cfg["depth"] == "sweep_only":
        st.session_state.phase = "done"
    else:
        st.session_state.phase = "picking"
    st.rerun()


def render_picking():
    varnames = st.session_state.varnames
    cfg = st.session_state.config
    st.subheader("Phase 2: k-picker")
    cfg_fcm = _load_yaml(CONFIG_FCM)
    centres_min = int(cfg_fcm.get("centres_min", 4))
    centres_max = int(cfg_fcm.get("centres_max", 20))

    if cfg.get("use_local"):
        from agents.local_k_picker import propose_k_for_varnames_local
        st.caption(f"Invoking local LLM via Ollama "
                   f"(model={cfg['local_model']}, host={cfg['local_host']}). "
                   f"This can take 5-60s per varname on CPU.")
        with st.spinner(f"Local LLM thinking through {len(varnames)} varnames..."):
            try:
                proposals = propose_k_for_varnames_local(
                    varnames=varnames,
                    out_fcm_root=OUT_FCM,
                    centres_min=centres_min,
                    centres_max=centres_max,
                    model=cfg["local_model"],
                    host=cfg["local_host"],
                    tolerance_pct=cfg["tolerance_pct"],
                    min_cluster_size=cfg["min_cluster_size"],
                )
            except Exception as e:
                st.session_state.error = (
                    f"Local LLM picker failed: {e}\n\n"
                    f"Hints: is Ollama running? `ollama pull {cfg['local_model']}` first? "
                    f"See SETUP_LOCAL_LLM.md."
                )
                st.session_state.phase = "error"
                st.rerun()
                return
    elif cfg.get("use_agent"):
        try:
            import asyncio
            from agents.fcm_k_picker import propose_k_for_varnames
        except ImportError as e:
            st.session_state.error = f"LLM agent path needs claude_agent_sdk: {e}"
            st.session_state.phase = "error"
            st.rerun()
            return
        st.caption(f"Invoking cloud LLM agent across {len(varnames)} varnames.")
        with st.spinner("Agent thinking..."):
            try:
                proposals = asyncio.run(propose_k_for_varnames(
                    varnames=varnames,
                    out_fcm_root=OUT_FCM,
                    centres_min=centres_min,
                    centres_max=centres_max,
                ))
            except Exception as e:
                st.session_state.error = f"Agent failed: {e}"
                st.session_state.phase = "error"
                st.rerun()
                return
    else:
        st.caption(f"Numeric picker — tolerance={cfg['tolerance_pct']}%, "
                   f"min_cluster_size={cfg['min_cluster_size']}, "
                   f"uptick_threshold={cfg['uptick_threshold']}")
        try:
            proposals = propose_k_for_varnames_numeric(
                varnames=varnames,
                out_fcm_root=OUT_FCM,
                centres_min=centres_min,
                centres_max=centres_max,
                tolerance_pct=cfg["tolerance_pct"],
                min_cluster_size=cfg["min_cluster_size"],
                uptick_threshold=cfg["uptick_threshold"],
            )
        except Exception as e:
            st.session_state.error = f"Numeric picker failed: {e}"
            st.session_state.phase = "error"
            st.rerun()
            return

    st.session_state.proposals = proposals

    if cfg["auto_confirm"]:
        # Auto-accept all proposals; skip the interactive review.
        st.session_state.decisions = {p.varname: p.k for p in proposals}
        write_chosen_classes(st.session_state.decisions)
        if cfg["depth"] == "through_pick":
            st.session_state.phase = "done"
        else:
            st.session_state.phase = "final_fcm"
    else:
        st.session_state.phase = "reviewing"
    st.rerun()


def render_reviewing():
    proposals = st.session_state.proposals
    cfg = st.session_state.config
    idx = st.session_state.review_idx

    if idx >= len(proposals):
        st.subheader("Review complete")
        rows = []
        for p in proposals:
            chosen = st.session_state.decisions.get(p.varname)
            rows.append({
                "varname": p.varname,
                "proposed_k": p.k,
                "chosen_k": chosen if chosen is not None else "skipped",
                "reasoning": p.reasoning,
            })
        st.dataframe(rows, hide_index=True, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Commit & continue", type="primary"):
                write_chosen_classes({v: k for v, k in st.session_state.decisions.items()
                                      if isinstance(k, int)})
                if cfg["depth"] == "through_pick":
                    st.session_state.phase = "done"
                else:
                    st.session_state.phase = "final_fcm"
                st.rerun()
        with c2:
            if st.button("Abort"):
                reset_state()
                st.rerun()
        return

    p: KProposal = proposals[idx]
    st.subheader(f"[{idx + 1}/{len(proposals)}] {p.varname}")
    color = {"high": "🟢", "medium": "🟡", "low": "🔴",
             "manual": "✋", "skip": "⏭️"}.get(p.confidence, "❓")
    st.markdown(f"**Proposed k = {p.k}** {color} confidence: `{p.confidence}`")
    st.markdown("**Reasoning:**")
    st.write(p.reasoning)

    elbow = OUT_FCM / p.varname / f"{p.varname}_fcm_elbow.png"
    boxplot = OUT_FCM / p.varname / f"{p.varname}_fcm_class_{p.k}.png"
    c1, c2 = st.columns(2)
    with c1:
        if elbow.is_file():
            st.image(str(elbow), caption="Elbow", use_container_width=True)
        else:
            st.caption(f"(elbow plot missing: {elbow.name})")
    with c2:
        if boxplot.is_file():
            st.image(str(boxplot), caption=f"Boxplot at k={p.k}",
                     use_container_width=True)
        else:
            st.caption(f"(boxplot missing for k={p.k}: {boxplot.name})")

    # Cluster sizes for the proposed k.
    min_size = int(cfg.get("min_cluster_size", 3))
    sizes = cluster_sizes_for_k(p.varname, OUT_FCM, p.k)
    st.markdown(f"**Cluster sizes at proposed k = {p.k}**")
    if sizes:
        bad = [n for n in sizes if n < min_size]
        if bad:
            st.error(f"⚠ {len(bad)} cluster(s) below min_cluster_size={min_size}: "
                     f"{sizes}  (min={min(sizes)})")
        else:
            st.success(f"✓ all ≥ {min_size}: {sizes}  (min={min(sizes)})")
    else:
        st.caption("(no cluster_sizes data — re-run sweep with patched fcmeans.R)")

    cols = st.columns([2, 2, 1, 1, 1])
    with cols[0]:
        if st.button(f"Accept k={p.k}", type="primary", key=f"accept_{idx}"):
            st.session_state.decisions[p.varname] = p.k
            st.session_state.review_idx += 1
            st.rerun()
    with cols[1]:
        new_k = st.number_input("Override k", 4, 20, int(p.k),
                                key=f"override_{idx}")
        # Live preview of cluster sizes for the typed-in k.
        if int(new_k) != p.k:
            ovr_sizes = cluster_sizes_for_k(p.varname, OUT_FCM, int(new_k))
            if ovr_sizes:
                ovr_bad = [n for n in ovr_sizes if n < min_size]
                if ovr_bad:
                    st.error(f"⚠ k={new_k}: {len(ovr_bad)} cluster(s) below "
                             f"{min_size}: {ovr_sizes}  (min={min(ovr_sizes)})")
                else:
                    st.info(f"k={new_k}: {ovr_sizes}  (min={min(ovr_sizes)})")
            else:
                st.caption(f"(no cluster_sizes data for k={new_k})")
        if st.button("Override", key=f"override_btn_{idx}"):
            st.session_state.decisions[p.varname] = int(new_k)
            st.session_state.review_idx += 1
            st.rerun()
    with cols[2]:
        if st.button("Skip", key=f"skip_{idx}"):
            st.session_state.decisions[p.varname] = "skip"
            st.session_state.review_idx += 1
            st.rerun()
    with cols[3]:
        if st.button("Back", key=f"back_review_{idx}", disabled=(idx == 0)):
            st.session_state.review_idx -= 1
            st.rerun()
    with cols[4]:
        if st.button("Abort", key=f"abort_review_{idx}"):
            reset_state()
            st.rerun()


def render_final_fcm():
    varnames_kept = [v for v, k in st.session_state.decisions.items()
                     if isinstance(k, int)]
    sync_varnames(varnames_kept)
    cfg = st.session_state.config
    st.subheader("Phase 3: final FCM fit")
    with st.spinner(f"Running final fit for {len(varnames_kept)} varnames..."):
        rc, log = run_phase("fcm",
                            varnames_kept if len(varnames_kept) == 1 else None)
    st.session_state.log.append(("final_fcm", rc, log))
    if rc != 0:
        st.session_state.error = f"Final FCM failed (exit {rc})."
        st.session_state.phase = "error"
        st.rerun()
    if cfg["depth"] == "through_fcm":
        st.session_state.phase = "done"
    else:
        st.session_state.phase = "lda"
    st.rerun()


def render_lda():
    varnames_kept = [v for v, k in st.session_state.decisions.items()
                     if isinstance(k, int)]
    cfg = st.session_state.config
    st.subheader("Phase 4: LDA")
    with st.spinner(f"Running LDA for {len(varnames_kept)} varnames..."):
        rc, log = run_phase("lda",
                            varnames_kept if len(varnames_kept) == 1 else None)
    st.session_state.log.append(("lda", rc, log))
    if rc != 0:
        st.session_state.error = f"LDA failed (exit {rc})."
        st.session_state.phase = "error"
        st.rerun()
    if cfg["depth"] == "through_lda":
        st.session_state.phase = "done"
    else:
        st.session_state.phase = "zscores"
    st.rerun()


def render_zscores():
    varnames_kept = [v for v, k in st.session_state.decisions.items()
                     if isinstance(k, int)]
    st.subheader("Phase 5: z-scores")
    with st.spinner(f"Computing z-scores for {len(varnames_kept)} varnames..."):
        rc, log = run_phase("zscores",
                            varnames_kept if len(varnames_kept) == 1 else None)
    st.session_state.log.append(("zscores", rc, log))
    if rc != 0:
        st.session_state.error = f"z-scores failed (exit {rc})."
        st.session_state.phase = "error"
        st.rerun()
    st.session_state.phase = "done"
    st.rerun()


def render_done():
    st.success("Pipeline complete.")
    st.markdown("**Outputs**")
    cfg = st.session_state.config
    depth = cfg["depth"]
    bullets = []
    if _will_run_sweep(depth, cfg["reuse_sweep"]):
        bullets.append(f"- Sweep plots in `{OUT_FCM}` (elbow + per-k boxplots)")
    if _will_run_picker(depth):
        bullets.append("- `data/config/config_fcm.yml` updated with `chosen_classes`")
    if _will_run_final_fcm(depth):
        bullets.append(f"- Final FCM cluster assignments in `{OUT_FCM}`")
    if _will_run_lda(depth):
        bullets.append("- LDA scaling matrices in `data/lda/`")
    if _will_run_zscores(depth):
        bullets.append(f"- Z-scores in `{OUT_ZS}` with suffix `{cfg['suffix']}`")
    if bullets:
        st.markdown("\n".join(bullets))

    if st.session_state.log:
        with st.expander("Run log (stdout + stderr per phase)"):
            for phase_name, rc, log in st.session_state.log:
                st.markdown(f"**{phase_name}** — exit {rc}")
                st.code(log or "(no output)", language="text")

    if st.button("Run again", type="primary"):
        reset_state()
        st.rerun()


def render_error():
    st.error(st.session_state.error or "Unknown error.")
    if st.session_state.log:
        with st.expander("Run log (stdout + stderr per phase)"):
            for phase_name, rc, log in st.session_state.log:
                st.markdown(f"**{phase_name}** — exit {rc}")
                st.code(log or "(no output)", language="text")
    if st.button("Back to setup"):
        reset_state()
        st.rerun()


# ---------------------------------------------------------------------------
# Top-level render — Streamlit re-executes this script on every interaction,
# so calling these at module level is how the UI actually appears.
# ---------------------------------------------------------------------------
render_sidebar()
render_main()