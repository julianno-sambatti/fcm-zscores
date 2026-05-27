#!/usr/bin/env python3
"""
run_fcm_agent.py
================
End-to-end orchestrator for FCM -> LDA -> z-scores.

By default uses the pure-numeric k-picker (no LLM, deterministic, free).
Pass --agent for the cloud LLM (Claude Agent SDK) or --local for a
local LLM via Ollama.

Usage:
    python run_fcm_agent.py                          # numeric, all varnames from config
    python run_fcm_agent.py --varnames all           # autodiscover from new_VARX_*.csv
    python run_fcm_agent.py --varnames BPH HL        # just these two
    python run_fcm_agent.py --suffix _v1             # set z-scores filename suffix
    python run_fcm_agent.py --agent                  # cloud LLM agent (Claude)
    python run_fcm_agent.py --local                  # local LLM via Ollama
    python run_fcm_agent.py --tolerance-pct 2.5      # loosen C2 band
    python run_fcm_agent.py --min-cluster-size 5     # tighten C1 degenerate threshold
    python run_fcm_agent.py --skip-sweep             # reuse existing elbow plots
    python run_fcm_agent.py --skip-final             # stop after proposals
    python run_fcm_agent.py --skip-downstream        # stop after final FCM
    python run_fcm_agent.py --auto-confirm           # no interactive prompt
"""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

from agents.numeric_k_picker import (
    KProposal,
    cluster_sizes_for_k,
    propose_k_for_varnames_numeric,
)


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_DIR = PROJECT_ROOT / "data" / "config"
CONFIG_PATH = CONFIG_DIR / "config_fcm.yml"
CONFIG_LDA_PATH = CONFIG_DIR / "config_lda.yml"
CONFIG_ZSCORES_PATH = CONFIG_DIR / "config_zscores.yml"
RUN_PARALLEL = PROJECT_ROOT / "run_parallel.py"


try:
    from ruamel.yaml import YAML

    _yaml = YAML()
    _yaml.preserve_quotes = True
    _yaml.indent(mapping=2, sequence=4, offset=2)
    _USING_RUAMEL = True
except ImportError:
    import yaml as _pyyaml

    _USING_RUAMEL = False


def _load_yaml(path: Path) -> Any:
    if _USING_RUAMEL:
        with path.open("r", encoding="utf-8") as fh:
            return _yaml.load(fh)
    with path.open("r", encoding="utf-8") as fh:
        return _pyyaml.safe_load(fh)


def _save_yaml(path: Path, cfg: Any) -> None:
    if _USING_RUAMEL:
        with path.open("w", encoding="utf-8") as fh:
            _yaml.dump(cfg, fh)
        return
    with path.open("w", encoding="utf-8") as fh:
        _pyyaml.safe_dump(cfg, fh, sort_keys=False)


def load_config() -> Any:
    return _load_yaml(CONFIG_PATH)


def save_config(cfg: Any) -> None:
    _save_yaml(CONFIG_PATH, cfg)


def sync_varnames_to_configs(varnames: list[str]) -> None:
    for path in (CONFIG_PATH, CONFIG_LDA_PATH, CONFIG_ZSCORES_PATH):
        if not path.is_file():
            print(f"  [sync] (skipped, not found: {path})")
            continue
        cfg = _load_yaml(path)
        cfg["varnames"] = list(varnames)
        _save_yaml(path, cfg)
        print(f"  [sync] wrote varnames ({len(varnames)}) into {path.name}")


def resolve_zscores_suffix(cli_suffix, will_run_zscores, auto_confirm):
    if not will_run_zscores:
        return None
    if cli_suffix is not None:
        return cli_suffix
    current = ""
    if CONFIG_ZSCORES_PATH.is_file():
        try:
            cur_cfg = _load_yaml(CONFIG_ZSCORES_PATH)
            current = str(cur_cfg.get("suffix", "") or "")
        except Exception:
            current = ""
    if auto_confirm:
        print(f"[auto-confirm] keeping config_zscores.yml :: suffix = {current!r}")
        return current
    print()
    print("Z-scores output filenames will be <varname>_zscores<suffix>.csv.")
    print(f"Current suffix in config_zscores.yml: {current!r}")
    while True:
        ans = input(f"Enter z-scores suffix [enter to keep {current!r}]: ")
        if "/" in ans or "\\" in ans:
            print("  suffix must not contain '/' or '\\' -- try again.")
            continue
        if ans == "":
            return current
        return ans


def set_zscores_suffix_in_config(suffix):
    if not CONFIG_ZSCORES_PATH.is_file():
        print(f"  [config] WARN: config_zscores.yml not found.")
        return
    cfg = _load_yaml(CONFIG_ZSCORES_PATH)
    cfg["suffix"] = suffix
    _save_yaml(CONFIG_ZSCORES_PATH, cfg)
    print(f"  [config] wrote suffix={suffix!r} into config_zscores.yml")


def run_phase_subprocess(phase, varnames=None):
    if phase not in ("fcm", "lda", "zscores"):
        raise ValueError(f"unknown phase: {phase}")
    cmd = [sys.executable, str(RUN_PARALLEL), phase]
    if varnames and len(varnames) == 1:
        cmd += ["--varname", varnames[0]]
    print(f"\n$ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT)
    return proc.returncode


def _wrap(text, width=76, indent="      "):
    return textwrap.fill(text, width=width, initial_indent=indent, subsequent_indent=indent)


def print_proposal_table(proposals):
    print()
    print(f"{'varname':<12} {'k':>3}  {'conf':<7}  reasoning")
    print("-" * 88)
    for p in proposals:
        print(f"{p.varname:<12} {p.k:>3}  {p.confidence:<7}  {p.reasoning}")
    print()


def _format_cluster_sizes(varname, out_fcm_root, k, min_size):
    sizes = cluster_sizes_for_k(varname, out_fcm_root, k)
    if not sizes:
        return f"(no cluster_sizes data for k={k} - re-run sweep with patched fcmeans.R)"
    bad = [n for n in sizes if n < min_size]
    sizes_str = ", ".join(str(n) for n in sizes)
    if bad:
        return (f"sizes=[{sizes_str}]  min={min(sizes)}  "
                f"WARNING: {len(bad)} cluster(s) below min_size={min_size}")
    return f"sizes=[{sizes_str}]  min={min(sizes)}  (all >= {min_size})"


def interactive_confirm(proposals, centres_min, centres_max, out_path, min_cluster_size=3):
    accepted = [None] * len(proposals)
    idx = 0

    def fmt_proposal(p):
        sizes_line = _format_cluster_sizes(p.varname, out_path, p.k, min_cluster_size)
        return (
            f"  picker proposed: k={p.k}   confidence: {p.confidence}\n"
            f"  reasoning:\n{_wrap(p.reasoning)}\n"
            f"  cluster sizes at k={p.k}:\n{_wrap(sizes_line)}\n"
            f"  plots: {out_path / p.varname / f'{p.varname}_fcm_elbow.png'}\n"
            f"         {out_path / p.varname}/{p.varname}_fcm_class_<k>.png"
        )

    print(f"\nReviewing {len(proposals)} proposals one at a time. Type ? at any prompt for help.\n")

    while idx < len(proposals):
        p = proposals[idx]
        print(f"\n[{idx + 1}/{len(proposals)}] {p.varname}")
        print(fmt_proposal(p))
        prior = accepted[idx]
        if prior is not None:
            if prior.confidence == "skip":
                print(f"  (previous decision: SKIP)")
            elif prior.k != p.k:
                print(f"  (previous decision: k={prior.k})")
            else:
                print(f"  (previous decision: accept)")

        ans = input(
            f"  Action [enter=accept k={p.k} | <int>=override | "
            "p <int>=peek sizes | s | b | q | ?]: "
        ).strip()

        if ans == "?":
            print(
                "\n  Commands:\n"
                "    <enter>     accept the proposed k as-is\n"
                "    <integer>   override (shows sizes, asks confirm)\n"
                "    p <integer> peek at cluster sizes for k=N without committing\n"
                "    s           skip this varname\n"
                "    b           back -- re-review the previous varname\n"
                "    q           abort the entire run\n"
                "    ?           show this help\n"
            )
            continue

        if ans == "":
            accepted[idx] = p
            idx += 1
            continue

        if ans.lower() == "q":
            print("Aborted by user. config_fcm.yml not modified.")
            sys.exit(1)

        if ans.lower() == "s":
            print(f"  skipping {p.varname}")
            accepted[idx] = KProposal(varname=p.varname, k=0, confidence="skip",
                                      reasoning="(skipped by user)")
            idx += 1
            continue

        if ans.lower() == "b":
            if idx == 0:
                print("  already at the first proposal")
                continue
            idx -= 1
            continue

        if ans.lower().startswith("p "):
            try:
                peek_k = int(ans[2:].strip())
            except ValueError:
                print(f"  invalid peek target: {ans!r}. Use e.g. 'p 20'.")
                continue
            if not (centres_min <= peek_k <= centres_max):
                print(f"  k={peek_k} outside [{centres_min}, {centres_max}]")
                continue
            print(f"  cluster sizes at k={peek_k}:")
            print(_wrap(_format_cluster_sizes(p.varname, out_path, peek_k, min_cluster_size)))
            continue

        try:
            new_k = int(ans)
        except ValueError:
            print(f"  invalid input: {ans!r}. Type ? for help.")
            continue
        if not (centres_min <= new_k <= centres_max):
            print(f"  k={new_k} outside [{centres_min}, {centres_max}]")
            continue

        sizes_line = _format_cluster_sizes(p.varname, out_path, new_k, min_cluster_size)
        print(f"  cluster sizes at k={new_k}:")
        print(_wrap(sizes_line))
        confirm = input(f"  Confirm override to k={new_k}? [y/N]: ").strip().lower()
        if confirm not in ("y", "yes"):
            print("  override cancelled; pick again or accept the proposal.")
            continue

        accepted[idx] = KProposal(
            varname=p.varname,
            k=new_k,
            confidence="manual",
            reasoning=f"(user override; picker suggested k={p.k})",
        )
        print(f"  -> overridden to k={new_k}")
        idx += 1

    final = [a for a in accepted if a is not None and a.confidence != "skip"]
    skipped = [a for a in accepted if a is not None and a.confidence == "skip"]
    print("\n=== final decisions ===")
    print_proposal_table(final)
    if skipped:
        print(f"Skipped: {[a.varname for a in skipped]}")
    ans = input("Write these to config_fcm.yml and proceed to final FCM? [Y/n]: ").strip().lower()
    if ans in ("", "y", "yes"):
        return final
    print("Aborted at final confirmation. config_fcm.yml not modified.")
    sys.exit(1)


def verify_final_outputs(varnames, out_fcm_root):
    missing = []
    for v in varnames:
        if not (out_fcm_root / v / f"{v}_fcm.csv").is_file():
            missing.append(v)
    return missing


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--varnames", nargs="+")
    parser.add_argument("--suffix", default=None)
    parser.add_argument("--agent", action="store_true",
                        help="use the cloud LLM k-picker (Claude Agent SDK)")
    parser.add_argument("--local", action="store_true",
                        help="use a local LLM k-picker via Ollama")
    parser.add_argument("--local-model", default="qwen2.5:7b",
                        help="(--local) Ollama model name")
    parser.add_argument("--local-host", default="http://localhost:11434",
                        help="(--local) Ollama host URL")
    parser.add_argument("--tolerance-pct", type=float, default=1.5)
    parser.add_argument("--min-cluster-size", type=int, default=3)
    parser.add_argument("--uptick-threshold", type=float, default=0.0)
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--skip-final", action="store_true")
    parser.add_argument("--skip-downstream", action="store_true")
    parser.add_argument("--auto-confirm", action="store_true")
    parser.add_argument("--model", default=None,
                        help="(--agent only) Claude model id")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="(--agent only) print agent message stream")
    args = parser.parse_args()

    if args.agent and args.local:
        print("[FATAL] --agent and --local are mutually exclusive.")
        sys.exit(2)

    will_run_zscores = not (args.skip_final or args.skip_downstream)
    suffix = resolve_zscores_suffix(
        cli_suffix=args.suffix,
        will_run_zscores=will_run_zscores,
        auto_confirm=args.auto_confirm,
    )

    cfg = load_config()
    centres_min = int(cfg.get("centres_min", 4))
    centres_max = int(cfg.get("centres_max", 20))
    out_path = (PROJECT_ROOT / cfg["out_path"]).resolve()
    data_path = (PROJECT_ROOT / cfg["data_path"]).resolve()

    if args.varnames and len(args.varnames) == 1 and args.varnames[0].lower() == "all":
        discovered = sorted(
            p.stem.removeprefix("new_VARX_")
            for p in data_path.glob("new_VARX_*.csv")
        )
        if not discovered:
            print(f"[FATAL] --varnames all: no new_VARX_*.csv in {data_path}")
            sys.exit(1)
        varnames = discovered
        print(f"varnames (autodiscovered, {len(varnames)}): {varnames}")
    else:
        varnames = args.varnames or list(cfg["varnames"])
        print(f"varnames ({len(varnames)}): {varnames}")

    if args.agent:
        picker_label = "cloud LLM agent (Claude)"
    elif args.local:
        picker_label = f"local LLM via Ollama ({args.local_model} @ {args.local_host})"
    else:
        picker_label = "numeric (pure Python)"
    print(f"k range:    [{centres_min}, {centres_max}]")
    print(f"out_path:   {out_path}")
    print(f"picker:     {picker_label}")
    if suffix is not None:
        print(f"suffix:     {suffix!r}")

    print("\n--- syncing configs ---")
    sync_varnames_to_configs(varnames)
    if suffix is not None:
        set_zscores_suffix_in_config(suffix)
    cfg = load_config()

    if args.skip_sweep:
        print("\n[skip-sweep] reusing existing elbow plots in", out_path)
    else:
        cfg["optimization"] = True
        save_config(cfg)
        rc = run_phase_subprocess("fcm", varnames if len(varnames) == 1 else None)
        if rc != 0:
            print(f"\n[FATAL] sweep failed with exit {rc}")
            sys.exit(rc)
        cfg = load_config()

    if args.local:
        from agents.local_k_picker import propose_k_for_varnames_local
        print(f"\n=== invoking local LLM k-picker  "
              f"(Ollama @ {args.local_host}, model={args.local_model}) ===")
        try:
            proposals = propose_k_for_varnames_local(
                varnames=varnames,
                out_fcm_root=out_path,
                centres_min=centres_min,
                centres_max=centres_max,
                model=args.local_model,
                host=args.local_host,
                tolerance_pct=args.tolerance_pct,
                min_cluster_size=args.min_cluster_size,
            )
        except Exception as e:
            print(f"[FATAL] local LLM picker failed: {e}")
            print(f"Hints: is Ollama running? Did you `ollama pull "
                  f"{args.local_model}` first? See SETUP_LOCAL_LLM.md.")
            sys.exit(1)
    elif args.agent:
        from agents.fcm_k_picker import propose_k_for_varnames
        print("\n=== invoking cloud LLM k-picker agent ===")
        proposals = asyncio.run(
            propose_k_for_varnames(
                varnames=varnames,
                out_fcm_root=out_path,
                centres_min=centres_min,
                centres_max=centres_max,
                model=args.model,
                verbose=args.verbose,
            )
        )
    else:
        print(f"\n=== invoking numeric k-picker  "
              f"(tolerance={args.tolerance_pct}%, "
              f"min_cluster_size={args.min_cluster_size}) ===")
        proposals = propose_k_for_varnames_numeric(
            varnames=varnames,
            out_fcm_root=out_path,
            centres_min=centres_min,
            centres_max=centres_max,
            tolerance_pct=args.tolerance_pct,
            min_cluster_size=args.min_cluster_size,
            uptick_threshold=args.uptick_threshold,
        )

    if args.auto_confirm:
        print_proposal_table(proposals)
        print("[auto-confirm] proceeding without user check")
        final = proposals
    else:
        final = interactive_confirm(
            proposals, centres_min, centres_max, out_path,
            min_cluster_size=args.min_cluster_size,
        )

    chosen = cfg.get("chosen_classes") or {}
    for p in final:
        chosen[p.varname] = int(p.k)
    cfg["chosen_classes"] = chosen
    cfg["optimization"] = False
    save_config(cfg)
    print(f"\nwrote chosen_classes for {len(final)} varnames; "
          f"optimization=false in {CONFIG_PATH}")

    decided_varnames = [p.varname for p in final]
    if len(decided_varnames) != len(varnames):
        print("\n--- re-syncing configs to skip-filtered subset ---")
        sync_varnames_to_configs(decided_varnames)

    if args.skip_final:
        print("[skip-final] stopping before final FCM fit.")
        return

    print("\n=== running final FCM fit ===")
    rc = run_phase_subprocess("fcm", decided_varnames if len(decided_varnames) == 1 else None)
    if rc != 0:
        print(f"\n[FATAL] final fit failed with exit {rc}")
        sys.exit(rc)

    missing = verify_final_outputs(decided_varnames, out_path)
    if missing:
        print(f"\n[WARN] missing <varname>_fcm.csv for: {missing}")
        sys.exit(1)
    print(f"\n[OK] final FCM csv present for all {len(decided_varnames)} varnames.")

    if args.skip_downstream:
        print("[skip-downstream] stopping after FCM; not running LDA or z-scores.")
        return

    print("\n=== running LDA ===")
    rc = run_phase_subprocess("lda", decided_varnames if len(decided_varnames) == 1 else None)
    if rc != 0:
        print(f"\n[FATAL] LDA failed with exit {rc}")
        sys.exit(rc)
    lda_root = (PROJECT_ROOT / "data" / "lda").resolve()
    lda_missing = [v for v in decided_varnames if not (lda_root / v / f"{v}_lda.csv").is_file()]
    if lda_missing:
        print(f"\n[WARN] missing <varname>_lda.csv for: {lda_missing}")
        sys.exit(1)
    print(f"[OK] LDA csv present for all {len(decided_varnames)} varnames.")

    print("\n=== running z-scores ===")
    rc = run_phase_subprocess("zscores", decided_varnames if len(decided_varnames) == 1 else None)
    if rc != 0:
        print(f"\n[FATAL] z-scores failed with exit {rc}")
        sys.exit(rc)
    zs_root = (PROJECT_ROOT / "data" / "zscores").resolve()
    zs_missing = []
    suffix_for_check = suffix if suffix is not None else ""
    for v in decided_varnames:
        expected = zs_root / v / f"{v}_zscores{suffix_for_check}.csv"
        if not expected.is_file():
            zs_missing.append(v)
    if zs_missing:
        print(f"\n[WARN] missing <varname>_zscores{suffix_for_check}.csv for: {zs_missing}")
        sys.exit(1)
    print(f"[OK] z-scores csv present for all {len(decided_varnames)} varnames.")

    print(f"\n=== pipeline complete: {len(decided_varnames)} varnames -> FCM -> LDA -> z-scores ===")


if __name__ == "__main__":
    main()
