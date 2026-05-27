#!/usr/bin/env python3
"""
Parallel orchestrator for the FCM -> LDA -> z-scores pipeline.

Reads varnames from data/config/config_fcm.yml and dispatches one subprocess
per varname for the requested phase. Throttled to (cpu_count() - 1) workers
by default.

Usage:
    python3 run_parallel.py fcm
    python3 run_parallel.py lda
    python3 run_parallel.py zscores
    python3 run_parallel.py all                   # fcm -> lda -> zscores
    python3 run_parallel.py fcm --max-workers 4
    python3 run_parallel.py fcm --varname BPH     # single-target debug

The LDA and z-scores phases require their predecessor outputs to exist; the
orchestrator does not check that, so 'all' mode aborts if a phase fails.
"""

import argparse
import os
import subprocess
import sys
import yaml
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_varnames():
    cfg_path = os.path.join(SCRIPT_DIR, 'data/config/config_fcm.yml')
    with open(cfg_path) as fh:
        cfg = yaml.safe_load(fh)
    if 'varnames' in cfg and cfg['varnames']:
        return list(cfg['varnames'])
    if 'varname' in cfg:
        return [cfg['varname']]
    raise ValueError("config_fcm.yml has neither 'varnames' nor 'varname'")


def build_cmd(phase, varname):
    if phase == 'fcm':
        return ['Rscript', os.path.join(SCRIPT_DIR, 'fcmeans.R'),
                '--varname', varname]
    if phase == 'lda':
        return ['Rscript', os.path.join(SCRIPT_DIR, 'lda.R'),
                '--varname', varname]
    if phase == 'zscores':
        return ['python3', os.path.join(SCRIPT_DIR, 'calc_zscores.py'),
                '--varname', varname]
    raise ValueError(f"unknown phase: {phase}")


def run_one(phase, varname):
    """Returns (varname, returncode, log_tail)."""
    cmd = build_cmd(phase, varname)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    log = (proc.stdout or '') + (proc.stderr or '')
    log_tail = '\n'.join(log.strip().splitlines()[-8:])
    return varname, proc.returncode, log_tail


def run_phase(phase, varnames, max_workers):
    """Returns 0 if every subprocess succeeded, 1 otherwise."""
    print(f"\n=== phase: {phase}  varnames: {varnames}  workers: {max_workers} ===")
    failed = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(run_one, phase, v): v for v in varnames}
        for fut in as_completed(futs):
            v, rc, tail = fut.result()
            status = "OK" if rc == 0 else f"FAIL (exit {rc})"
            print(f"  [{phase}] {v}: {status}")
            # Always print the tail of the subprocess log so it is obvious
            # whether the script actually wrote outputs or just exited
            # cleanly without doing the work.
            for line in tail.splitlines():
                print(f"      {line}")
            if rc != 0:
                failed.append(v)
    if failed:
        print(f"\n  {phase}: {len(failed)} of {len(varnames)} failed: {failed}")
        return 1
    print(f"  {phase}: all {len(varnames)} succeeded")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('phase', choices=['fcm', 'lda', 'zscores', 'all'])
    parser.add_argument(
        '--max-workers', type=int,
        default=max(cpu_count() - 1, 1),
        help="default: cpu_count() - 1",
    )
    parser.add_argument(
        '--varname',
        help="run a single varname instead of the full list",
    )
    args = parser.parse_args()

    if args.varname:
        varnames = [args.varname]
    else:
        varnames = load_varnames()

    phases = ['fcm', 'lda', 'zscores'] if args.phase == 'all' else [args.phase]

    rc = 0
    for ph in phases:
        if run_phase(ph, varnames, args.max_workers) != 0:
            rc = 1
            if args.phase == 'all':
                print(f"  aborting: {ph} had failures, skipping later phases")
                break
    sys.exit(rc)


if __name__ == '__main__':
    main()
