#!/usr/bin/env python3

# Apply LDA scaling coefficients to the raw input data and write
# per-observation discriminant scores. Driven by config_zscores.yml.
#
# Output: <varname>_zscores<suffix>.csv with columns
#   PLOT_ID, <varname>, LD1_<varname>, LD2_<varname>, ...
#
# Per-varname subfolder layout: reads coefficients from
# data/lda/<varname>/<varname>_lda.csv and writes scores to
# data/zscores/<varname>/<varname>_zscores<suffix>.csv.
#
# This script processes ONE varname per invocation (--varname or single
# entry in varnames). run_parallel.py iterates the list.

import argparse
import os
import sys
import pandas as pd
import numpy as np
import yaml


def resolve_script_dir():
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except NameError:
        return None


def load_config(script_dir):
    candidates = [
        '/data/config/config_zscores.yml',
        './data/config/config_zscores.yml',
    ]
    if script_dir:
        candidates.append(
            os.path.join(script_dir, 'data/config/config_zscores.yml')
        )
    for cand in candidates:
        if os.path.exists(cand):
            print(f'reading config from {cand}')
            with open(cand) as fh:
                return yaml.safe_load(fh)
    raise FileNotFoundError(
        'Could not locate config_zscores.yml. Searched:\n  '
        + '\n  '.join(candidates)
    )


def pick_varname(cli_varname, cfg):
    if cli_varname:
        return cli_varname
    varnames = cfg.get('varnames')
    if varnames:
        if len(varnames) == 1:
            return varnames[0]
        raise ValueError(
            "config has multiple varnames; pass --varname <X> or use run_parallel.py"
        )
    if 'varname' in cfg:
        return cfg['varname']
    raise ValueError(
        "no varname found: provide --varname or set varnames in config_zscores.yml"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--varname', help="target variable to process")
    args = parser.parse_args()

    script_dir = resolve_script_dir()
    if script_dir:
        os.chdir(script_dir)
        print(f'cwd set to {os.getcwd()}')

    cfg = load_config(script_dir)
    varname = pick_varname(args.varname, cfg)
    print(f'processing varname: {varname}')

    input_path    = cfg['input_path']
    # Per-varname subfolders: lda.R writes data/lda/<varname>/ and we write
    # data/zscores/<varname>/.
    lda_path      = os.path.join(cfg['lda_path'],     varname)
    zscores_path  = os.path.join(cfg['zscores_path'], varname)
    data_filename = cfg['data_filename']
    plot_id       = cfg.get('plot_id', 'PLOT_ID')
    suffix        = cfg.get('suffix', '')

    coef_file = f'{varname}_lda.csv'

    os.makedirs(zscores_path, exist_ok=True)

    data = pd.read_csv(os.path.join(input_path, data_filename))
    coef = pd.read_csv(os.path.join(lda_path, coef_file))

    pred_names = coef['var'].tolist()
    ld_names   = [c for c in coef.columns if c != 'var']

    missing_preds = [p for p in pred_names if p not in data.columns]
    if missing_preds:
        raise KeyError(
            f'Predictors in {coef_file} not found in {data_filename}: '
            f'{missing_preds}'
        )
    for required in (plot_id, varname):
        if required not in data.columns:
            raise KeyError(f'Column {required!r} not found in {data_filename}')

    preds  = data[pred_names].astype(float).values
    coefs  = coef[ld_names].astype(float).values
    scores = preds @ coefs

    # LD column names get the same suffix as the output filename, so the
    # downstream consumer can tell columns produced by different runs apart
    # (e.g. LD1_M3D_ti vs LD1_M3D_legefi).
    out = pd.DataFrame(scores,
                   columns=[f'{ld}_{varname}{suffix}' for ld in ld_names])

    
    out.insert(0, varname, data[varname].values)
    out.insert(0, plot_id, data[plot_id].values)

    out_csv = os.path.join(zscores_path, f'{varname}_zscores{suffix}.csv')
    out.to_csv(out_csv, index=False)
    print(f'wrote {len(out)} z-score rows to {out_csv}')


if __name__ == '__main__':
    main()
