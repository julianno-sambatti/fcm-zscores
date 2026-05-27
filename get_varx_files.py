#!/usr/bin/env python3

from pathlib import Path
import shutil
import pandas as pd

# 🔴 source VARX location
SRC_BASE = Path("/mnt/s/2054/2/03_MappingAnalysisData/02_Data/06_modelling/1st_iteration/ti/gt9_LD_ti/")

# 🟢 project base
DST_BASE = Path("./data")
INPUT_DIR = DST_BASE / "input"
OUT_FCM_DIR = DST_BASE / "out_fcm"

INPUT_DIR.mkdir(parents=True, exist_ok=True)

for var_dir in SRC_BASE.iterdir():
    if not var_dir.is_dir():
        continue

    var_name = var_dir.name

    src_varx = var_dir / "boruta" / "output" / "new_VARX.csv"
    dst_varx = INPUT_DIR / f"new_VARX_{var_name}.csv"

    if not src_varx.exists():
        print(f"Skipping {var_name}: missing VARX file")
        continue

    # --- copy VARX file ---
    shutil.copy2(src_varx, dst_varx)
    print(f"Copied VARX: {src_varx} -> {dst_varx}")

    # --- read VARX and extract X predictors ---
    vars_df = pd.read_csv(dst_varx)

    if "varName" not in vars_df.columns or "IO" not in vars_df.columns:
        print(f"Skipping {var_name}: invalid VARX format")
        continue

    x_vars = vars_df.loc[vars_df["IO"] == "X", "varName"].tolist()

    if len(x_vars) == 0:
        print(f"Skipping {var_name}: no X predictors")
        continue

    # --- load corresponding FCM file ---
    fcm_file = OUT_FCM_DIR / var_name / f"{var_name}_fcm.csv"

    if not fcm_file.exists():
        print(f"Skipping {var_name}: missing FCM file {fcm_file}")
        continue

    df = pd.read_csv(fcm_file)

    missing_cols = [c for c in x_vars if c not in df.columns]
    if missing_cols:
        print(f"{var_name}: dropping missing predictors: {missing_cols}")
        x_vars = [c for c in x_vars if c in df.columns]

    if len(x_vars) == 0:
        print(f"Skipping {var_name}: no valid predictors after alignment")
        continue

    # --- filter rows with NA only in X predictors ---
    n_before = len(df)
    df_clean = df.dropna(subset=x_vars)
    n_after = len(df_clean)

    # --- overwrite file ---
    df_clean.to_csv(fcm_file, index=False)

    print(
        f"{var_name}: cleaned FCM | rows before: {n_before} | after: {n_after} | removed: {n_before - n_after}"
    )

print("Done.")