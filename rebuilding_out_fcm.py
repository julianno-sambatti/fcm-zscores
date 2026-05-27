#!/usr/bin/env python3

from pathlib import Path
import pandas as pd

BASE_DIR = Path(".")
INPUT_FILE = BASE_DIR / "data/input" / "gt9_SV_LD_fall23.csv"
OUT_FCM_DIR = BASE_DIR / "data/out_fcm"
ID_COL = "PLOT_ID"

base_df = pd.read_csv(INPUT_FILE)

if ID_COL not in base_df.columns:
    raise ValueError(f"{ID_COL} not found in {INPUT_FILE}")

for var_dir in OUT_FCM_DIR.iterdir():
    if not var_dir.is_dir():
        continue

    var_name = var_dir.name
    fcm_file = var_dir / f"{var_name}_fcm.csv"
    class_col = f"{var_name}_fcm_class"

    if not fcm_file.exists():
        print(f"Skipping {var_dir}: missing {fcm_file.name}")
        continue

    fcm_df = pd.read_csv(fcm_file)

    if ID_COL not in fcm_df.columns:
        print(f"Skipping {fcm_file}: missing {ID_COL}")
        continue

    if class_col not in fcm_df.columns:
        print(f"Skipping {fcm_file}: missing {class_col}")
        continue

    class_df = fcm_df[[ID_COL, class_col]].copy()

    if class_df[ID_COL].duplicated().any():
        raise ValueError(f"Duplicate {ID_COL} values found in {fcm_file}")

    out_df = base_df.drop(columns=[class_col], errors="ignore").merge(
        class_df,
        on=ID_COL,
        how="left"
    )

    out_df.to_csv(fcm_file, index=False)

    print(f"Updated: {fcm_file} | rows: {len(out_df)} | class: {class_col}")

print("Done.")