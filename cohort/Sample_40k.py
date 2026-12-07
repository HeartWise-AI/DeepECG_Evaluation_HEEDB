import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def clean_text(x: str) -> str:
    if not isinstance(x, str):
        return ""
    return " ".join(str(x).strip().split())


def add_expected_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1) ecg_machine_diagnosis à partir de diagnosis_text si présente
    if "diagnosis_text" in df.columns:
        df["ecg_machine_diagnosis"] = df["diagnosis_text"].apply(clean_text)
    else:
        df["ecg_machine_diagnosis"] = ""

    # 2) 77_classes_ecg_file_name à partir du basename de npy_path
    def pick_basename(row) -> str | None:
        p = row.get("npy_path", None)
        if isinstance(p, str) and p.strip():
            return Path(p).name
        return None

    df["77_classes_ecg_file_name"] = df.apply(pick_basename, axis=1)

    # Filtrer les lignes sans texte ou sans filename
    before = len(df)
    mask_valid = (
        df["ecg_machine_diagnosis"].astype(str).str.len().gt(0)
        & df["77_classes_ecg_file_name"].notna()
    )
    df = df.loc[mask_valid].copy()
    dropped = before - len(df)
    print(f"[INFO] Dropped {dropped} rows missing diagnosis or filename.")
    return df


def sample_rows(df: pd.DataFrame, n_rows: int, deterministic: bool, id_col: str) -> pd.DataFrame:
    n_rows = min(n_rows, len(df))
    if n_rows <= 0:
        raise ValueError("n_rows must be > 0.")

    if deterministic:
        if id_col not in df.columns:
            raise ValueError(
                f"Deterministic sampling requested but id_col '{id_col}' not in DataFrame columns."
            )
        tmp = df.assign(
            _h=pd.util.hash_pandas_object(df[id_col], index=False)
        ).sort_values("_h", kind="mergesort")
        out = tmp.head(n_rows).drop(columns="_h").reset_index(drop=True)
        print(f"[INFO] Deterministic sample of {n_rows} rows using id_col='{id_col}'.")
    else:
        out = df.sample(n=n_rows, replace=False, random_state=123).reset_index(drop=True)
        print(f"[INFO] Random sample of {n_rows} rows (random_state=123).")

    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sample N rows from a large Harvard-Emory ECG parquet, "
            "add 2 columns, and write Parquet + CSV."
        )
    )
    parser.add_argument(
        "--input-parquet",
        required=True,
        help="Path to the big merged Harvard-Emory parquet file.",
    )
    parser.add_argument(
        "--n-rows",
        type=int,
        default=40000,
        help="Number of rows to sample (default: 40000).",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Use deterministic sampling based on a hash of --id-col (default: filename).",
    )
    parser.add_argument(
        "--id-col",
        type=str,
        default="filename",
        help="Column used for deterministic sampling when --deterministic is set (default: filename).",
    )
    parser.add_argument(
        "--output-parquet",
        type=str,
        default=None,
        help="Output parquet path. If not provided, derived from input name and n_rows.",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help=(
            "Output CSV path. If not provided, defaults to "
            "/volume/DeepECG_Docker/inputs/data_rows_SAMPLE_<N>.csv"
        ),
    )
    parser.add_argument(
        "--repo-root",
        type=str,
        default="/volume/DeepECG_Docker",
        help="Root of DeepECG_Docker repo (used if --output-csv not provided).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_parquet = Path(args.input_parquet)
    if not input_parquet.is_file():
        raise FileNotFoundError(f"Input parquet not found: {input_parquet}")

    print(f"[INFO] Reading full parquet: {input_parquet}")
    df_full = pd.read_parquet(input_parquet)
    print(f"[INFO] Full dataframe shape: {df_full.shape}")

    df_sample = sample_rows(df_full, args.n_rows, args.deterministic, args.id_col)
    print(f"[INFO] Sample shape before adding columns: {df_sample.shape}")

    df_final = add_expected_columns(df_sample)
    print(f"[INFO] Final dataframe shape after adding columns: {df_final.shape}")

    # Déterminer le chemin de sortie Parquet
    if args.output_parquet is not None:
        out_parquet = Path(args.output_parquet)
    else:
        out_parquet = input_parquet.with_name(
            f"{input_parquet.stem}_sample_{min(args.n_rows, len(df_full))}_with_expected_cols.parquet"
        )

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Writing Parquet to: {out_parquet}")
    df_final.to_parquet(out_parquet, index=False)
    print("[INFO] Parquet written.")

    # Déterminer le chemin de sortie CSV
    if args.output_csv is not None:
        out_csv = Path(args.output_csv)
    else:
        repo_root = Path(args.repo_root)
        inputs = repo_root / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        out_csv = inputs / f"data_rows_SAMPLE_{min(args.n_rows, len(df_full))}.csv"

    print(f"[INFO] Writing CSV to: {out_csv}")
    df_final.to_csv(out_csv, index=False)
    print("[INFO] CSV written.")

    print("\n[SUMMARY]")
    print(f"  Input parquet:  {input_parquet}")
    print(f"  Rows in full:   {len(df_full)}")
    print(f"  Rows requested: {args.n_rows}")
    print(f"  Rows in final:  {len(df_final)}")
    print(f"  Parquet out:    {out_parquet}")
    print(f"  CSV out:        {out_csv}")


if __name__ == "__main__":
    main()