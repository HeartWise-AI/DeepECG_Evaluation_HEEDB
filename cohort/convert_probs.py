"""Convert the four per-record probability CSVs (~44 GB) to float32 parquet.

Streaming: pyarrow's incremental CSV reader -> ParquetWriter, so peak RAM stays
in the low GB regardless of the 20 GB inputs.

Two things the raw CSVs force on us:
  * the 77 pattern names contain commas -> a real CSV parser is mandatory
  * `file_name` is `<basename>.base64` -> stripped here, once, so every
    downstream join is a plain equality on `basename`

MGH carries bert_gt; Emory does not. All prob columns are kept,
including MGH's bert_model, so the Emory GT proxy can be validated against MGH's
true bert_gt.
"""
import os
import csv
import re
import sys
import time

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pv
import pyarrow.parquet as pq

ROOT = os.environ.get("HEEDB_ROOT", "/data/HEEDB")
SRC = f"{ROOT}/outputs"
DST = f"{ROOT}/demographics_analysis/cache"

FILES = [
    ("MGH",   "DeepECG-SSL", "wcr_77_classes_20251130_ecg_machine_diagnosis_probabilities.csv"),
    ("MGH",   "DeepECG-SL",  "efficientnetv2_77_classes_20251201_ecg_machine_diagnosis_probabilities.csv"),
    ("Emory", "DeepECG-SSL", "wcr_77_classes_20260327_ecg_machine_diagnosis_probabilities.csv"),
    ("Emory", "DeepECG-SL",  "efficientnetv2_77_classes_20260328_ecg_machine_diagnosis_probabilities.csv"),
]

SUFFIX_RE = re.compile(r"_(sig_model|bert_model|bert_gt)$")


def convert(site, model, fname):
    src = f"{SRC}/{fname}"
    out = f"{DST}/probs_{site}_{model}.parquet"
    t0 = time.time()

    with open(src, newline="") as fh:
        header = next(csv.reader(fh))

    prob_cols = [c for c in header if SUFFIX_RE.search(c)]
    assert header[0] == "file_name", header[0]
    assert len(prob_cols) == len(header) - 1

    # bert_gt is 0/1 but arrives as float; float32 everywhere keeps it simple and
    # halves the footprint vs the default float64.
    types = {c: pa.float32() for c in prob_cols}
    types["file_name"] = pa.string()

    reader = pv.open_csv(
        src,
        read_options=pv.ReadOptions(block_size=256 << 20),
        convert_options=pv.ConvertOptions(column_types=types),
    )

    writer = None
    rows = 0
    try:
        for batch in reader:
            tbl = pa.Table.from_batches([batch])
            base = pc.replace_substring_regex(
                tbl.column("file_name"), r"\.base64$", ""
            )
            tbl = tbl.drop(["file_name"]).add_column(
                0, pa.field("basename", pa.string()), base
            )
            if writer is None:
                writer = pq.ParquetWriter(out, tbl.schema, compression="zstd")
            writer.write_table(tbl)
            rows += tbl.num_rows
            if rows % 2_000_000 < batch.num_rows:
                print(f"  [{site}/{model}] {rows:,} rows  ({time.time()-t0:.0f}s)", flush=True)
    finally:
        if writer is not None:
            writer.close()

    print(f"DONE {site}/{model}: {rows:,} rows -> {out}  ({time.time()-t0:.0f}s)", flush=True)
    return rows


if __name__ == "__main__":
    want = sys.argv[1:] if len(sys.argv) > 1 else None
    for site, model, fname in FILES:
        if want and f"{site}_{model}" not in want:
            continue
        convert(site, model, fname)
