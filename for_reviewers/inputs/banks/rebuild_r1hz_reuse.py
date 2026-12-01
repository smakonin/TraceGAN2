"""Rebuild the Table I measured-window control from the published R1Hz power.csv."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--power-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".npz":
        parser.error("--output must be a new .npz file")

    recipe = json.loads(
        Path(__file__).with_name("r1hz-reuse-recipe.json").read_text()
    )
    classes = recipe["classes"]
    samples = recipe["window_size"]
    starts = np.array(
        [entry["starts_unix_seconds"] for entry in classes], dtype=np.int64
    ).T.flatten()
    columns = [entry["column"] for entry in classes]
    labels = np.tile(np.arange(len(columns), dtype=np.int64), recipe["waveforms_per_class"])
    first = int(starts.min())
    end = int(starts.max()) + samples
    powers = np.full((len(columns), end - first), np.nan, dtype=np.float32)
    clean = np.zeros(end - first, dtype=np.bool_)

    with args.power_csv.open(newline="", encoding="utf-8-sig") as source:
        rows = csv.DictReader(source)
        required = {"unix_ts", "marker", *columns}
        if not required.issubset(rows.fieldnames or ()):
            raise SystemExit("Use the published R1Hz power.csv with its original headers")
        for row in rows:
            timestamp = int(row["unix_ts"])
            if timestamp >= end:
                break
            if timestamp >= first and not row["marker"]:
                slot = timestamp - first
                if clean[slot]:
                    raise SystemExit(f"Duplicate R1Hz UTC second {timestamp}")
                clean[slot] = True
                powers[:, slot] = [float(row[c]) if row[c] else np.nan for c in columns]

    watts = np.empty((len(labels), 1, samples), dtype=np.float32)
    ids = []
    for slot, (class_index, start) in enumerate(zip(labels, starts, strict=True)):
        window = slice(start - first, start - first + samples)
        values = powers[class_index, window]
        if not clean[window].all() or not np.isfinite(values).all():
            raise SystemExit(f"Incomplete or marked frozen window for {columns[class_index]} at {start}")
        watts[slot, 0] = values
        ids.append(f"r1hz:{columns[class_index]}:{start}")

    with TemporaryDirectory(dir=args.output.parent) as workspace:
        candidate = Path(workspace) / "reuse.npz"
        np.savez_compressed(candidate, watts=watts, labels=labels, sample_ids=ids)
        with candidate.open("rb") as artifact:
            digest = hashlib.file_digest(artifact, "sha256").hexdigest()
        if digest != recipe["expected_bank_sha256"]:
            raise SystemExit(f"Bank byte mismatch. Received SHA-256 {digest}")
        os.link(candidate, args.output)
    print(f"{digest}  {args.output}")


if __name__ == "__main__":
    main()
