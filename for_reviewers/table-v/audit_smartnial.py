"""Regenerate the SmartNIALMeter pre-outcome coverage and masks from raw meters."""
import argparse
import csv
from datetime import timedelta
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd

CHANNELS = ("cii-adapter", "fridge", "washing_machine", "tumble_dryer", "dishwasher")
MINUTES = 7 * 24 * 60
SUBINTERVALS = 12
MIN_CELLS = 9
INTERVAL_NS = 5_000_000_000
# First and last eligible UTC Monday boundaries from published channel metadata.
BOUNDARIES = {
    "03": ("2020-04-13", "2020-09-21"),
    "04": ("2018-09-03", "2020-11-16"),
    "05": ("2018-04-23", "2020-07-27"),
}
MAINTENANCE = {
    "04": (("2018-11-01", "2018-12-15"),),
    "05": (("2018-05-03", "2018-05-04"), ("2018-12-03", "2018-12-04")),
}
SHA_FIELDS = ("archive_member", "bytes", "crc32", "sha256")
CONTEXTS = {"ridge": (4, 0), "dae": (7, 7)}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_source(path, specification):
    digest = hashlib.sha256()
    crc = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
            crc = zlib.crc32(chunk, crc)
    crc32 = f"{crc:08x}"
    if path.stat().st_size != specification["bytes"] or crc32 != specification["crc32"]:
        raise ValueError(f"SmartNIALMeter member failed archive verification: {path}")
    return {field: specification[field] for field in ("archive_member", "bytes", "crc32")} | {
        "sha256": digest.hexdigest(),
    }


def source_columns(channel, home):
    if channel == "cii-adapter":
        return [f"{name} L{phase}" for name in ("Voltage", "Current", "Power Factor")
                for phase in (1, 2, 3)]
    if home == "03" and channel != "fridge":
        return [f"Active Power L{phase}" for phase in (1, 2, 3)]
    return ["Active Power"]


def native_rows(path, start, end, columns):
    lower = start.tz_localize(None).isoformat()
    upper = end.tz_localize(None).isoformat()
    with pd.HDFStore(path, "r") as store:
        frame = store.select("data", where=[f"index >= '{lower}'", f"index < '{upper}'"],
                             columns=columns)
    frame.index = pd.to_datetime(frame.index, utc=True)
    frame = frame.loc[(frame.index >= start) & (frame.index < end), columns]
    # Equal raw duplicates count once. A conflicting timestamp contributes no reading.
    duplicates = frame.index.duplicated(keep=False)
    if duplicates.any():
        repeated = frame.loc[duplicates]
        conflicting = repeated.groupby(level=0).nunique(dropna=False).gt(1).any(axis=1)
        frame = frame.loc[~frame.index.isin(conflicting.index[conflicting])]
        frame = frame.loc[~frame.index.duplicated()]
    return frame


def meter_cells(path, channel, home, start, end):
    frame = native_rows(path, start, end, source_columns(channel, home))
    values = frame.to_numpy(dtype=np.float64)
    valid = np.isfinite(values).all(axis=1) & (values >= 0).all(axis=1)
    if channel == "cii-adapter":
        factors = values[:, 6:9]
        valid &= (factors <= 1).all(axis=1)
        watts = (values[:, :3] * values[:, 3:6] * factors).sum(axis=1)
    else:
        watts = values.sum(axis=1)
    valid &= np.isfinite(watts)
    offsets = ((frame.index.as_unit("ns").asi8[valid] - start.value) // INTERVAL_NS)
    counts = np.bincount(offsets, minlength=MINUTES * SUBINTERVALS)
    sums = np.bincount(offsets, weights=watts[valid], minlength=counts.size)
    cells = np.full(counts.size, np.nan)
    np.divide(sums, counts, out=cells, where=counts != 0)
    return cells.reshape(MINUTES, SUBINTERVALS)


def context_mask(valid, left, right):
    count = left + right + 1
    matches = np.convolve(valid.astype(int), np.ones(count, dtype=int), mode="valid") == count
    return np.pad(matches, (left, right))


def read_week(paths, home, start):
    end = start + timedelta(days=7)
    cells = np.stack([meter_cells(path, channel, home, start, end)
                      for path, channel in zip(paths, CHANNELS, strict=True)])
    finite = np.isfinite(cells)
    common_counts = finite.all(axis=0).sum(axis=1)
    site_valid = finite[0].sum(axis=1) >= MIN_CELLS
    pair_counts = (finite[0] & finite[1:]).sum(axis=2)
    masks = {
        "site": site_valid,
        "all_four": common_counts >= MIN_CELLS,
    }
    for target, counts in zip(CHANNELS[1:], pair_counts, strict=True):
        masks[target] = counts >= MIN_CELLS
        for model, (left, right) in CONTEXTS.items():
            masks[f"{model}_{target}"] = masks[target] & context_mask(site_valid, left, right)
    return cells, masks, common_counts


def eligible_starts(home):
    for start in pd.date_range(*BOUNDARIES[home], freq="W-MON", tz="UTC", inclusive="left"):
        end = start + timedelta(days=7)
        local_outages = (
            (pd.Timestamp(a, tz="Europe/Zurich"), pd.Timestamp(b, tz="Europe/Zurich"))
            for a, b in MAINTENANCE.get(home, ())
        )
        if not any(start < b and end > a for a, b in local_outages):
            yield start


def audit(source, output):
    output.mkdir(parents=True, exist_ok=True)
    archive = Path(__file__).with_name("archive-source.json")
    member_spec = {row["archive_member"]: row for row in json.loads(archive.read_text())["members"]}
    case_rows = []
    attempts = []
    sources = []
    for home in BOUNDARIES:
        paths = [source / "raw" / f"building_{home}" / (meter + ".h5") for meter in CHANNELS]
        print(f"Inspecting SmartNIALMeter {home}", flush=True)
        for path in paths:
            sources.append(verify_source(path, member_spec[path.relative_to(source).as_posix()]))
        for start in eligible_starts(home):
            _, masks, common_counts = read_week(paths, home, start)
            fridge = masks["fridge"]
            daily = fridge.reshape(7, -1).sum(axis=1)
            dae = int(masks["dae_fridge"].sum())
            # Require a majority of the elapsed week for the primary model.
            passed = fridge.sum() >= 9072 and daily.min() >= 1152 and dae >= 5040
            attempts.append(dict(home=home, start_utc=start.isoformat(),
                                 fridge=int(fridge.sum()), worst_day=int(daily.min()),
                                 dae_fridge=dae, all_four=int(masks["all_four"].sum()),
                                 selected=int(passed)))
            if not passed:
                continue
            end = start + timedelta(days=7)
            timestamps = pd.date_range(start, end, freq="min", inclusive="left")
            data = pd.DataFrame({name: mask.astype(np.int8) for name, mask in masks.items()})
            data.insert(0, "minute_start_unix_s", timestamps.as_unit("s").asi8)
            data["all_four_observed_cells"] = common_counts
            path = output / f"building-{home}-masks.csv"
            data.to_csv(path, index=False)
            summary = dict(home=home, start_utc=start.isoformat(), end_exclusive_utc=end.isoformat(),
                           mask_file=path.name, mask_sha256=sha256(path),
                           expected_minutes=MINUTES, all_complete=int((common_counts == 12).sum()))
            summary.update({name: int(mask.sum()) for name, mask in masks.items()})
            case_rows.append(summary)
            break
    pd.DataFrame(attempts).to_csv(output / "coverage-screen.csv", index=False)
    if len(case_rows) != len(BOUNDARIES):
        raise RuntimeError("One or more planned homes had no eligible week")
    pd.DataFrame(case_rows).to_csv(output / "test-cases.csv", index=False)
    with (output / "source-members.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SHA_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sources)
    print(json.dumps(case_rows, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    audit(args.source, args.output)
