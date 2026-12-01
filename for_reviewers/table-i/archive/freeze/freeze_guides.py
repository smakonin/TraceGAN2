"""Pin measured UTC weeks and estimated hourly guides before any model run."""
import argparse
from datetime import timedelta
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd

DAYS_PER_WEEK = 7
MINUTES_PER_WEEK = 10080
CELLS_PER_MINUTE = 12
CELLS_PER_HOUR = 720
CELL_NS = 5_000_000_000
MIN_HOUR_CELLS = 648
MAX_HOUR_MISSING_RUN = 24
MIN_MINUTE_CELLS = 9
MIN_PEAK_HOURS = 152
MIN_PAIR_MINUTES = 8568
MIN_JOINT_MINUTES = 8064
MIN_JOINT_DAY_MINUTES = 1008
HOME_WEEKS = 2
WEEK_SPACING_DAYS = 28
SOURCE_BOUNDS = {"06": ("2018-05-08", "2019-07-05"),
                 "19": ("2020-02-13", "2020-09-06")}
MEMBERS = {"site": "cii-adapter", "fridge": "fridge", "washer": "washing_machine",
           "dryer": "tumble_dryer", "dishwasher": "dishwasher"}
APPLIANCES = ("fridge", "washer", "dryer", "dishwasher")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_sources(source, identity):
    rows = []
    for member in identity["members"]:
        path = source / member["archive_member"]
        sha = hashlib.sha256()
        crc = 0
        with path.open("rb") as stream:
            for data in iter(lambda: stream.read(8 * 1024**2), b""):
                sha.update(data)
                crc = zlib.crc32(data, crc)
        assert path.stat().st_size == member["bytes"], path
        assert f"{crc:08x}" == member["crc32"], path
        rows.append(member | {"sha256": sha.hexdigest()})
    return rows


def source_columns(home, channel):
    if channel == "site":
        return [f"{quantity} L{phase}" for quantity in ("Voltage", "Current", "Power Factor")
                for phase in (1, 2, 3)]
    if home == "06" and channel == "washer":
        return [f"Active Power L{phase}" for phase in (1, 2, 3)]
    return ["Active Power"]


def observed_cells(source, home, channel, start):
    end = start + timedelta(days=DAYS_PER_WEEK)
    path = source / "raw" / f"building_{home}" / f"{MEMBERS[channel]}.h5"
    columns = source_columns(home, channel)
    lower = start.tz_localize(None).isoformat()
    upper = end.tz_localize(None).isoformat()
    with pd.HDFStore(path, "r") as store:
        frame = store.select("data", where=[f"index >= '{lower}'", f"index < '{upper}'"], columns=columns)
    frame.index = pd.to_datetime(frame.index, utc=True)
    frame = frame.loc[(frame.index >= start) & (frame.index < end), columns]
    duplicates = frame.index.duplicated(keep=False)
    if duplicates.any():
        distinct = frame.loc[duplicates].groupby(level=0).nunique(dropna=False)
        frame = frame.loc[~frame.index.isin(distinct.index[distinct.gt(1).any(axis=1)])]
        frame = frame.loc[~frame.index.duplicated()]

    values = frame.to_numpy(dtype=np.float64)
    valid = np.isfinite(values).all(axis=1) & (values >= 0).all(axis=1)
    if channel == "site":
        factors = values[:, 6:9]
        valid &= (factors <= 1).all(axis=1)
        watts = (values[:, :3] * values[:, 3:6] * factors).sum(axis=1)
    else:
        watts = values.sum(axis=1)
    valid &= np.isfinite(watts)
    idx = ((frame.index.as_unit("ns").asi8[valid] - start.value) // CELL_NS)
    counts = np.bincount(idx, minlength=MINUTES_PER_WEEK * CELLS_PER_MINUTE)
    sums = np.bincount(idx, weights=watts[valid], minlength=counts.size)
    cells = np.full(counts.size, np.nan)
    np.divide(sums, counts, out=cells, where=counts != 0)
    return cells.reshape(MINUTES_PER_WEEK, CELLS_PER_MINUTE)


def longest_absence(cells):
    runs = np.flatnonzero(np.diff(np.r_[False, ~cells, False]))
    return int((runs[1::2] - runs[::2]).max(initial=0))


def masks_for(source, home, start, site_seen):
    appliance_seen = {name: np.isfinite(observed_cells(source,home,name,start))
                      for name in APPLIANCES}
    all_seen = np.logical_and.reduce([site_seen, *appliance_seen.values()])
    flags = {name: (site_seen & a).sum(axis=1) >= MIN_MINUTE_CELLS
             for name, a in appliance_seen.items()}
    flags["all_four"] = all_seen.sum(axis=1) >= MIN_MINUTE_CELLS
    flags["site"] = site_seen.sum(axis=1) >= MIN_MINUTE_CELLS
    return flags


def candidate_starts(home):
    start, end = SOURCE_BOUNDS[home]
    days = pd.date_range(start, end, freq="W-MON", tz="UTC")
    for first in days:
        stop = first + timedelta(days=DAYS_PER_WEEK)
        if stop > pd.Timestamp(end, tz="UTC"):
            continue
        if home == "06":
            replaced = pd.Timestamp("2018-12-03", tz="Europe/Zurich")
            if first < replaced + timedelta(days=1) and stop > replaced:
                continue
        yield first


def write_case(output, home, start, site, flags, coverage, gaps, site_counts):
    case_id = f"snm-{home}-{start:%Y%m%d}"
    folder = output / case_id
    folder.mkdir(exist_ok=True)
    end = start + timedelta(days=DAYS_PER_WEEK)
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    minutes = pd.date_range(start, end, freq="min", inclusive="left")
    # This is an observed-cell hourly mean, scaled to one elapsed hour.
    energy = np.nanmean(site.reshape(-1,CELLS_PER_HOUR), axis=1) / 1000
    guide_path = folder / "hourly-guide.csv"
    pd.DataFrame({"timestamp":hours.strftime("%Y-%m-%dT%H:%M:%SZ"),"energy_kWh":energy}).to_csv(
        guide_path, index=False, float_format="%.12f")
    mask_path = folder / "minute-masks.csv"
    data = pd.DataFrame({name: mask.astype(np.int8) for name, mask in flags.items()})
    data.insert(0,"minute_start_unix_s",minutes.as_unit("s").asi8)
    data.to_csv(mask_path,index=False)
    coverage_path = folder / "hour-support.csv"
    pd.DataFrame({
        "timestamp":hours.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "observed_site_cells":coverage, "max_missing_run_cells_in_hour":gaps,
        "eligible_site_minutes":site_counts,
        "primary_peak_hour":(site_counts>=54).astype(np.int8),
        "complete_peak_hour":(site_counts==60).astype(np.int8),
    }).to_csv(coverage_path,index=False)
    return {
        "case":case_id,"home":home,"start_utc":start.isoformat(),"end_exclusive_utc":end.isoformat(),
        "hours":len(energy),"guide_file":str(guide_path.relative_to(output)),
        "guide_sha256":digest(guide_path),"mask_sha256":digest(mask_path),
        "hours_support_sha256":digest(coverage_path),
        "min_site_cells_per_hour":int(coverage.min()),
        "max_missing_site_cells_run":int(gaps.max()),
        "peak_hours":int((site_counts>=54).sum()),"complete_peak_hours":int((site_counts==60).sum()),
        **{f"{key}_minutes":int(flag.sum()) for key, flag in flags.items()},
    }


def freeze(source, output):
    output.mkdir(parents=True,exist_ok=True)
    archive = Path(__file__).with_name("archive-source.json")
    sources = verify_sources(source, json.loads(archive.read_text()))
    pd.DataFrame(sources).to_csv(output/"source-members.csv",index=False)
    screens = []
    cases = []
    for home in SOURCE_BOUNDS:
        chosen = []
        for start in candidate_starts(home):
            if chosen and start < chosen[-1] + timedelta(days=WEEK_SPACING_DAYS):
                continue
            site = observed_cells(source,home,"site",start)
            seen = np.isfinite(site)
            grid = seen.reshape(-1,CELLS_PER_HOUR)
            coverage = grid.sum(axis=1)
            gaps = np.array([longest_absence(hour) for hour in grid])
            site_count = (seen.sum(axis=1)>=MIN_MINUTE_CELLS).reshape(-1,60).sum(axis=1)
            record = {
                "home":home,"start_utc":start.isoformat(),"min_site_cells":int(coverage.min()),
                "max_site_gap_cells":int(gaps.max()),"peak_hours":int((site_count>=54).sum()),
                "each_pair_minutes":None,"all_four_minutes":None,"worst_all_four_day":None,
            }
            screens.append(record)
            if (coverage.min()<MIN_HOUR_CELLS or gaps.max()>MAX_HOUR_MISSING_RUN
                    or (site_count>=54).sum()<MIN_PEAK_HOURS):
                record["status"] = "site_coverage"
                continue
            flags = masks_for(source,home,start,seen)
            joint = flags["all_four"]
            pair_min = min(int(flags[name].sum()) for name in APPLIANCES)
            day_min = int(joint.reshape(7,-1).sum(axis=1).min())
            record.update(each_pair_minutes=pair_min, all_four_minutes=int(joint.sum()),
                          worst_all_four_day=day_min)
            if pair_min<MIN_PAIR_MINUTES or joint.sum()<MIN_JOINT_MINUTES or day_min<MIN_JOINT_DAY_MINUTES:
                record["status"] = "appliance_coverage"
                continue
            record["status"] = "selected"
            result = write_case(output,home,start,site,flags,coverage,gaps,site_count)
            cases.append(result)
            chosen.append(start)
            print(json.dumps(result),flush=True)
            if len(chosen) == HOME_WEEKS:
                break
        if not chosen:
            print(f"{home}: no eligible week",flush=True)
    pd.DataFrame(screens).to_csv(output/"coverage-screen.csv",index=False)
    pd.DataFrame(cases).to_csv(output/"test-cases.csv",index=False)
    if len({row["home"] for row in cases})!=len(SOURCE_BOUNDS):
        raise RuntimeError("At least one required physical home has no eligible week")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    options=parser.parse_args()
    freeze(options.source,options.output)
