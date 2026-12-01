# Reproduce Table I

Table I compares the deployed HLST waveform bank, a flat hourly guide, and the same HLST scheduler with measured R1Hz fitting windows. It covers three weeks from SmartNIALMeter Buildings 06 and 19. The frozen case weeks, masks, guides, measurement rules, seed list, and meter boundaries are in [archive/freeze](archive/freeze/README.md).

## Inputs and environment

- Use the extracted generator source at commit `ac27dc0f1f2dfa4bb3c230ab0528d43ded3ef632` from the package. The replay checks all five generator files against their frozen hashes.
- The shared HLST bank is `inputs/banks/revised-7.npz` relative to the package root. Rebuild the empirical bank with 128 unmarked R1Hz fitting windows per appliance from `power.csv`. Extract it from `power.csv.zip` in the [final processed release](https://doi.org/10.7910/DVN/TCWUXE). The [package command](../README.md#table-i) preserves the exact donor windows and byte-level SHA-256. Pass the resulting NPZ with `--empirical-bank`. The frozen donor identities and marker check are in [archive/provenance](archive/provenance/).
- Obtain the unprocessed SmartNIALMeter `raw.7z` from [Zenodo version 1](https://doi.org/10.5281/zenodo.10875988) under the publisher's terms. Use a 7z-compatible extractor to extract the ten named files in [source-members.csv](archive/freeze/source-members.csv) to a directory that contains `raw/building_06` and `raw/building_19`, retaining the archive member names. Use the raw files, since the publisher's preprocessed files can fill source gaps. The launcher reads and verifies all ten raw HDF5 files by SHA-256. They are acquired separately from this package.
- Use Python 3.12.14 with NumPy 2.5.4, pandas 2.2.3, PyTables 3.11.1, and Matplotlib 3.11.2. The [archived environment](archive/environment.txt) records the full environment used. The archived launch script also requires `shasum`. PDF appearances can vary with fonts and platform.

## Run and verify

Complete the [shared setup](../README.md#set-up), then set `SMARTNIAL_ROOT` and rebuild `MEASURED_REUSE_NPZ` using the [Table I instructions](../README.md#table-i). From `for_reviewers/` in the same shell, run the wrapper with a fresh output directory. No network access is needed once the source files and banks are available.

```sh
"$PYTHON" -B table-i/run_table_i.py \
  --generator-tree "$TRACEGAN_SOURCE" \
  --smartnialmeter-root "$SMARTNIAL_ROOT" \
  --empirical-bank "$MEASURED_REUSE_NPZ" \
  --output "$WORK/table-i-run"
```

The launcher checks the rebuilt bank digest and stages it under the original basename when needed to match the archived recipe.

The launcher writes a working copy of the two archived Python drivers to the requested output directory. Its `path-relocation.diff` shows the path-only substitutions. The archived study recipes and results are retained under [archive](archive/README.md). Host paths in the freeze documentation and path-bearing input metadata are represented by aliases, with [original and portable hashes](archive/path-aliases.json). The case input hashes, bank digests, masks, numerical procedures, and seed settings are preserved.

The run produces 18 scheduled traces and event ledgers and three flat hourly traces. It checks their exact SHA-256 hashes, all 14 scoring CSVs, and 18 archived manifest recipe, input, CSV, and source identities. Full manifest and plot checksums are retained as historical receipts. Generated PDF byte identity is outside the score acceptance check.

Open `case-week.csv` for each Table I case and `case-equal-home.csv` for equal-home means, in watts. The primary equal-home values are 932.15 W for the flat guide, 937.87 W for HLST, and 970.21 W for measured-window reuse. The complete-eligible-minute sensitivity is 963.60 W, 978.33 W, and 1,020.29 W. Check `switch-equal-home.csv` and `switch.csv` for rates and counts. The run writes `replay-verification.json` on successful verification.

A fresh run of this workflow using the extracted release source reproduced all 53 checked CSVs and all 18 checked manifest identities. [Verification receipt](evidence/verified-replay.json) · [Path relocation diff](evidence/path-relocation.diff)
