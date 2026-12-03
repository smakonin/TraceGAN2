# TraceGAN HLST reviewer replay

Use this package to reproduce Figure 3 and Tables I and V of *TraceGAN Household Load Synthesis Tool*. The workflows replay an archived waveform bank and scheduler. Obtain the original meter recordings from their publishers using the instructions for each result. [Data and licenses](DATA_AND_LICENSES.md)

The three runs use one waveform bank, `inputs/banks/revised-7.npz`, from the retained shared refiner (model seed 7). The [source archive](source/tracegan-runtime-ac27dc0.tar.gz) contains the exact household generator and DAE files from commit `ac27dc0f1f2dfa4bb3c230ab0528d43ded3ef632`, an empty package initializer for the DAE, and the applicable licenses and attribution. [Source file pins](source/source-pins.json) · [Manuscript fingerprints and bank pin](verification/paper-and-bank-pins.json)

| Result | What the replay verifies | Archived verification |
| --- | --- | --- |
| [Figure 3](#figure-3) | Hourly guide energy, 600 plotted minutes, and exact minute CSV and event ledger | [Figure 3 receipt](verification/fig3-fresh-replay.json) |
| [Table I](#table-i) | Same-guide comparisons, overlap and switching scores, and 53 CSV hashes | [Table I receipt](table-i/evidence/verified-replay.json) |
| [Table V](#table-v) | Paired refrigerator errors, the frozen test masks, and the scenario and score CSV hashes | [Table V receipt](table-v/evidence/reviewer-replay.json) |

## Set up

Run these commands from `for_reviewers/` in the same Bash session. The verified platform is macOS arm64 with CPython 3.12.14. Install the pinned wheels into a new environment. Keep inputs and work products outside the package. `shasum` is used by the preserved Table I runner.

```sh
python3.12 -B verify_bundle.py
WORK=$(mktemp -d "${TMPDIR:-/tmp}/tracegan-replay.XXXXXXXX")
mkdir "$WORK/source"
tar -xzf source/tracegan-runtime-ac27dc0.tar.gz -C "$WORK/source"
export TRACEGAN_SOURCE="$WORK/source/tracegan-runtime-ac27dc0"

python3.12 -m venv "$WORK/venv"
PYTHON="$WORK/venv/bin/python"
"$PYTHON" -m pip install --only-binary=:all: -r environment/requirements-macos-arm64-py312.txt
"$PYTHON" -m pip check
```

Once the environment and publisher inputs are available, all runs work offline. The checked outputs are CSVs, scores, and numeric trace values. Changes in platform, fonts, or rendering libraries can change diagnostic PDF bytes.

## Figure 3

Set `HUE_INPUTS` to the folder with the original `Residential_1.csv` and `Weather_YVR.csv`. Set `AMPDS2_ELECTRICITY` to the original `Electricity_P.csv`. The verifier derives the exact weekly guide and measured trace panel from these inputs, then replays the saved scheduler-seed-1308 manifest with the archived equipment profile. [Figure 3 input and replay instructions](fig3/README.md)

```sh
HUE_INPUTS=/path/to/hue-original-csv-files
AMPDS2_ELECTRICITY=/path/to/Electricity_P.csv
"$PYTHON" -B fig3/verify_figure3.py \
  --source "$TRACEGAN_SOURCE" \
  --hue-dir "$HUE_INPUTS" \
  --ampds "$AMPDS2_ELECTRICITY" \
  --bank inputs/banks/revised-7.npz \
  --output-dir "$WORK/figure3"
```

Expected results are 168 matched guide hours, 600 verified plot minutes, 1.209711 kWh of dryer energy, and exact matches for the minute CSV and event ledger. The optional `--tex /path/to/main.tex` also checks the embedded figure table.

## Table I

Extract `power.csv` from `power.csv.zip` in the [processed R1Hz release](https://doi.org/10.7910/DVN/TCWUXE) and set `R1HZ_POWER` to the extracted CSV. Extract the required members from [SmartNIALMeter v1 `raw.7z`](https://doi.org/10.5281/zenodo.10875988), then set `SMARTNIAL_ROOT` to the directory containing the `raw/` tree. For example, `$SMARTNIAL_ROOT/raw/building_06/cii-adapter.h5` should exist. The wrapper checks the ten native HDF5 members for Buildings 06 and 19. The measured-window comparator is reconstructed from the 128 frozen donor starts per appliance and verified against its archived hash. [R1Hz data descriptor](https://doi.org/10.1109/IEEEDATA.2026.3746420) · [Table I input and replay instructions](table-i/README.md)

```sh
R1HZ_POWER=/path/to/power.csv
SMARTNIAL_ROOT=/path/to/smartnialmeter-v1
MEASURED_REUSE_NPZ="$WORK/empirical-r1hz-reuse.npz"
"$PYTHON" -B inputs/banks/rebuild_r1hz_reuse.py \
  --power-csv "$R1HZ_POWER" --output "$MEASURED_REUSE_NPZ"
"$PYTHON" -B table-i/run_table_i.py \
  --generator-tree "$TRACEGAN_SOURCE" \
  --smartnialmeter-root "$SMARTNIAL_ROOT" \
  --empirical-bank "$MEASURED_REUSE_NPZ" \
  --output "$WORK/table-i"
```

The wrapper verifies the 18 scheduled traces and event ledgers, three flat traces, and all 14 scoring CSVs. See `case-week.csv`, `case-equal-home.csv`, and `switch-equal-home.csv` for the displayed results. The equal-home peak MAEs are 932.15 W for the flat guide, 937.87 W for HLST, and 970.21 W for measured-window reuse.

## Table V

Set `ENERTALK_ARCHIVES` to the folder with the three original ENERTALK ZIPs. Use the same `SMARTNIAL_ROOT`, with the 15 required native members for Buildings 03–05. The wrapper reconstructs the training, validation, and test support, generates the three HLST scenarios, fits the three arms, and scores them on common masks. [Table V input and replay instructions](table-v/README.md)

```sh
export ENERTALK_ARCHIVES=/path/to/enertalk-zips
export SMARTNIAL_ROOT=/path/to/smartnialmeter-v1
export TABLE_V_PYTHON="$PYTHON" TABLE_V_OUTPUT="$WORK/table-v"
bash table-v/run.sh
"$PYTHON" -B table-v/verify_outputs.py --require-exact
```

The manuscript’s scored-minute counts come from the `dae_fridge` column in [test-cases.csv](table-v/test-cases.csv). The equal-home DAE MAEs are 107.28 W for real resampling, 47.14 W for HLST augmentation, and 16.46 W for the always-off control. The Building 05 change rounds to −26.03 W from the full-precision estimates. [Full-precision expected table](table-v/expected.csv)

## Locate the evidence

[Fresh Figure 3 receipt](verification/fig3-fresh-replay.json) · [Verified Table I replay](table-i/evidence/verified-replay.json) · [Verified Table V replay](table-v/evidence/reviewer-replay.json) · [Combined package check](verification/combined-run.json)

## Table V with HLST v3.0.0

Across three held-out SmartNIALMeter homes, HLST augmentation reduced refrigerator mean absolute error (MAE) by 56.06% relative to equal-count real-data resampling (107.28 W to 47.14 W). The always-off predictor had lower MAE than either arm at 16.46 W. Both versions gave the same per-home scores. [Replay evidence and checksums](table-v-v3.0.0/)
