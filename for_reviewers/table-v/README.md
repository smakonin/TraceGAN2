# Reproducing Table V

This replay rebuilds the paired refrigerator transfer study from the original inputs. It uses two labelled ENERTALK training weeks, one validation week, and frozen SmartNIALMeter test weeks in Buildings 03, 04, and 05. For each of three seeds, it regenerates one guide-free 21-day HLST scenario, prepares matched windows, and refits and scores the DAE and ridge arms. The test homes supply measurements for scoring only. The included masks contain timestamps and coverage flags, and the replay verifies both the file hashes and byte-for-byte regeneration of all three masks. The package leaves measured power and training arrays in the reviewer's working directory.

## Inputs

- **Generator and waveform bank.** Extract the accompanying TraceGAN source archive and set `TRACEGAN_SOURCE` to its root. The six required generator and DAE files must match [their checksums](implementation.json). The tested source commit is `ac27dc0f1f2dfa4bb3c230ab0528d43ded3ef632`. The common bank is `../inputs/banks/revised-7.npz`, relative to this directory. Set `TRACEGAN_WAVEFORM_BANK` only to use another copy of the same file. The script checks the shared bank and included House 1 scenario profile against [the scoring protocol](scoring-protocol.json). The profile contains equipment parameters and summaries derived from measurements. Cite the [R1Hz article](https://doi.org/10.1109/IEEEDATA.2026.3746420), [AMPds2 article](https://doi.org/10.1038/sdata.2016.37), and [HUE article](https://doi.org/10.1016/j.dib.2019.103744) when using those inputs.
- **ENERTALK.** Supply the original ZIPs for homes [02](https://ndownloader.figshare.com/files/15142082), [04](https://ndownloader.figshare.com/files/15142091), and [05](https://ndownloader.figshare.com/files/15142097). Keep the original filenames and leave the ZIPs intact. The loader verifies the [archive SHA-256 digests and week assignments](enertalk-development-inputs.json) and [native member CRCs](enertalk-members.json). [ENERTALK article](https://doi.org/10.1038/s41597-019-0212-5) · [Dataset collection](https://doi.org/10.6084/m9.figshare.c.4502780)
- **SmartNIALMeter.** Obtain the [v1 raw archive](https://doi.org/10.5281/zenodo.10875988), file `raw.7z`. Preserve the published paths for the 15 native HDF5 members listed in [source-members.csv](source-members.csv). For example, `SMARTNIAL_ROOT/raw/building_03/fridge.h5` must exist. The scorer verifies member size, archive CRC32, and SHA-256. The [archive identity record](archive-source.json) also records the publisher's whole-archive MD5 and the original byte-range verification. The classifier evaluates the test weeks in [test-cases.csv](test-cases.csv). [SmartNIALMeter article](https://doi.org/10.1016/j.dib.2024.110854)

The test method uses fifteen consecutive eligible mains minutes for the offline DAE and five trailing eligible mains minutes for ridge. A mains minute requires at least nine observed five-second cells. At the scored minute, the mains and refrigerator must share at least nine observed cells. Each meter's minute mean averages its own observed cells. The mask is identical across arms of each model.

## Run

The exact replay was verified on macOS arm64, CPython 3.12.14 and CPU PyTorch. Install the pinned dependencies from the package-local requirements file. Set all example paths to their corresponding local paths and use an empty output directory.

```bash
python3.12 -m venv /path/to/table-v-venv
/path/to/table-v-venv/bin/python -m pip install --only-binary=:all: \
  -r table-v/requirements-macos-arm64-py312.txt
/path/to/table-v-venv/bin/python -m pip check
export TABLE_V_PYTHON=/path/to/table-v-venv/bin/python
export TRACEGAN_SOURCE=/path/to/extracted-tracegan-source
export ENERTALK_ARCHIVES=/path/to/enertalk-zips
export SMARTNIAL_ROOT=/path/to/smartnialmeter-v1
export TABLE_V_OUTPUT=/path/to/empty-table-v-output
bash table-v/run.sh
```

The wrapper verifies the table against [expected.csv](expected.csv) to 0.005 W and reports whether the three scenario CSVs and three score CSVs are byte-identical to the archived replay. Results go in `TABLE_V_OUTPUT/field-v1`. To require exact output hashes, run `"$TABLE_V_PYTHON" table-v/verify_outputs.py --require-exact` after the full replay. The numerical check covers each home and the equal-home mean. Byte identity was verified in the pinned environment. Python environments on other platforms may require platform-specific wheels and can produce different floating-point results.

## Expected result

The prespecified contrast compares adding the same number of HLST windows or real resampled windows to the same labelled base. The equal-home DAE MAEs are 107.28 W with real resampling and 47.14 W with HLST, a 60.14 W reduction (56.06%). The post hoc 0 W control has MAE 16.46 W on the same scored minutes. For Building 05, rounding the full-precision change of −26.0345221773 W gives −26.03 W. Subtracting the displayed arm means gives −26.04 W. Three scored reference minutes exceed 50 W. The comparison describes offline power estimation on these three homes.

The staged companion adapted the original scorer to take explicit source and output paths, use a small pinned native-member index, verify code by hash, and regenerate masks. This copy accepts the generator source separately, uses the shared waveform bank, and compares regenerated masks directly against the included originals. Window sampling, fitting and metrics are retained. The [source and verification receipts](evidence/) record the original, staged, and replay code identities. `SHA256SUMS.txt` verifies this directory's files.
