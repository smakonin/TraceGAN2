# Figure 3 household replay

This check reproduces the meter-guided House 1 week behind Figure 3 from the saved seed-1308 manifest. The generator uses the exact source revision `ac27dc0f1f2dfa4bb3c230ab0528d43ded3ef632` and the phase-timing seed-7 waveform bank. The script checks the five generator file hashes before running. It uses a CPU with the bank already generated.

## Obtain the measurement inputs

- Save the original `Residential_1.csv` and `Weather_YVR.csv` files together in a HUE input directory. They come from the [HUE archive](https://doi.org/10.7910/DVN/N3HGRN). If the archive offers both original and tabular formats, choose the original CSVs. The verifier reconstructs `guide.csv` by selecting hour-ending readings from 2013-02-22 01:00 through 2013-03-01 00:00 PST. See the [HUE paper](https://doi.org/10.1016/j.dib.2019.103744).
- Obtain `Electricity_P.csv` from the [AMPds2 original CSV download](https://dataverse.harvard.edu/api/access/datafile/2741425?format=original). The verifier uses it to reconstruct the measured panel. See the [AMPds2 archive](https://doi.org/10.7910/DVN/FIE0S4) and [paper](https://doi.org/10.1038/sdata.2016.37).
- Use `inputs/banks/revised-7.npz` from the reproduction package. The waveform bank was generated using [the processed R1Hz release](https://doi.org/10.7910/DVN/TCWUXE). See the [R1Hz paper](https://doi.org/10.1109/IEEEDATA.2026.3746420).

The [run manifest](figure3-run.manifest.json) records expected weather, guide, profile, bank, generator, and output hashes. The study [profile](profile.json) contains the dataset’s House 1 identifier, weather station code, appliance list, and calibrated heat-pump parameters. It contains no household name, street address, meter or utility account identifier, or raw measurements. The manifest’s regional simulator coordinates are defaults and this run does not use simulated PV. The original measurement files and plotted data rows are acquired or regenerated locally. The script tests the measured-versus-simulated plot values against a digest from the manuscript plot.

## Run the replay and verify the figure values

From the reproduction package root, set these paths to the extracted pinned generator source and your downloaded measurement inputs. Use a new output directory. The clean replay was checked with CPython 3.12.14 on macOS arm64 and the [pinned dependencies](requirements-replay.txt).

```sh
export TRACEGAN_SOURCE=/path/to/extracted/tracegan-runtime-ac27dc0
export HUE_INPUTS=/path/to/hue-original-csv-files
export AMPDS2_ELECTRICITY=/path/to/Electricity_P.csv
export FIG3_OUTPUT=/path/to/new-fig3-output

python3.12 -m venv .fig3-venv
.fig3-venv/bin/python -m pip install -r fig3/requirements-replay.txt
.fig3-venv/bin/python -m pip check
.fig3-venv/bin/python -B fig3/verify_figure3.py \
  --source "$TRACEGAN_SOURCE" \
  --hue-dir "$HUE_INPUTS" \
  --ampds "$AMPDS2_ELECTRICITY" \
  --bank inputs/banks/revised-7.npz \
  --output-dir "$FIG3_OUTPUT"
```

The script compares the minute CSV and event ledger to the archived SHA-256 values. It checks guide closure, reconstructs the 600 plotted minutes, and verifies the dryer episode against the waveform bank. Add `--tex /path/to/main.tex` to also check the figure’s embedded PGFPlots table and repeated endpoint against the reconstructed values. The PDF hashes are reported separately in `figure3-verification.json` because renderer and font changes can affect those bytes.

| Check | Expected result |
|---|---|
| Minute CSV and event ledger | Both match the archived SHA-256 values |
| Guide closure | 168 hours and 238.677 kWh, absolute hourly discrepancy below 1e-12 kWh |
| Plotted traces | 600 minutes from 11:00 to 20:59 PST on February 25, 2013 |
| Simulated dryer energy | 1.209711 kWh across three complete dryer segments |
| Figure 3 dryer activation | `dryer-2`, bank sample `eval:326`, 19:40:19 to 20:16:35 PST with exclusive end |
| Dryer pulses above 1.5 kW | Six measured and four simulated in the plotted episodes |

This is a replay of one development home and one bank. It checks the study result and the deterministic workflow for those inputs. The pinned runtime can emit timedelta deprecation messages while completing the replay successfully.
