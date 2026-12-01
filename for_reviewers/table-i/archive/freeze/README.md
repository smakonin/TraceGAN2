# Frozen independent-home matched-guide experiment

December 1, 2026. SmartNIALMeter Buildings 06 and 19 are distinct physical homes. The available TraceGAN, NonParaNILM, associated NILM project and paper records show no prior use of these recordings in fitting, tuning, or evaluation. Earlier SmartNIALMeter refrigerator field results used Buildings 03–05. Building 15 has a freezer instead of an ordinary refrigerator and cannot support the common four-appliance roster. The freeze used source metadata and measurement availability. [SmartNIALMeter descriptor](https://doi.org/10.1016/j.dib.2024.110854) · [Raw release v1](https://doi.org/10.5281/zenodo.10875988) · [Building 06 metadata](https://github.com/ihomelab/snm-dataset/blob/main/metadata/building6.yaml) · [Building 19 metadata](https://github.com/ihomelab/snm-dataset/blob/main/metadata/building19.yaml)

## Locked cases

Dates are UTC, inclusive at the start and exclusive at the end. Each guide has 168 hours.

| Building | UTC week | Peak-scoring hours | Minutes valid for mains and all four appliances |
|---|---|---:|---:|
| 06 | July 2–9, 2018 | 166 | 9,964 |
| 06 | August 20–27, 2018 | 164 | 9,914 |
| 19 | May 25–June 1, 2020 | 168 | 9,185 |

Both homes have watt-level refrigerator, washer, dryer and dishwasher references. Building 19 has a separately metered heat pump outside the documented site aggregate. The reference, guide and scores use the same CII meter boundary and four in-boundary targets. Building 06's washer uses all three active-power phases. Both CII aggregates use the sum of voltage × current × power factor across the three meter phases. [Meter descriptions](https://github.com/ihomelab/snm-dataset/blob/main/metadata/meter_devices.yaml)

Screen full Monday-to-Monday UTC weeks within publisher overlap, skip the documented Building 06 meter-replacement window, and retain up to the first two eligible weeks at least 28 days apart per home. Building 19 supplied one eligible week under that rule. Eligibility requires at least 648 observed five-second site cells in every hour and at most 24 consecutive missing cells within each hour. A retained five-second cell contains at least one valid reading, averaged if multiple readings are present. A minute requires at least nine cells for site power, at least nine shared cells for each site–appliance pair, or at least nine shared cells across all five meters for a joint comparison. Actual minute power averages each meter's own observed cells. The screening rules also require at least 152 hours with 54 eligible site minutes, at least 8,568 eligible minutes for each site–appliance pair, and at least 8,064 joint minutes with at least 1,008 each day. Only timing, coverage and basic numeric validity enter selection.

Each guide is the observed five-second-cell mean of site watts in its UTC hour multiplied by one hour and divided by 1,000. These are estimated hourly energies reconstructed from well-covered raw measurements. Missing fine-resolution measurements remain missing in scoring. Use the exact saved two-column UTC interval-start CSV and its SHA-256 for all three arms. [Cases and guide hashes](test-cases.csv) · [Coverage screen](coverage-screen.csv) · [Native member fingerprints](source-members.csv) · [Archive and CRC verification](archive-source.json)

## Three arms sharing each guide

1. **HLST.** Use the frozen deployed shared-refiner bank and the standard meter-guided scheduler.
2. **Flat guide.** Repeat each hourly mean across its 60 minutes. Power in watts is 1,000 times the saved hourly energy in kWh. It has aggregate outputs only.
3. **Measured-window reuse.** Use the same HLST runner with the same settings and swap in the frozen empirical R1Hz bank: 128 unmarked fitting windows per class, 2,176 one-second samples per window in interleaved rows. The donor residence is the R1Hz home. The held-out household supplies the coarse guide, meter boundary and roster. Its finer measurements are reserved for scoring.

Use scheduler seeds 7, 17 and 27 in both bank arms. Use ordered channels fridge, washer, dryer and dishwasher, fixed priority, idle gaps, constant budget residual, unity load scales, 60 s export, and no household profile, weather, HVAC or PV. All four loads are bank driven. The same rules and random streams govern both scheduled arms. Under a finite budget the two waveforms can cause different curtailment, so later draws and starts can legitimately diverge. Keep ledger records and interpret the comparison as end-to-end under the same scheduler. [Bank and donor provenance](banks.json) · [Generator settings and score protocol](protocol.json)

Example invocation from the pinned generator environment. Use each saved guide and each bank with separate output paths.

~~~sh
python -m synth_gen_tool.household \
  --utility-csv "$guide" --timestamp-position start --utc-offset 0 \
  --appliances 'fridge;washer;dryer;dishwasher' --priority fixed \
  --routine idle --background constant --step-seconds 60 \
  --waveforms "$bank" --seed "$seed" --event-ledger --output "$destination"
~~~

## Outcomes

- **Primary.** Compare the highest one-minute mains watts in each eligible hour, using the same recorded minute timestamps for each arm and the measured reference. Report mean absolute error in watts and paired changes relative to each baseline, with a sensitivity on hours containing all 60 eligible minutes. Verify guide closure for all 504 guide hours in every applicable arm to 1e-8 kWh per hour. Guide closure is an accounting check.
- **Mains and appliance support.** With common valid masks, report hour-boundary and within-hour changes separately, peak excess above the same hour's mean, residual energy, and per-appliance energy, active minutes and start rates. Compare distributions and counts, since the tool simulates plausible activity at a given meter envelope. Report ledger curtailment and kept sample counts. The flat arm has no appliance predictions.
- **Switching and overlap.** Use only adjacent eligible minute positions with all four appliance references. An active state means strictly above 20 W for the fridge, 10 W for the washer, 100 W for the dryer and 10 W for the dishwasher. Report the rate with at least two active channels and the rate with at least two state changes in the same minute transition, overall and among transitions with any switch. Split coincident switches by same or mixed direction and by hour boundary. For mixed-direction crossings quantify cancellation as one minus the magnitude of the net change divided by the sum of absolute changes, over switching channels. Near-equal edges can be counted where their magnitudes differ by no more than 20% of the larger value or 25 W, whichever is greater. This is an edge-size proxy for ambiguity. Store the exact simulated event schedule for controlled tests of overlapping or similar events. The measured endpoint is coincident minute transitions.
- **Reporting.** Keep the three home-weeks visible, average seeds within week and weeks within home, then equal-weight the two home means. Retain the observed counts and eligibility for every metric. Report all three arms on matched support. Preserve CLI recipes, bank and source hashes, manifest and output digests, event logs, case-by-seed metrics, and a verified reconstruction command.

## Manuscript implications

Keep the literature review centred on existing synthetic NILM datasets and generation systems. Condense general GAN background to the references and objectives used in this paper. The existing bank-driven replay, which reproduced 168 guide hours, 600 plotted minutes and reported dryer energy, belongs in the contributions as evidence that the waveform-and-scheduler pipeline can be audited. [Figure 3 replay](../../../fig3/README.md)

Describe the tool as a way to produce many labelled household scenarios with different appliance mixes, load settings, schedules and export cadences from 1 to 600 s. The simulator supplies ground truth for generated events. Controlled changes in timing and load shape let users test sensitivity to concurrent switching, cancellation and similar appliance responses. The measured two-home comparison assesses the fidelity of generated distributions under the same coarse meter evidence. A later training study can compare narrowly configured and diverse synthetic training sets of the same size on fixed measured test homes to establish whether variety improves NILM generalization.

## Replay the freeze

The acquisition manifest records the raw members and compressed byte ranges. The local extraction verified publisher CRCs and the freeze pins the SHA-256 of all ten native members. From the paper folder, regenerate the guides and masks to a fresh directory with pandas, NumPy and PyTables.

~~~sh
"$PYTHON" \
  notes/matched-guide-freeze/freeze_guides.py \
  --source "$SMARTNIALMETER_ROOT" \
  --output "$CHECK_DIR"
~~~
