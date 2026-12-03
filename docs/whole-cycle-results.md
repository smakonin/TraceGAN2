# Whole-cycle New GAN results

The optional short, high-power dryer profile represents a household with frequent short dryer cycles. Standard export samples the training duration distribution. Enable the profile to apply it to every exported dryer cycle.

## Frozen comparison

The four-hour models used training seeds 7 and 17. Each bank contained 128 dryer cycles generated with export seed 7. The standard banks below used training-only energy calibration. The profile used 21 of 240 frozen training dryers with durations at or below the training 25th percentile (3,802 s) and cycle-average power at or above the 75th percentile (2,465 W). Each donor supplied a paired duration and power. Both seeds therefore have the same profile medians for duration, average power and energy.

The R1Hz test split followed training and validation chronologically. RAE House 1 was held out of training and calibration, although earlier inspection informed the four-hour window choice. Measurements below are per-cycle medians over the 1 Hz interior, excluding the designated idle margins. Average power is the mean across seconds within a cycle. Peak is the maximum one-second reading. [RAE dataset paper](https://doi.org/10.3390/data3010008)

| Dryer source | Cycles | Duration (min) | Average power (W) | Energy (kWh) | Peak (W) |
|---|---:|---:|---:|---:|---:|
| R1Hz test | 47 | 101.6 | 1,595 | 2.603 | 5,791 |
| RAE House 1 | 42 | 41.2 | 3,147 | 2.159 | 5,338 |
| Standard, seed 7 | 128 | 97.3 | 2,193 | 3.396 | 6,194 |
| Profile, seed 7 | 128 | 49.1 | 2,833 | 2.192 | 6,194 |
| Standard, seed 17 | 128 | 97.3 | 2,184 | 3.332 | 6,225 |
| Profile, seed 17 | 128 | 49.1 | 2,833 | 2.192 | 6,225 |
| Training-frequency mix, seed 7 | 128 | 100.1 | 2,155 | 3.418 | 6,204 |
| Training-frequency mix, seed 17 | 128 | 99.4 | 2,147 | 3.374 | 6,234 |

The profile brought median energy within 0.033 kWh of RAE. Profile cycles still lasted 7.9 minutes longer and had higher median peaks. Only 1 of 47 R1Hz test cycles met the profile definition, compared with 31 of 42 RAE cycles. Applying the profile to every cycle shortened the R1Hz median too far. The exploratory mix used 11 profile cycles and 117 standard cycles per bank in one reproducible draw. It brought duration closer to R1Hz but left excess energy on both measured splits. The exporter keeps the profile opt-in.

## Export and scheduling checks

Re-export on the original GPU for each checkpoint reproduced its reference profile bank byte for byte. All 256 dryer cycles retained their original individual peak. In two seven-day HLST runs at 1 Hz using scheduling seed 7, each week contained 604,800 consecutive readings and six complete dryer events from five distinct waveforms. All 12 events matched their source samples, including idle margins. The largest discrepancies in duration, mean power, energy and peak were zero. This checks replay fidelity for the scheduled events. Household waveform shape and population-wide realism require separate evaluation.
