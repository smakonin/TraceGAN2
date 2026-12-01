# Independent-home matched hourly guides

This directory contains the [frozen protocol and inputs](freeze/README.md), score tables, and archived receipts. Follow the [Table I replay instructions](../README.md) to run the wrapper, which resolves the archived driver paths and verifies the native inputs, runtime, and banks. It writes the 18 invocations to `commands.sh` in the run directory, together with the scheduled traces, manifests, event ledgers, diagnostic PDFs, and flat-guide traces.

| Case | Eligible hours | Flat guide MAE (W) | HLST MAE (W) | Measured reuse MAE (W) |
|---|---:|---:|---:|---:|
| 06 July 2, 2018 | 166 | 900.70 | 909.40 | 953.06 |
| 06 August 20, 2018 | 164 | 693.85 | 747.55 | 760.22 |
| 19 May 25, 2020 | 168 | 1067.02 | 1047.26 | 1083.79 |
| Equal-home mean | | 932.15 | 937.87 | 970.21 |

The primary score uses identical observed minutes for each hourly maximum. The 366 complete-hour sensitivity gives 963.60, 978.33 and 1020.29 W in the same arm order. All 3,528 simulated hour totals passed closure, with maximum absolute error below 8e-15 kWh. All three arms use the same measured hourly guides. Building 19's CII aggregate excludes its separate heat pump.

HLST produced a 260 W mean peak excess over the hourly guide versus 932 W measured, and assigned 90.2% of energy to residual. Its mean absolute minute ramp was 350 W at hour boundaries and 17 W within hours, compared with 112 W and 94 W measured. On adjacent joint-valid minutes, concurrent activity was 1.74% HLST and 9.14% measured. Coincident switches were rare. Mixed-direction cancellation is conditional on observed mixed switches; strata with none have undefined means. Interpret as descriptive evidence from three weeks in two homes.

Inspect case-week.csv and hours.csv for signed comparisons and hour-level failures, appliance-week.csv for eligible kWh and starts, ledger.csv for event counts, truncations and proposed/delivered energy, and switch-week.csv for all transition types, eligible pair counts, conditional rates and cancellation. Start counts are observed threshold crossings with an eligible preceding minute. Generated event ledgers describe native scheduled programs. Bank swaps can change later proposals through curtailment. All equal-home tables average seeds within week, weeks within home and the two homes equally. Raw counts remain in the unsuffixed tables.
