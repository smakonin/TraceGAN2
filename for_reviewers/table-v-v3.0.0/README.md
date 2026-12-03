# Table V release replay

Across three held-out SmartNIALMeter homes, HLST augmentation reduced refrigerator mean absolute error (MAE) by 56.06% relative to equal-count real-data resampling (107.28 W to 47.14 W). The always-off predictor had lower MAE than either arm at 16.46 W.

The comparison weights homes equally after averaging seeds 7, 17, and 27 within each home. The tagged v3.0.0 generator used the reviewer bank and the original profile. All three regenerated scoring masks matched the frozen masks. The three 21-day scenario CSVs and the three score CSVs matched the RC1 SHA-256 digests byte for byte.

The original [Table V protocol](../table-v/) supplies the measured inputs, scorer, and frozen DAE. The [generator-selection patch](generator-selection.patch) shows the change to the working copy of the driver. Set `FINAL_SOURCE` to the checkout of tag `v3.0.0` (commit `409788f130abced390fb7dfecb3f1bf86e15557c`) and retain the archived RC1 runtime for `TRACEGAN_SOURCE`.

[Per-home MAE in watts](table-v.csv) · [Six observed output checksums](output-verification.json) · [Frozen RC1 checksums](../table-v/evidence/output-sha256.json)
