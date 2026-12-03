# TraceGAN2 asset licenses

Stephen Makonin licenses the six identified assets under Creative Commons Attribution 4.0 International. You may copy, redistribute and adapt them, including commercially. Give appropriate credit, link to the license, preserve supplied notices, and indicate any changes. The software used to load, generate or export these assets is distributed under its accompanying software license. Original measurement datasets retain their publishers’ terms. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Asset descriptions

### Figure 3 household profile

`for_reviewers/fig3/profile.json`

Equipment and scheduling parameters derived from the House 1 development home for the Figure 3 replay. Credit Stephen Makonin and acknowledge the AMPds2 and HUE source datasets when describing the calibration.

SHA-256 `20d10a43dd5a40795f808642f8f2373e37b8e41c4cac799a676b89251f540e79`

### Table V household profile

`for_reviewers/table-v/profile.json`

House 1 scenario parameters used to generate the synthetic training weeks for Table V. The profile includes within-week laundry start offsets derived from AMPds2. Credit Stephen Makonin and acknowledge AMPds2 when reusing these timing parameters.

SHA-256 `fa76034110990a00746df5f96d4fc7f16012ea6866c0f53d368ef84d98b463d2`

### Reviewer waveform bank

`waveform_banks/revised-7.npz`

Default synthetic appliance waveforms used by HLST v3.0.0, generated with the retained shared refiner. This notice also covers byte-identical copies in the reviewer bundle and wheel. Credit Stephen Makonin and acknowledge the R1Hz training source.

SHA-256 `0985b4b7e100e83d1098d0833c25808cea8365f040c840de6319af87160c66d0`

### Standard whole-cycle waveform bank

`waveform_banks/new-gan-whole-cycle-standard-energy-seed7.npz`

Synthetic washer, dryer and dishwasher cycles generated with training seed 7, sampling seed 7 and training-side energy calibration. Credit Stephen Makonin and identify this bank when reporting results.

SHA-256 `eb8990b9485e055620d05ade6ce4f8997f9e69ea4f7e5832fca887af89aa1a90`

### Whole-cycle generator checkpoint, training seed 7

`new-gan-whole-cycle-seed7.pt`

PyTorch generator weights and bundled calibration parameters for washer, dryer and dishwasher cycles, trained with seed 7. Credit Stephen Makonin and identify this checkpoint and your sampling seed in derivative releases.

SHA-256 `1bfe4624355d7178e3fe522d145cf879573e8c26852ed0a30e4edb00a660b373`

### Whole-cycle generator checkpoint, training seed 17

`new-gan-whole-cycle-seed17.pt`

PyTorch generator weights and bundled calibration parameters for washer, dryer and dishwasher cycles, trained with seed 17. Credit Stephen Makonin and identify this checkpoint and your sampling seed in derivative releases.

SHA-256 `c6c0c13bfdddef7127c3596f6635c0751436eba9dd6ec8f5b137e77fbd127332`

## Source credits

TraceGAN HLST v3.0.0, Stephen Makonin. Identify the asset above and retain its license when redistributing it. The dataset DOI identifies the synthetic household benchmark. [Software release](https://github.com/smakonin/TraceGAN2/releases/tag/v3.0.0) · [Checkpoint release](https://github.com/smakonin/TraceGAN2/releases/tag/whole-cycle-models-v1) · [Benchmark](https://doi.org/10.7910/DVN/QFMHE9) · [AMPds2](https://doi.org/10.1038/sdata.2016.37) · [HUE](https://doi.org/10.1016/j.dib.2019.103744) · [R1Hz](https://doi.org/10.1109/IEEEDATA.2026.3746420)
