# Four-hour New GAN models

The two release assets are conditional PyTorch generators trained with seeds 7 and 17. Each exports variable-length washer, dryer and dishwasher cycles at 1 Hz with a four-hour maximum window. The published standard whole-cycle bank uses training seed 7, sampling seed 7 and training-only median energy calibration. The reviewer bank uses a separate refiner.

The release asset filenames are `new-gan-whole-cycle-seed7.pt` and `new-gan-whole-cycle-seed17.pt`. Place the desired asset in the checkout root. Verify its SHA-256 against the [asset manifest](manifest.json). The manifest lists each repackaged file and its original checkpoint digest. The assets embed generator weights, model settings, normalization, empirical durations, standby watts, energy targets and paired dryer-profile targets. The training archive is unnecessary for export.

## Download

- [new-gan-whole-cycle-seed7.pt](https://github.com/smakonin/TraceGAN2/releases/download/whole-cycle-models-v1/new-gan-whole-cycle-seed7.pt)
- [new-gan-whole-cycle-seed17.pt](https://github.com/smakonin/TraceGAN2/releases/download/whole-cycle-models-v1/new-gan-whole-cycle-seed17.pt)
- [SHA256SUMS](https://github.com/smakonin/TraceGAN2/releases/download/whole-cycle-models-v1/SHA256SUMS)

Save the files in the checkout root. With both checkpoints downloaded, run `shasum -a 256 -c SHA256SUMS` there.

## Export

From the repository root, install the package with `python -m pip install -e .`. To replay the public bank on the original GB10 CUDA configuration, run

```sh
python -m tracegan_pytorch export new-gan-whole-cycle-seed7.pt replay.npz --device cuda --seed 7 --count-per-appliance 128 --calibrate-cycle-energy
cmp replay.npz waveform_banks/new-gan-whole-cycle-standard-energy-seed7.npz
```

Change the sampling seed for a new draw. This small CPU example exports four cycles per appliance.

```sh
python -m tracegan_pytorch export new-gan-whole-cycle-seed7.pt new-cycles.npz --device cpu --seed 27 --count-per-appliance 4 --calibrate-cycle-energy
```

Use the seed-17 asset in the same commands to sample the independently trained generator. Add `--short-high-power-dryer` to select the peak-preserving dryer profile. The standard dryer profile is the default. Device, PyTorch and CUDA differences can affect exact replay. Both assets are for research with synthetic appliance power traces. See the [held-out evaluation](../../docs/whole-cycle-results.md) for the measured household differences.
