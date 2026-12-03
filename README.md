# TraceGAN Household Load Synthesis Tool 3.0.0

[TraceGAN HLST documentation](https://makonin.com/TraceGAN2/) · [Replay your first day](https://makonin.com/TraceGAN2/quickstart.html#replay) · [Reviewer replay](for_reviewers/)

The wheel includes the reviewer waveform bank as its default. Install the wheel with the `household` extra for the generator. The source distribution also includes both waveform banks, the website examples, and the frozen reviewer replay bundle. Select a different bank with `--waveforms`.

TraceGAN HLST schedules appliance waveforms in household scenarios and writes aggregate and appliance-level traces. TraceGAN2 implements the published TraceGAN method in PyTorch. Its class-conditional progressive Wasserstein GAN trains on prepared 1 Hz appliance windows and exports waveform banks for TraceGAN HLST. See the [documentation website source](docs/pages/index.html). The existing waveform bank was used as a file-format reference.

See the [original TraceGAN repository](https://github.com/smakonin/TraceGAN) and Harell et al., *TraceGAN: Synthesizing Appliance Power Signatures Using Generative Adversarial Networks*, Section III and Algorithm 1. [IEEE Transactions on Smart Grid](https://doi.org/10.1109/TSG.2021.3078695)

<a name="train-and-export-new-gan"></a>

## Train and export TraceGAN2

Install the package in a Python 3.11+ environment to make the `tracegan2` command available. Run the installation again after updating an existing checkout. [TraceGAN2 walkthrough](https://makonin.com/TraceGAN2/tracegan2.html)

```sh
python -m pip install -e .
```

Provide an NPZ with two arrays. Use measured training windows sampled at 1 Hz, in watts, with activations already selected. The loader accepts `watts` with shape `(N, 2176)` or `(N, 1, 2176)` and integer `labels` of shape `(N,)`. Include all four classes.

| Label | Appliance |
| --- | --- |
| 0 | Refrigerator (`fridge`) |
| 1 | Clothes washer (`washer`) |
| 2 | Clothes dryer (`dryer`) |
| 3 | Dishwasher (`dishwasher`) |

```sh
tracegan2 train measured-windows.npz direct-gan.pt
tracegan2 export direct-gan.pt hlst-waveforms.npz --count-per-appliance 128 --seed 7
```

The default training schedule is 2,000 epochs at each of six resolutions, including 1,000 fade epochs after each resolution change. For training and export, use `--device cpu` (the default), `--device mps` for Apple Metal, or `--device cuda` for an NVIDIA GPU. Select a specific NVIDIA GPU with a CUDA index such as `--device cuda:0`. For a pipeline check, use `--epochs-per-stage 2 --fade-epochs 2 --width 4 --latent-size 8 --critic-steps 1`. A shortened run only checks execution and format compatibility.

The exported NPZ contains `watts` as float32 with shape `(N, 1, 2176)`, `labels` as int64 and `sample_ids` as unique Unicode strings, both of shape `(N,)`. The exporter converts the normalized predictions back to watts and clips negative readings at zero. Use `--min-active-wh` for optional rejection of windows with insufficient energy above their mean plus half a standard deviation. Choose this threshold for the sampling rate and appliances in the training data.

Install the household dependencies with `python -m pip install -e ".[household]"`. From the repository root, run the example below with the included [reviewer waveform bank](waveform_banks/revised-7.npz). This is the seed-7 shared refiner bank used in the reviewer replays. It can also be loaded from its original reviewer path. HLST can schedule these waveforms directly on CPU. For NILMTK-compatible HDF5 output, install the `nilmtk-export` extra alongside `household` and pass `--hdf5`.

```sh
python -m synth_gen_tool.household --feeling-lucky --waveforms waveform_banks/revised-7.npz \
  --appliances 'fridge;washer;dryer;dishwasher' --start 2020-02-03T00:00:00 \
  --duration-seconds 86400 --step-seconds 60 --seed 7 --output smoke-house.csv
```

## Implementation decisions

- The generator activates the label's latent-vector column, then doubles the time resolution with nearest-neighbor interpolation. The critic broadcasts the label as additional input channels. The training data and the critic fade shortcut use max pooling. Critic feature blocks use strided convolutions.
- TraceGAN2 defaults to 50 feature channels and a latent dimension of 200. The 2,176 samples and four label IDs come from the TraceGAN HLST bank interface. Training here expects preselected windows, balances by appliance class, and standardizes power across the training data. Optional random shifts use endpoint padding. Dataset-specific window selection and balancing by physical appliance belong upstream.
- The TraceGAN equations print the critic difference as fake minus real and show a linear critic-centering term. This implementation uses the positive real-minus-fake gap for the adaptive penalty and a squared centering term. The gap used to weight the penalty is detached from the gradient calculation. The generator minimizes the negative mean critic score.
- This checkpoint format belongs to this implementation. It exports direct conditional-GAN waveforms. The TraceGAN HLST phase-prior and refiner banks are separate models. A full training run and evaluation on measured windows are needed to compare waveform quality with the original models.

## Test

```sh
python -m unittest discover -s tests -v
```

The tests check progressive fade endpoints, the adaptive gradient penalty, and repeated NPZ export from a short CPU fit on artificial windows.

### Four-hour whole-cycle mode

To run HLST directly with the [standard seed-7 whole-cycle bank](waveform_banks/new-gan-whole-cycle-standard-energy-seed7.npz), install the household dependencies above and run this command from the repository root. The bank contains 128 variable-length 1 Hz waveforms per appliance for the washer, dryer, and dishwasher. It uses training-only energy calibration and standard dryer duration sampling. The short, high-power dryer profile remains an optional export setting.

```sh
python -m synth_gen_tool.household --feeling-lucky --waveforms waveform_banks/new-gan-whole-cycle-standard-energy-seed7.npz \
  --appliances 'washer;dryer;dishwasher' --duration-seconds 604800 --step-seconds 1 \
  --seed 7 --event-ledger --output whole-cycle-week.csv
```

Use a frozen whole-cycle directory containing the manifest and its verified training archive.
The following short CPU check uses two epochs per resolution. Training fits power
normalization on valid training seconds and stores the empirical appliance-specific
cycle durations and training archive checksum in the checkpoint. Export samples
these durations with replacement and conditions the generator on each draw.

```sh
python -m tracegan_pytorch train /path/to/freeze/train.npz smoke.pt --whole-cycles --epochs-per-stage 2 --fade-epochs 2 --width 4 --latent-size 8 --critic-steps 1
python -m tracegan_pytorch export smoke.pt cycles.npz --count-per-appliance 8 --seed 17
```

Version 2 banks pack 1 Hz float32 watts into a single array. Waveform i occupies
`watts[offsets[i]:offsets[i+1]]`. The requested active duration in seconds is
`duration[i]`; each waveform also includes 304 seconds of context on each side for
washer and dryer, or 904 for dishwasher. Duration is a model conditioning input.
Detected activity may differ. HLST reads these cycles with its existing
`--waveforms` option and uses labels 1 (washer), 2 (dryer), and 3 (dishwasher).
The four-class fixed-window training and export commands retain their existing format.

Whole-cycle export fills the two designated context margins with the appliance's
median standby watts, fitted from both valid idle margins of the frozen training
records. The idle-margin step preserves the generated interior. New whole-cycle checkpoints carry
these three levels. To export an older checkpoint, supply
`--cycle-training-data /path/to/freeze/train.npz` to the export command. Both the
split manifest and the checkpoint must identify that archive by SHA-256.

Use `--short-high-power-dryer --cycle-training-data /path/to/freeze/train.npz`
to apply the short, high-power profile to every dryer cycle. The exporter pairs
duration and mean power from training dryers in the shortest quartile and
highest mean-power quartile. It preserves each generated cycle's peak and idle
margins. Export fails if a target is unreachable. To reproduce the profile trial
banks, also pass `--calibrate-cycle-energy --seed 7 --count-per-appliance 128`
on the checkpoint's original CUDA machine. The dryer profile is off by default.

Add `--calibrate-cycle-energy` to a whole-cycle export to reduce excess energy.
For older checkpoints also pass `--cycle-training-data /path/to/freeze/train.npz`.
The per-appliance target is the median interior Wh across that appliance’s frozen
training cycles. After generating the bank, the exporter fits one downward-only
gain per appliance. It preserves the idle margins and the highest eight-second
bin. Energy already below target is retained; the protected peak and activity
threshold can limit the achievable reduction. With both optional corrections disabled, export applies the idle-margin correction alone.

See the [whole-cycle evaluation](docs/whole-cycle-results.md) for the frozen household comparisons and the HLST replay checks.

The two household profiles, two waveform banks, and two whole-cycle generator checkpoints are licensed under CC BY 4.0. [Asset notices and fingerprints](ASSET-LICENSES.md)
