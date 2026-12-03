"""Train from measured windows or export a trained model to an HLST bank."""

import argparse
from pathlib import Path

import torch

from .bank import APPLIANCES, WINDOW_SIZE
from .cycles import CLASSES, WINDOW
from .export import export
from .models import ModelConfig
from .training import TrainingConfig, train


DEVICE_HELP = "cpu, mps (Apple Metal), or an available CUDA device, such as cuda:0"


def checked_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Choose {DEVICE_HELP}.")
    if device.type == "cuda" and (
        not torch.cuda.is_available()
        or (device.index is not None and device.index >= torch.cuda.device_count())
    ):
        raise ValueError(f"CUDA device {device} is unavailable.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Apple Metal (MPS) is unavailable in this PyTorch environment.")
    return device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    fit = commands.add_parser("train", help="train a conditional WGAN from labeled windows")
    fit.add_argument("windows", type=Path)
    fit.add_argument("checkpoint", type=Path)
    fit.add_argument("--whole-cycles", action="store_true", help="use the frozen whole-cycle training archive")
    fit.add_argument("--epochs-per-stage", type=int, default=2000)
    fit.add_argument("--fade-epochs", type=int, default=1000)
    fit.add_argument("--batch-size", type=int, default=32)
    fit.add_argument("--critic-steps", type=int, default=5)
    fit.add_argument("--max-shift", type=int, default=0, help="maximum random time shift in samples")
    fit.add_argument("--width", type=int, default=50)
    fit.add_argument("--latent-size", type=int, default=200)
    fit.add_argument("--seed", type=int, default=7)
    fit.add_argument("--device", default="cpu", help=DEVICE_HELP)

    sample = commands.add_parser("export", help="generate a waveform-bank NPZ for HLST")
    sample.add_argument("checkpoint", type=Path)
    sample.add_argument("bank", type=Path)
    sample.add_argument("--short-high-power-dryer", action="store_true", help="apply the peak-preserving training dryer profile to every dryer cycle")
    sample.add_argument("--calibrate-cycle-energy", action="store_true", help="reduce whole-cycle bank median energy toward training-only targets")
    sample.add_argument("--cycle-training-data", type=Path, help="verified frozen train.npz for older whole-cycle checkpoints")
    sample.add_argument("--count-per-appliance", type=int, default=128)
    sample.add_argument("--min-active-wh", type=float, default=0.0, help="optional rejection threshold")
    sample.add_argument("--seed", type=int, default=7)
    sample.add_argument("--device", default="cpu", help=DEVICE_HELP)

    args = parser.parse_args()
    try:
        device = checked_device(args.device)
        if args.command == "train":
            if args.windows.resolve() == args.checkpoint.resolve():
                raise ValueError("The checkpoint must have a different path from the training data.")
            model = ModelConfig(
                window_size=WINDOW if args.whole_cycles else WINDOW_SIZE,
                classes=len(CLASSES if args.whole_cycles else APPLIANCES),
                width=args.width,
                latent_size=args.latent_size,
            )
            config = TrainingConfig(
                epochs_per_stage=args.epochs_per_stage,
                fade_epochs=args.fade_epochs,
                batch_size=args.batch_size,
                critic_steps=args.critic_steps,
                max_shift=args.max_shift,
                seed=args.seed,
            )
            train(args.windows, args.checkpoint, model, config, device)
        else:
            if args.checkpoint.resolve() == args.bank.resolve():
                raise ValueError("The waveform bank must have a different path from the checkpoint.")
            export(
                args.checkpoint, args.bank, args.count_per_appliance,
                args.seed, device, args.min_active_wh, args.cycle_training_data, args.calibrate_cycle_energy, args.short_high_power_dryer,
            )
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
