"""Sample a checkpoint and export nonnegative 1 Hz appliance traces in watts."""

import math
from pathlib import Path

import numpy as np
import torch

from .bank import APPLIANCES, WINDOW_SIZE, write_bank
from .cycles import CLASSES, WINDOW, dryer_profile_targets, export_cycles, load_cycles, validated_standby
from .models import Generator, ModelConfig


@torch.inference_mode()
def export(
    checkpoint: Path,
    bank: Path,
    count_per_appliance: int,
    seed: int,
    device: torch.device,
    min_active_wh: float = 0,
    cycle_training_data: Path | None = None,
    calibrate_cycle_energy: bool = False,
    short_high_power_dryer: bool = False,
) -> None:
    if count_per_appliance < 1 or seed < 0:
        raise ValueError("Count must be positive and seed must be nonnegative.")
    if not math.isfinite(min_active_wh) or min_active_wh < 0:
        raise ValueError("Min active Wh must be finite and nonnegative.")

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("format_version") not in (1, 2):
        raise ValueError("Expected a supported checkpoint from this implementation.")
    config = ModelConfig(**payload["model"])
    cycles = payload["format_version"] == 2
    expected = (WINDOW, len(CLASSES)) if cycles else (WINDOW_SIZE, len(APPLIANCES))
    if (config.window_size, config.classes) != expected:
        raise ValueError("Checkpoint does not match the HLST window size and class count.")
    generator = Generator(config).to(device).eval()
    generator.load_state_dict(payload["generator"])
    noise_device = device
    try:
        rng = torch.Generator(device=noise_device)
    except RuntimeError:
        if device.type != "mps":
            raise
        # Older PyTorch builds lack per-device MPS generators.
        noise_device = torch.device("cpu")
        rng = torch.Generator(device=noise_device)
    rng.manual_seed(seed)
    if cycles:
        info = payload["cycles"]
        targets = info.get("median_cycle_wh")
        levels = info.get("standby_watts")
        dryer_targets = None
        if short_high_power_dryer and info.get("dryer_profile_targets") is not None:
            dryer_targets = []
            for duration, power in info["dryer_profile_targets"]:
                if (not isinstance(duration, int) or not 0 < duration <= WINDOW - 608
                        or not math.isfinite(power) or power < 0):
                    raise ValueError("Invalid embedded dryer profile target.")
                dryer_targets.append((duration, power))
            if not dryer_targets:
                raise ValueError("Empty embedded dryer profile.")
        if short_high_power_dryer and cycle_training_data is None and dryer_targets is None:
            raise ValueError("Dryer profile requires --cycle-training-data.")
        if cycle_training_data is not None:
            watts, labels, _, durations, calibration = load_cycles(cycle_training_data)
            if calibration["training_sha256"] != info["training_sha256"]:
                raise ValueError("Training archive does not match the checkpoint.")
            if levels is not None and not np.array_equal(levels, calibration["standby_watts"]):
                raise ValueError("Checkpoint standby levels disagree with verified training data.")
            if calibrate_cycle_energy and targets is not None and not np.array_equal(targets, calibration["median_cycle_wh"]):
                raise ValueError("Checkpoint energy targets disagree with verified training data.")
            if short_high_power_dryer:
                computed = dryer_profile_targets(watts, labels, durations)
                if dryer_targets is not None and not np.array_equal(dryer_targets, computed):
                    raise ValueError("Checkpoint dryer targets disagree with verified training data.")
                dryer_targets = computed
            targets = calibration["median_cycle_wh"]
            levels = calibration["standby_watts"]
        if levels is None:
            raise ValueError("This checkpoint requires --cycle-training-data pointing to its frozen train.npz.")
        if calibrate_cycle_energy:
            if targets is None:
                raise ValueError("Energy calibration needs --cycle-training-data for this older checkpoint.")
            targets = np.asarray(targets, dtype=float)
            if targets.shape != (len(CLASSES),) or not np.isfinite(targets).all() or (targets < 0).any():
                raise ValueError("Invalid training cycle energy targets.")
        export_cycles(generator, payload, bank, count_per_appliance, seed, device, noise_device, rng,
                      min_active_wh, validated_standby(levels), targets if calibrate_cycle_energy else None, dryer_targets)
        return
    if short_high_power_dryer:
        raise ValueError("Dryer profile applies only to whole-cycle checkpoints.")
    if calibrate_cycle_energy:
        raise ValueError("Energy calibration applies only to whole-cycle checkpoints.")
    if cycle_training_data is not None:
        raise ValueError("Cycle training data applies only to whole-cycle checkpoints.")
    watts = np.empty((config.classes * count_per_appliance, 1, WINDOW_SIZE), dtype=np.float32)
    labels = np.repeat(np.arange(config.classes, dtype=np.int64), count_per_appliance)

    for label, appliance in enumerate(APPLIANCES):
        accepted = 0
        attempts = 0
        limit = count_per_appliance * 100
        while accepted < count_per_appliance and attempts < limit:
            batch = min(32, count_per_appliance - accepted, limit - attempts)
            latent = torch.randn(
                batch, config.latent_size, generator=rng, device=noise_device
            ).to(device)
            condition = torch.full((batch,), label, dtype=torch.long, device=device)
            candidates = generator(latent, condition, config.stages - 1)
            candidates = candidates * payload["scale_watts"] + payload["mean_watts"]
            if not torch.isfinite(candidates).all().item():
                raise ValueError(f"Nonfinite waveform produced for {appliance}.")
            candidates = candidates.clamp_min_(0)
            if min_active_wh:
                cutoff = candidates.mean(dim=2, keepdim=True) + 0.5 * candidates.std(
                    dim=2, unbiased=False, keepdim=True
                )
                energy = (candidates * (candidates > cutoff)).sum(dim=(1, 2)) / 3600
                candidates = candidates[energy >= min_active_wh]
            start = label * count_per_appliance + accepted
            watts[start : start + len(candidates)] = candidates.cpu().numpy()
            accepted += len(candidates)
            attempts += batch

        if accepted < count_per_appliance:
            raise ValueError(f"Energy filter accepted only {accepted} of {count_per_appliance} {appliance} windows.")

    write_bank(bank, watts, labels)
