"""Sample a checkpoint and export nonnegative 1 Hz appliance traces in watts."""

import math
from pathlib import Path

import numpy as np
import torch

from .bank import APPLIANCES, WINDOW_SIZE, write_bank
from .models import Generator, ModelConfig


@torch.inference_mode()
def export(
    checkpoint: Path,
    bank: Path,
    count_per_appliance: int,
    seed: int,
    device: torch.device,
    min_active_wh: float = 0,
) -> None:
    if count_per_appliance < 1 or seed < 0:
        raise ValueError("Count must be positive and seed must be nonnegative.")
    if not math.isfinite(min_active_wh) or min_active_wh < 0:
        raise ValueError("Min active Wh must be finite and nonnegative.")

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("Expected a version-1 checkpoint from this implementation.")
    config = ModelConfig(**payload["model"])
    if (config.window_size, config.classes) != (WINDOW_SIZE, len(APPLIANCES)):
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
