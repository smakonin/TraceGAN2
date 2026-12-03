"""Fit the progressive conditional WGAN on prepared, labeled windows."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .bank import atomic_output, load_training_windows
from .cycles import CLASSES, WINDOW, load_cycles
from .models import Critic, Generator, ModelConfig


@dataclass(frozen=True)
class TrainingConfig:
    epochs_per_stage: int = 2000
    fade_epochs: int = 1000
    batch_size: int = 32
    critic_steps: int = 5
    max_shift: int = 0
    seed: int = 7

    def __post_init__(self):
        if min(self.epochs_per_stage, self.batch_size, self.critic_steps) < 1:
            raise ValueError("Epochs per stage, batch size, and critic steps must be positive.")
        if not 0 <= self.fade_epochs <= self.epochs_per_stage:
            raise ValueError("Fade epochs must be between zero and the epochs per stage.")
        if self.max_shift < 0 or self.seed < 0:
            raise ValueError("Max shift and seed must be nonnegative.")


def critic_loss(
    critic: Critic, real: Tensor, fake: Tensor, labels: Tensor, stage: int, alpha: float
) -> Tensor:
    real_mean = critic(real, labels, stage, alpha).mean()
    fake_mean = critic(fake, labels, stage, alpha).mean()
    distance = real_mean - fake_mean

    fractions = torch.rand(len(real), 1, 1, device=real.device)
    mixed = torch.lerp(real, fake, fractions).requires_grad_(True)
    scores = critic(mixed, labels, stage, alpha)
    (gradients,) = torch.autograd.grad(scores.sum(), mixed, create_graph=True)
    norm = torch.sqrt(gradients.flatten(1).square().sum(dim=1) + 1e-12)
    excess = (norm - 1).clamp_min(0)
    # Penalize excessive slopes only when real samples receive higher scores.
    penalty = 10 * distance.detach().clamp_min(0) * excess.square().mean()
    centering = 0.001 * (real_mean + fake_mean).square()
    return -distance + penalty + centering


def shift_windows(windows: Tensor, shifts: Tensor) -> Tensor:
    positions = torch.arange(windows.shape[-1])[None, :] - shifts[:, None]
    positions = positions.clamp_(0, windows.shape[-1] - 1)
    return windows.gather(2, positions[:, None, :])


def train(
    windows_path: Path,
    checkpoint: Path,
    model_config: ModelConfig,
    config: TrainingConfig,
    device: torch.device,
) -> None:
    cycle_info = None
    if model_config.window_size == WINDOW:
        if model_config.classes != len(CLASSES):
            raise ValueError("Whole-cycle training requires washer, dryer and dishwasher classes.")
        if config.max_shift:
            raise ValueError("Whole-cycle training requires fixed idle margins and zero shift.")
        watts, labels, valid, durations, cycle_info = load_cycles(windows_path)
        mask = torch.from_numpy(valid[:, None, :])
        duration_tensor = torch.from_numpy(durations.astype(np.float32)) / WINDOW
        readings = watts[:, 0][valid]
    else:
        watts, labels = load_training_windows(windows_path)
        readings = watts
    if config.max_shift >= watts.shape[-1]:
        raise ValueError("Max shift must be smaller than the window length.")
    mean = float(readings.mean(dtype=np.float64))
    scale = float(readings.std(dtype=np.float64))
    if scale <= 0:
        raise ValueError("Training windows must contain variation in power.")
    windows = torch.from_numpy(watts)
    windows = (windows - mean) / scale
    if cycle_info is not None:
        windows.masked_fill_(~mask, 0)
    targets = torch.from_numpy(labels)

    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    generator = Generator(model_config).to(device)
    critic = Critic(model_config).to(device)
    generator_opt = torch.optim.Adam(generator.parameters(), lr=0.001, betas=(0.0, 0.99))
    critic_opt = torch.optim.Adam(critic.parameters(), lr=0.001, betas=(0.0, 0.99))
    class_rows = [np.flatnonzero(labels == label) for label in range(model_config.classes)]
    per_class = max(map(len, class_rows))

    for stage in range(model_config.stages):
        factor = 2 ** (model_config.stages - 1 - stage)
        critic_updates = 0
        last_gen_loss = None
        for epoch in range(1, config.epochs_per_stage + 1):
            alpha = min(1.0, epoch / config.fade_epochs) if stage > 0 and config.fade_epochs else 1.0
            sampled = [
                rng.choice(rows, size=per_class, replace=len(rows) < per_class)
                for rows in class_rows
            ]
            order = rng.permutation(np.concatenate(sampled))
            for start in range(0, len(order), config.batch_size):
                indexes = order[start : start + config.batch_size]
                real = windows[indexes]
                if config.max_shift:
                    shifts = rng.integers(-config.max_shift, config.max_shift + 1, size=len(indexes))
                    real = shift_windows(real, torch.from_numpy(shifts))
                real = F.max_pool1d(real.to(device), factor)
                batch_labels = targets[indexes].to(device)
                noise_shape = (len(indexes), model_config.latent_size)
                support = None
                if cycle_info is not None:
                    support = F.max_pool1d(mask[indexes].to(device, dtype=real.dtype), factor)
                    batch_duration = duration_tensor[indexes].to(device)

                def generate():
                    latent = torch.randn(noise_shape, device=device)
                    if support is not None:
                        latent[:, 0] = batch_duration
                    wave = generator(latent, batch_labels, stage, alpha)
                    return wave if support is None else wave * support

                with torch.no_grad():
                    fake = generate()

                critic_opt.zero_grad(set_to_none=True)
                loss_d = critic_loss(critic, real, fake, batch_labels, stage, alpha)
                loss_d.backward()
                critic_opt.step()
                critic_updates += 1

                end_of_stage = epoch == config.epochs_per_stage and start + config.batch_size >= len(order)
                if critic_updates % config.critic_steps == 0 or end_of_stage:
                    critic.requires_grad_(False)
                    generator_opt.zero_grad(set_to_none=True)
                    generated = generate()
                    loss_g = -critic(generated, batch_labels, stage, alpha).mean()
                    loss_g.backward()
                    generator_opt.step()
                    critic.requires_grad_(True)
                    last_gen_loss = loss_g.detach()

            if epoch == 1 or epoch % 100 == 0 or epoch == config.epochs_per_stage:
                gen_metric = f"{last_gen_loss.item():.5g}" if last_gen_loss is not None else "pending"
                print(
                    f"{model_config.resolution(stage)} samples | epoch {epoch} | "
                    f"fade {alpha:.3f} | critic {loss_d.item():.5g} | generator {gen_metric}",
                    flush=True,
                )

    if not all(torch.isfinite(parameter).all().item() for parameter in generator.parameters()):
        raise ValueError("Training produced nonfinite generator parameters.")
    payload = {
        "format_version": 1,
        "model": asdict(model_config),
        "training": asdict(config),
        "mean_watts": mean,
        "scale_watts": scale,
        "generator": generator.state_dict(),
    }
    if cycle_info is not None:
        payload.update(format_version=2, cycles=cycle_info)
    with atomic_output(checkpoint) as pending:
        torch.save(payload, pending)
