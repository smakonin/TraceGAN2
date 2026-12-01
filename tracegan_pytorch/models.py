"""The conditional one-dimensional WGAN described in the two papers."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    window_size: int = 2176
    classes: int = 4
    stages: int = 6
    width: int = 50
    latent_size: int = 200

    def __post_init__(self):
        if min(self.classes, self.stages, self.width, self.latent_size) < 1:
            raise ValueError("Classes, stages, width, and latent size must be positive.")
        if self.window_size < 1 or self.window_size % (2 ** self.stages):
            raise ValueError("Window size must be a positive multiple of 2 ** stages.")

    def resolution(self, stage: int) -> int:
        if not 0 <= stage < self.stages:
            raise ValueError("Stage is outside the configured resolutions.")
        return self.window_size // (2 ** (self.stages - 1 - stage))


class ScaledLinear(nn.Linear):
    def __init__(self, inputs: int, outputs: int, gain: float = 1.0):
        super().__init__(inputs, outputs)
        self.scale = gain / math.sqrt(inputs)
        nn.init.normal_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, values: Tensor) -> Tensor:
        return F.linear(values, self.weight * self.scale, self.bias)


class ScaledConv(nn.Conv1d):
    def __init__(
        self, inputs: int, outputs: int, kernel: int, *, stride: int = 1, gain: float = 1.0
    ):
        super().__init__(inputs, outputs, kernel, stride=stride, padding=(kernel - 1) // 2)
        self.scale = gain / math.sqrt(inputs * kernel)
        nn.init.normal_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, values: Tensor) -> Tensor:
        return F.conv1d(values, self.weight * self.scale, self.bias, self.stride, self.padding)


NEGATIVE_SLOPE = 0.2
LEAKY_GAIN = nn.init.calculate_gain("leaky_relu", NEGATIVE_SLOPE)


class FeatureNorm(nn.Module):
    def forward(self, values: Tensor) -> Tensor:
        # Normalize across features independently for each item and time step.
        return values * torch.rsqrt(values.square().mean(dim=1, keepdim=True) + 1e-8)


def generator_block(inputs: int, width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        ScaledConv(inputs, width, 9, gain=LEAKY_GAIN),
        nn.LeakyReLU(NEGATIVE_SLOPE),
        FeatureNorm(),
        ScaledConv(width, width, 9, gain=LEAKY_GAIN),
        nn.LeakyReLU(NEGATIVE_SLOPE),
        FeatureNorm(),
    )


def critic_block(width: int) -> nn.Sequential:
    return nn.Sequential(
        ScaledConv(width, width, 9, gain=LEAKY_GAIN),
        nn.LeakyReLU(NEGATIVE_SLOPE),
        ScaledConv(width, width, 9, gain=LEAKY_GAIN),
        nn.LeakyReLU(NEGATIVE_SLOPE),
        ScaledConv(width, width, 2, stride=2, gain=LEAKY_GAIN),
        nn.LeakyReLU(NEGATIVE_SLOPE),
    )


class Generator(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        input_width = config.width * config.classes
        self.initial_length = config.resolution(0) // 2
        self.project = ScaledLinear(
            config.latent_size * config.classes,
            input_width * self.initial_length,
            gain=LEAKY_GAIN,
        )
        self.normalize = FeatureNorm()
        self.blocks = nn.ModuleList(
            generator_block(input_width if stage == 0 else config.width, config.width)
            for stage in range(config.stages)
        )
        self.readout = nn.ModuleList(
            ScaledConv(config.width, 1, 1) for _ in range(config.stages)
        )

    def forward(self, latent: Tensor, labels: Tensor, stage: int, alpha: float = 1.0) -> Tensor:
        self.config.resolution(stage)
        if not 0 <= alpha <= 1:
            raise ValueError("Fade weight must be in [0, 1].")
        if latent.ndim != 2 or latent.shape[1] != self.config.latent_size:
            raise ValueError("Expected one latent vector of the configured size per item.")
        if labels.shape != (len(latent),):
            raise ValueError("Expected one label per latent vector.")

        indicators = F.one_hot(labels, self.config.classes).to(latent.dtype)
        # Place the latent vector in the column selected by the appliance class.
        conditioned = (latent.unsqueeze(2) * indicators.unsqueeze(1)).flatten(1)
        initial = self.project(conditioned).reshape(len(latent), -1, self.initial_length)
        features = self.normalize(F.leaky_relu(initial, NEGATIVE_SLOPE))
        for index in range(stage):
            features = self.blocks[index](features)

        if stage > 0 and alpha < 1:
            previous = F.interpolate(self.readout[stage - 1](features), scale_factor=2, mode="nearest")
            if alpha == 0:
                return previous
            return torch.lerp(previous, self.readout[stage](self.blocks[stage](features)), alpha)
        return self.readout[stage](self.blocks[stage](features))


class Critic(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.ingest = nn.ModuleList(
            ScaledConv(1 + config.classes, config.width, 1, gain=LEAKY_GAIN)
            for _ in range(config.stages)
        )
        self.blocks = nn.ModuleList(critic_block(config.width) for _ in range(config.stages))
        self.score = ScaledLinear((config.width + 1) * (config.resolution(0) // 2), 1)

    def _features(self, waveforms: Tensor, indicators: Tensor, stage: int) -> Tensor:
        label_channels = indicators.unsqueeze(2).expand(-1, -1, waveforms.shape[2])
        conditioned = torch.cat((waveforms, label_channels), dim=1)
        return F.leaky_relu(self.ingest[stage](conditioned), NEGATIVE_SLOPE)

    def forward(self, waveforms: Tensor, labels: Tensor, stage: int, alpha: float = 1.0) -> Tensor:
        expected = (len(labels), 1, self.config.resolution(stage))
        if waveforms.shape != expected or labels.ndim != 1:
            raise ValueError(f"Expected waveforms with shape {expected} and one label per item.")
        if not 0 <= alpha <= 1:
            raise ValueError("Fade weight must be in [0, 1].")

        indicators = F.one_hot(labels, self.config.classes).to(waveforms.dtype)
        if stage > 0 and alpha < 1:
            previous = self._features(F.max_pool1d(waveforms, 2), indicators, stage - 1)
            features = previous
            if alpha > 0:
                new = self.blocks[stage](self._features(waveforms, indicators, stage))
                features = torch.lerp(previous, new, alpha)
        else:
            features = self.blocks[stage](self._features(waveforms, indicators, stage))

        for index in range(stage - 1, -1, -1):
            features = self.blocks[index](features)
        dispersion = torch.sqrt(features.var(dim=0, unbiased=False) + 1e-8).mean()
        extra = dispersion.expand(len(labels), 1, features.shape[-1])
        return self.score(torch.cat((features, extra), dim=1).flatten(1)).squeeze(1)
