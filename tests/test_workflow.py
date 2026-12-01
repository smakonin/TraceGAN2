from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tracegan_pytorch.bank import WINDOW_SIZE, write_bank
from tracegan_pytorch.export import export
from tracegan_pytorch.models import Critic, Generator, ModelConfig
from tracegan_pytorch.training import TrainingConfig, critic_loss, train


class ProgressiveModelTests(unittest.TestCase):
    def test_fade_starts_from_the_previous_resolution(self):
        torch.manual_seed(7)
        config = ModelConfig(window_size=32, stages=3, width=3, latent_size=4)
        generator, critic = Generator(config), Critic(config)
        latent = torch.randn(4, config.latent_size)
        labels = torch.arange(4)
        previous = generator(latent, labels, 1)
        current = generator(latent, labels, 2)
        old_output = F.interpolate(previous, scale_factor=2, mode="nearest")
        self.assertEqual(tuple(current.shape), (4, 1, 32))
        torch.testing.assert_close(generator(latent, labels, 2, 0.0), old_output)
        torch.testing.assert_close(
            generator(latent, labels, 2, 0.5), (old_output + current) / 2
        )
        torch.testing.assert_close(
            critic(current, labels, 2, 0.0), critic(F.max_pool1d(current, 2), labels, 1)
        )

    def test_wasserstein_penalty_uses_detached_positive_distance(self):
        class LinearCritic(nn.Module):
            slope = nn.Parameter(torch.tensor(2.0))

            def forward(self, waveforms, labels, stage, alpha):
                return self.slope * waveforms[:, 0, 0] + 0.5

        critic = LinearCritic()
        real = torch.full((4, 1, 1), 2.0)
        fake = torch.zeros_like(real)
        loss = critic_loss(critic, real, fake, torch.arange(4), 0, 1.0)
        self.assertAlmostEqual(loss.item(), -4 + 10 * 4 + 0.001 * 25, places=4)
        loss.backward()
        self.assertAlmostEqual(critic.slope.grad.item(), -2 + 80 + 0.02, places=4)


class BankTests(unittest.TestCase):
    def test_cpu_fit_and_repeatable_hlst_export(self):
        self.check_fit_and_repeatable_hlst_export(torch.device("cpu"))

    @unittest.skipUnless(torch.backends.mps.is_available(), "Apple Metal is unavailable")
    def test_mps_fit_and_repeatable_hlst_export(self):
        self.check_fit_and_repeatable_hlst_export(torch.device("mps"))

    def check_fit_and_repeatable_hlst_export(self, device):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            source, checkpoint = base / "input.npz", base / "checkpoint.pt"
            first, second = base / "first.npz", base / "second.npz"
            labels = np.arange(4)
            watts = np.full((4, 1, WINDOW_SIZE), 15, dtype=np.float32)
            for label in labels:
                watts[label, 0, 200 : 500 + 70 * label] = 130 + 100 * label
            np.savez(source, watts=watts, labels=labels)
            model = ModelConfig(width=2, latent_size=4)
            settings = TrainingConfig(
                epochs_per_stage=2, fade_epochs=2, batch_size=4, critic_steps=1, max_shift=20
            )
            train(source, checkpoint, model, settings, device)
            for bank in (first, second):
                export(checkpoint, bank, 3, 17, device)

            with np.load(first, allow_pickle=False) as bank, np.load(second, allow_pickle=False) as other:
                self.assertEqual(set(bank.files), {"watts", "labels", "sample_ids"})
                self.assertEqual(bank["watts"].shape, (12, 1, WINDOW_SIZE))
                self.assertEqual(bank["watts"].dtype.str, "<f4")
                self.assertEqual(bank["labels"].dtype.str, "<i8")
                self.assertEqual(bank["sample_ids"].dtype.kind, "U")
                self.assertEqual(len(set(bank["sample_ids"])), 12)
                self.assertTrue((bank["watts"] >= 0).all())
                self.assertTrue(np.isfinite(bank["watts"]).all())
                np.testing.assert_array_equal(bank["labels"], np.repeat(labels, 3))
                for key in bank.files:
                    np.testing.assert_array_equal(bank[key], other[key])

    def test_incomplete_bank_is_rejected(self):
        with TemporaryDirectory() as directory:
            bank = Path(directory) / "bank.npz"
            with self.assertRaisesRegex(ValueError, "all four"):
                write_bank(bank, np.ones((2, 1, WINDOW_SIZE)), np.array([0, 1]))
            self.assertFalse(bank.exists())


if __name__ == "__main__":
    unittest.main()
