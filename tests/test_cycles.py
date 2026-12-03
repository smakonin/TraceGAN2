import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from synth_gen_tool.cycle_bank import load_cycle_bank
from tracegan_pytorch.bank import APPLIANCES
from tracegan_pytorch.cycles import MARGINS, WINDOW, calibrate_energy, load_cycles
from tracegan_pytorch.export import export
from tracegan_pytorch.models import ModelConfig
from tracegan_pytorch.training import TrainingConfig, train


class WholeCycleTests(unittest.TestCase):
    def test_energy_calibration_preserves_peak_idle_and_low_energy(self):
        margin = MARGINS[0]
        interior = np.repeat([4, 50, 100, 200], 8).astype(np.float32)
        wave = np.pad(interior, margin, constant_values=3)
        original = wave.copy()
        initial_wh = interior.sum() / 3600
        calibrate_energy([wave], 0, initial_wh + 1)
        np.testing.assert_array_equal(original, wave)
        target = initial_wh - 0.1
        calibrate_energy([wave], 0, target)
        self.assertAlmostEqual(wave[margin:-margin].sum() / 3600, target, places=6)
        np.testing.assert_array_equal(original[:margin + 8], wave[:margin + 8])
        np.testing.assert_array_equal(original[-margin - 8:], wave[-margin - 8:])

    def test_training_split_provenance_duration_sampling_and_packed_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = np.repeat(np.arange(3), 2)
            durations = np.array([60, 120, 180, 240, 300, 360])
            lengths = durations + 2 * MARGINS[labels]
            watts = np.zeros((6, WINDOW), dtype=np.float32)
            for row, length in enumerate(lengths):
                watts[row, :length] = 1.0 + row
            source = root / 'train.npz'
            np.savez(source, watts=watts, labels=labels, valid_length=lengths, duration=durations)
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            manifest = dict(window=WINDOW, hz=1, labels=['Washer','Dryer','Dishwasher'],
                            files={'train.npz':digest})
            (root/'manifest.json').write_text(json.dumps(manifest))
            other = root/'external.npz'
            np.savez(other, duration=[999])
            with self.assertRaisesRegex(ValueError, 'verified train'):
                load_cycles(other)
            config = ModelConfig(window_size=WINDOW, classes=3, width=2, latent_size=4)
            settings = TrainingConfig(epochs_per_stage=1, fade_epochs=1, batch_size=6, critic_steps=1)
            checkpoint = root/'model.pt'
            cpu = torch.device('cpu')
            train(source, checkpoint, config, settings, cpu)
            state = torch.load(checkpoint, weights_only=True)
            self.assertEqual(state['cycles']['training_sha256'],digest)
            self.assertAlmostEqual(state['mean_watts'],np.average(1.+np.arange(6),weights=lengths))
            levels = [1.5, 3.5, 5.5]
            self.assertEqual(state['cycles']['standby_watts'], levels)
            targets = state['cycles'].pop('median_cycle_wh')
            expected = ((1 + np.arange(6)) * durations).reshape(3, 2).mean(axis=1) / 3600
            np.testing.assert_allclose(targets, expected)
            torch.save(state, root/'no-targets.pt')
            with self.assertRaisesRegex(ValueError, 'cycle-training-data'):
                export(root/'no-targets.pt', root/'missing-energy.npz', 8, 17, cpu,
                       calibrate_cycle_energy=True)
            export(checkpoint, root/'embedded.npz', 8, 17, cpu, calibrate_cycle_energy=True)
            export(root/'no-targets.pt', root/'from-training.npz', 8, 17, cpu,
                   calibrate_cycle_energy=True, cycle_training_data=source)
            with np.load(root/'embedded.npz') as bank, np.load(root/'from-training.npz') as replay:
                for key in bank:
                    np.testing.assert_array_equal(bank[key], replay[key])
            del state['cycles']['standby_watts']
            legacy = root/'legacy.pt'
            torch.save(state, legacy)
            with self.assertRaisesRegex(ValueError, 'cycle-training-data'):
                export(legacy,root/'missing.npz',8,17,cpu)
            with self.assertRaisesRegex(ValueError, 'verified train'):
                export(legacy,root/'external-bank.npz',8,17,cpu,cycle_training_data=other)
            export(legacy,root/'calibrated.npz',8,17,cpu,cycle_training_data=source)
            state['cycles']['training_sha256'] = 'wrong'
            torch.save(state, legacy)
            with self.assertRaisesRegex(ValueError, 'does not match'):
                export(legacy,root/'wrong.npz',8,17,cpu,cycle_training_data=source)
            for filename in ['first.npz','second.npz']:
                export(checkpoint,root/filename,8,17,cpu)
            with np.load(root/'first.npz') as bank, np.load(root/'second.npz') as replay:
                for key in bank:
                    np.testing.assert_array_equal(bank[key],replay[key])
                with np.load(root/'calibrated.npz') as calibrated:
                    for key in bank:
                        np.testing.assert_array_equal(bank[key], calibrated[key])
                waves = load_cycle_bank(bank,APPLIANCES[1:],APPLIANCES,{})
                for label,name in enumerate(APPLIANCES[1:]):
                    for wave in waves[name]:
                        np.testing.assert_array_equal(wave[:MARGINS[label]], levels[label])
                        np.testing.assert_array_equal(wave[-MARGINS[label]:], levels[label])
                    chosen = bank['duration'][bank['labels']==label+1]
                    self.assertEqual(len(chosen),8)
                    self.assertTrue(np.isin(chosen,durations[labels==label]).all())
                    np.testing.assert_array_equal([len(w) for w in waves[name]],chosen+2*MARGINS[label])

    def test_margin_fix_changes_only_context_and_keeps_metadata(self):
        from tracegan_pytorch.cycles import export_cycles

        class Ramp(torch.nn.Module):
            config = ModelConfig(window_size=WINDOW, classes=3)
            def forward(self, latent, labels, stage):
                return torch.arange(WINDOW, dtype=latent.dtype).expand(len(labels), 1, -1)

        payload = dict(cycles=dict(durations=[[120], [240], [360]]), scale_watts=1., mean_watts=0.)
        cpu = torch.device('cpu')
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'ramp.npz'
            export_cycles(Ramp(), payload, path, 1, 7, cpu, cpu, torch.Generator(), 0, [2., 1., 0.])
            with np.load(path) as bank:
                np.testing.assert_array_equal(bank['duration'], [120, 240, 360])
                for k, duration in enumerate(bank['duration']):
                    margin = MARGINS[k]
                    wave = bank['watts'][bank['offsets'][k]:bank['offsets'][k+1]]
                    np.testing.assert_array_equal(wave[margin:-margin], np.arange(margin, margin+duration))
                    np.testing.assert_array_equal(wave[:margin], [2.,1.,0.][k])
                    np.testing.assert_array_equal(wave[-margin:], [2.,1.,0.][k])
