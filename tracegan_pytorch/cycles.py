"""Frozen training split and empirical duration model for whole-cycle generation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .bank import atomic_output

WINDOW = 14_400
CLASSES = ("washer", "dryer", "dishwasher")
MARGINS = np.array([304, 304, 904], dtype=np.int64)


ACTIVITY_WATTS = np.array([10., 50., 10.])


def validated_standby(values):
    levels = np.asarray(values, dtype=float)
    thresholds = ACTIVITY_WATTS
    if levels.shape != thresholds.shape or not ((levels >= 0) & (levels < thresholds)).all():
        raise ValueError("Training standby medians must be below the appliance idle thresholds.")
    return levels


def load_cycles(path: Path):
    manifest = json.loads((path.parent / "manifest.json").read_text())
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    if checksum != manifest["files"]["train.npz"]:
        raise ValueError("Whole-cycle training requires the manifest's verified train.npz.")
    if (manifest["window"], manifest["hz"], manifest["labels"]) != (
        WINDOW, 1, ["Washer", "Dryer", "Dishwasher"]
    ):
        raise ValueError("Incompatible whole-cycle manifest.")
    with np.load(path, allow_pickle=False) as data:
        watts, labels, lengths, durations = (data[k] for k in ("watts","labels","valid_length","duration"))
    if watts.shape != (len(labels), WINDOW) or not np.isfinite(watts).all() or (watts < 0).any():
        raise ValueError("Invalid whole-cycle power data.")
    if any(a.shape != (len(watts),) or a.dtype.kind not in "iu" for a in (labels,lengths,durations)):
        raise ValueError("Invalid cycle metadata.")
    if not np.array_equal(np.unique(labels), np.arange(len(CLASSES))):
        raise ValueError("Missing or invalid cycle classes.")
    if (durations <= 0).any() or (lengths > WINDOW).any() or not np.array_equal(lengths, durations + 2*MARGINS[labels]):
        raise ValueError("Invalid cycle duration or context.")
    valid = np.arange(WINDOW) < lengths[:, None]
    if watts[~valid].any():
        raise ValueError("Unexpected power in padded region.")
    stats = {"training_sha256": checksum, "durations": [durations[labels==k].tolist() for k in range(len(CLASSES))]}
    levels = []
    targets = []
    for label, margin in enumerate(MARGINS):
        edges = []
        energies = []
        for i in np.flatnonzero(labels == label):
            end = lengths[i]
            energies.append(watts[i, margin:end-margin].sum(dtype=float) / 3600)
            edges.extend((watts[i, :margin], watts[i, end-margin:end]))
        targets.append(float(np.median(energies)))
        levels.append(float(np.median(np.concatenate(edges))))
    stats["median_cycle_wh"] = targets
    stats["standby_watts"] = validated_standby(levels).tolist()
    return watts[:,None,:], labels.astype(np.int64), valid, durations, stats


def calibrate_energy(waves, label, target_wh):
    """Lower the bank median towards the training target using one gain per class."""
    margin = MARGINS[label]
    totals, removable, operations = [], [], []
    for wave in waves:
        interior = wave[margin:-margin]
        # A final partial bin (possible in custom archives) keeps its actual weight.
        starts = np.arange(0, len(interior), 8)
        sizes = np.minimum(8, len(interior) - starts)
        means = np.add.reduceat(interior, starts, dtype=np.float64) / sizes
        excess = np.maximum(means - ACTIVITY_WATTS[label], 0)
        excess[means.argmax()] = 0
        totals.append(interior.sum(dtype=float) / 3600)
        removable.append((excess * sizes).sum() / 3600)
        operations.append((interior, means, excess, sizes))
    totals = np.asarray(totals)
    if np.median(totals) <= target_wh:
        return
    removable = np.asarray(removable)
    low, high = 0., 1.
    for _ in range(50):
        mid = (low + high) / 2
        if np.median(totals - mid * removable) > target_wh:
            low = mid
        else:
            high = mid
    for interior, means, excess, sizes in operations:
        factors = 1 - high * np.divide(excess, means, out=np.zeros_like(means), where=means > 0)
        interior[:] = interior * np.repeat(factors, sizes)


def dryer_profile_targets(watts, labels, durations):
    """Keep observed duration and average power paired within the training profile."""
    rows = np.flatnonzero(labels == CLASSES.index("dryer"))
    times = durations[rows]
    margin = MARGINS[1]
    powers = np.array([watts[i, 0, margin:margin + durations[i]].mean(dtype=float) for i in rows])
    selected = (times <= np.quantile(times, .25)) & (powers >= np.quantile(powers, .75))
    targets = sorted(zip(times[selected], powers[selected]))
    if not targets:
        raise ValueError("Training data contains no short, high-power dryer cycles.")
    return targets


def apply_dryer_profile(waves, targets):
    margin = MARGINS[1]
    result = list(waves)
    for rank, index in enumerate(np.argsort([len(w) for w in waves], kind="stable")):
        duration, target = targets[int((rank + .5) * len(targets) / len(waves))]
        wave = waves[index]
        source = wave[margin:-margin]
        width = 8 if duration % 8 == 0 and len(source) % 8 == 0 else 1
        bins = source.reshape(-1, width)
        count = duration // width
        take = ((np.arange(count) + .5) * len(bins) / count).astype(int)
        peak_bin = source.argmax() // width
        if peak_bin not in take:
            take[np.argmin(abs(take - peak_bin))] = peak_bin
        interior = bins[take].flatten()
        peak = float(interior.max())
        if peak > 0:
            relative = interior.astype(float) / peak
            low, high = 0., 1.
            while peak * np.power(relative, high).mean() > target and high < 1024:
                high *= 2
            for _ in range(50):
                mid = (low + high) / 2
                if peak * np.power(relative, mid).mean() > target:
                    low = mid
                else:
                    high = mid
            interior[:] = peak * np.power(relative, high)
        if not np.isclose(interior.mean(dtype=float), target, atol=1e-5, rtol=1e-6):
            raise ValueError("Dryer target power is unreachable while preserving its peak and zeros.")
        result[index] = np.concatenate((wave[:margin], interior, wave[-margin:]))
    return result


@torch.inference_mode()
def export_cycles(generator, payload, path, count, seed, device, noise_device, noise_rng, min_active_wh, standby, energy_targets=None, dryer_targets=None):
    if path.suffix.lower() != ".npz":
        raise ValueError("Use .npz for a whole-cycle bank.")
    rng = np.random.default_rng(seed)
    waves, durations, labels = [], [], []
    for label, name in enumerate(CLASSES):
        population = np.asarray(payload["cycles"]["durations"][label], dtype=np.int64)
        if population.ndim != 1 or not len(population) or (population <= 0).any() or (population+2*MARGINS[label]>WINDOW).any():
            raise ValueError("Invalid empirical duration population.")
        accepted = attempts = 0
        while accepted < count and attempts < count*100:
            n = min(32, count-accepted, count*100-attempts)
            selected = rng.choice(population, n)
            z = torch.randn(n, generator.config.latent_size, device=noise_device,generator=noise_rng).to(device)
            z[:,0] = torch.as_tensor(selected,device=device,dtype=z.dtype)/WINDOW
            y = torch.full((n,),label,device=device,dtype=torch.long)
            normalized = generator(z,y,generator.config.stages-1)
            values = (normalized*payload["scale_watts"]+payload["mean_watts"]).clamp_min(0).cpu().numpy()
            for duration, tensor in zip(selected,values):
                wave = tensor[0,:duration+2*MARGINS[label]].copy()
                if not np.isfinite(wave).all():
                    raise ValueError("Nonfinite generated whole cycle.")
                margin = MARGINS[label]
                wave[:margin] = standby[label]
                wave[-margin:] = standby[label]
                if min_active_wh and wave[wave> (wave.mean()+0.5*wave.std(ddof=1))].sum(dtype=float)/3600 < min_active_wh:
                    continue
                waves.append(wave)
                durations.append(duration)
                labels.append(label+1)  # HLST's global washer/dryer/dishwasher IDs.
                accepted += 1
            attempts += n
        if accepted != count:
            raise ValueError(f"Insufficient accepted whole cycles for {name}.")
        if energy_targets is not None:
            selected_waves = waves[-count:]
            calibrate_energy(selected_waves, label, energy_targets[label])
        if name == "dryer" and dryer_targets is not None:
            waves[-count:] = apply_dryer_profile(waves[-count:], dryer_targets)
            durations[-count:] = [len(w) - 2*MARGINS[label] for w in waves[-count:]]
        if energy_targets is not None or (name == "dryer" and dryer_targets is not None):
            for wave in waves[-count:]:
                if min_active_wh:
                    active = wave > wave.mean() + 0.5 * wave.std(ddof=1)
                    if wave[active].sum(dtype=float) / 3600 < min_active_wh:
                        raise ValueError(f"Calibrated {name} wave falls below the requested active energy.")
    offsets = np.cumsum([0]+[len(w) for w in waves],dtype=np.int64)
    with atomic_output(path) as pending, pending.open("wb") as f:
        np.savez_compressed(f,format_version=2, sample_period_seconds=1, watts=np.concatenate(waves),
                            offsets=offsets, labels=np.asarray(labels,dtype=np.int64),
                            duration=np.asarray(durations,dtype=np.int64),
                            sample_ids=np.array([f"cycle:{i}" for i in range(len(waves))]))
