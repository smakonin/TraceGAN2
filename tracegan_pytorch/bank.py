"""The three-array NPZ interface used by the HLST scheduler."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

APPLIANCES = ("fridge", "washer", "dryer", "dishwasher")
WINDOW_SIZE = 2176


@contextmanager
def atomic_output(path: Path):
    """Write beside the destination and publish only a completed file."""
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        yield pending
        pending.replace(path)


def validate_windows(watts: np.ndarray, labels: np.ndarray) -> None:
    if watts.ndim != 3 or watts.shape[1:] != (1, WINDOW_SIZE) or len(watts) == 0:
        raise ValueError(f"Expected nonempty power windows with shape (N, 1, {WINDOW_SIZE}).")
    if not np.isfinite(watts).all() or (watts < 0).any():
        raise ValueError("Power windows must be finite and nonnegative.")
    if labels.shape != (len(watts),) or labels.dtype.kind not in "iu":
        raise ValueError("Expected one integer appliance label per power window.")
    if not np.array_equal(np.unique(labels), np.arange(len(APPLIANCES))):
        raise ValueError(f"Expected all four appliance labels in the order {APPLIANCES}.")


def load_training_windows(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        watts = archive["watts"]
        labels = archive["labels"]
    if watts.dtype.kind not in "fiu":
        raise ValueError("Power windows must be real numeric values in watts.")
    if watts.ndim == 2:
        watts = watts[:, None, :]
    validate_windows(watts, labels)
    with np.errstate(over="ignore"):
        watts = watts.astype(np.float32, copy=False)
    if not np.isfinite(watts).all():
        raise ValueError("Power windows must be representable as float32 watts.")
    return watts, labels.astype(np.int64, copy=False)


def write_bank(path: Path, watts: np.ndarray, labels: np.ndarray) -> None:
    if path.suffix.lower() != ".npz":
        raise ValueError("The HLST waveform bank must use a .npz filename.")
    with np.errstate(over="ignore"):
        watts = np.asarray(watts, dtype="<f4")
    labels = np.asarray(labels)
    validate_windows(watts, labels)
    labels = labels.astype("<i8", copy=False)
    sample_ids = np.array([f"eval:{index}" for index in range(len(labels))], dtype=np.str_)
    with atomic_output(path) as pending, pending.open("wb") as archive:
        np.savez_compressed(archive, watts=watts, labels=labels, sample_ids=sample_ids)
