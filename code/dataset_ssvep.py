from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from torch.utils.data import Dataset


DATA_ROOT = Path("/spaces/bci/bci_data/ssvep_benchmark")
RAW_DIR = DATA_ROOT / "raw"
MAT_DIR = DATA_ROOT / "mat"
SUBJECTS = list(range(1, 36))
SAMPLE_RATE = 250
STIMULUS_START = 0.5
CHANNELS = ["PZ", "PO3", "PO4", "PO5", "PO6", "POZ", "O1", "OZ", "O2"]
BANDPASS = (6.0, 90.0)
TRAIN_BLOCKS = (0, 1, 2, 3)
VAL_BLOCKS = (4,)
TEST_BLOCKS = (5,)


@dataclass(frozen=True)
class SplitData:
    x: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    blocks: np.ndarray


class SSVEPDataset(Dataset):
    """PyTorch dataset for precomputed SSVEP EEGNet inputs."""

    def __init__(self, split_data: SplitData) -> None:
        self.x = split_data.x
        self.y = split_data.y
        self.subjects = split_data.subjects
        self.blocks = split_data.blocks

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(self.x[index])
        y = torch.tensor(int(self.y[index]), dtype=torch.long)
        return x, y


def load_subject_data(subject: int, mat_dir: Path = MAT_DIR) -> np.ndarray:
    path = mat_dir / f"S{subject}.mat"
    if not path.exists():
        raise FileNotFoundError(f"Subject file not found: {path}")
    mat = loadmat(path)
    if "data" not in mat:
        raise KeyError(f"{path} does not contain variable 'data'")
    data = np.asarray(mat["data"])
    if data.ndim != 4:
        raise ValueError(f"Expected 4-D data, got shape {data.shape}")
    return data


def load_channel_names(raw_dir: Path = RAW_DIR) -> list[str]:
    path = raw_dir / "64-channels.loc"
    if not path.exists():
        raise FileNotFoundError(f"Channel location file not found: {path}")

    names: list[str] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 4:
                names.append(parts[-1].upper())

    if len(names) != 64:
        raise ValueError(f"Expected 64 channel names, got {len(names)}")
    return names


def get_channel_indices(channel_names: list[str], selected_channels: list[str] = CHANNELS) -> list[int]:
    indices: list[int] = []
    for channel in selected_channels:
        name = channel.upper()
        if name not in channel_names:
            raise ValueError(f"Channel {channel} not found in channel list")
        indices.append(channel_names.index(name))
    return indices


def bandpass_filter(
    eeg: np.ndarray,
    sample_rate: float = SAMPLE_RATE,
    lowcut: float = BANDPASS[0],
    highcut: float = BANDPASS[1],
    axis: int = -1,
) -> np.ndarray:
    nyquist = sample_rate / 2.0
    if highcut >= nyquist:
        highcut = nyquist - 1.0
    sos = butter(4, [lowcut / nyquist, highcut / nyquist], btype="bandpass", output="sos")
    return sosfiltfilt(sos, eeg, axis=axis)


def zscore_trial(trial: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = trial.mean(axis=1, keepdims=True)
    std = trial.std(axis=1, keepdims=True)
    return (trial - mean) / np.maximum(std, eps)


def _empty_split() -> dict[str, list]:
    return {"x": [], "y": [], "subjects": [], "blocks": []}


def _append_trial(split: dict[str, list], trial: np.ndarray, target: int, subject: int, block: int) -> None:
    trial = trial.astype(np.float32, copy=False)
    trial = zscore_trial(trial).astype(np.float32, copy=False)
    split["x"].append(trial[np.newaxis, :, :])
    split["y"].append(target)
    split["subjects"].append(subject)
    split["blocks"].append(block)


def _finalize_split(split: dict[str, list]) -> SplitData:
    x = np.stack(split["x"], axis=0).astype(np.float32, copy=False)
    y = np.asarray(split["y"], dtype=np.int64)
    subjects = np.asarray(split["subjects"], dtype=np.int16)
    blocks = np.asarray(split["blocks"], dtype=np.int8)
    return SplitData(x=x, y=y, subjects=subjects, blocks=blocks)


def build_split_data(
    subjects: Iterable[int],
    time_window: float,
    data_root: Path = DATA_ROOT,
) -> tuple[SplitData, SplitData, SplitData]:
    raw_dir = data_root / "raw"
    mat_dir = data_root / "mat"
    channel_names = load_channel_names(raw_dir)
    channel_indices = get_channel_indices(channel_names)

    start = int(STIMULUS_START * SAMPLE_RATE)
    n_samples = int(time_window * SAMPLE_RATE)
    stop = start + n_samples
    if n_samples <= 0:
        raise ValueError("time_window must be positive")
    if stop > 1500:
        raise ValueError(f"Window {time_window}s exceeds available samples after stimulus onset")

    train = _empty_split()
    val = _empty_split()
    test = _empty_split()
    train_blocks = set(TRAIN_BLOCKS)
    val_blocks = set(VAL_BLOCKS)
    test_blocks = set(TEST_BLOCKS)

    for subject in subjects:
        subject = int(subject)
        data = load_subject_data(subject, mat_dir)
        if data.shape[0] < max(channel_indices) + 1:
            raise ValueError(f"S{subject} has too few channels: {data.shape}")

        eeg = data[channel_indices, :, :, :]
        eeg = bandpass_filter(eeg, axis=1)

        for block in range(eeg.shape[3]):
            if block in train_blocks:
                split = train
            elif block in val_blocks:
                split = val
            elif block in test_blocks:
                split = test
            else:
                continue

            for target in range(eeg.shape[2]):
                trial = eeg[:, start:stop, target, block]
                _append_trial(split, trial, target, subject, block)

    return _finalize_split(train), _finalize_split(val), _finalize_split(test)


def build_datasets(
    time_window: float,
    subjects: Iterable[int] = SUBJECTS,
    data_root: Path = DATA_ROOT,
) -> tuple[SSVEPDataset, SSVEPDataset, SSVEPDataset]:
    train, val, test = build_split_data(list(subjects), time_window, data_root)
    return SSVEPDataset(train), SSVEPDataset(val), SSVEPDataset(test)


def describe_split(name: str, dataset: SSVEPDataset) -> None:
    x = dataset.x
    y = dataset.y
    print(f"{name}: n={len(dataset)}, x_shape={x.shape}, y_shape={y.shape}")
    print(f"{name}: labels={int(y.min())}-{int(y.max())}, unique_labels={np.unique(y).size}")
    print(f"{name}: subjects={int(dataset.subjects.min())}-{int(dataset.subjects.max())}, blocks={sorted(set(dataset.blocks.tolist()))}")
    print(f"{name}: x_mean={float(x.mean()):.6f}, x_std={float(x.std()):.6f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build SSVEP EEGNet datasets")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--window", type=float, default=1.0)
    parser.add_argument("--subjects", type=int, nargs="+", default=SUBJECTS)
    parser.add_argument("--check", action="store_true", help="Build datasets and print split summary")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.check:
        raise SystemExit("Use --check to build and inspect the dataset splits.")
    train, val, test = build_datasets(args.window, args.subjects, args.data_root)
    print(f"Window: {args.window}s")
    print(f"Channels: {CHANNELS}")
    print(f"Band-pass: {BANDPASS[0]}-{BANDPASS[1]} Hz")
    print(f"Input format: batch x 1 x channels x time_points")
    describe_split("train", train)
    describe_split("val", val)
    describe_split("test", test)


if __name__ == "__main__":
    main()
