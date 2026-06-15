from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt


DATA_ROOT = Path("/spaces/bci/bci_data/ssvep_benchmark")
RAW_DIR = DATA_ROOT / "raw"
MAT_DIR = DATA_ROOT / "mat"
RESULTS_DIR = Path("/spaces/bci/results")

SUBJECTS = list(range(1, 36))
SAMPLE_RATE = 250
STIMULUS_START = 0.5
CHANNELS = ["PZ", "PO3", "PO4", "PO5", "PO6", "POZ", "O1", "OZ", "O2"]
TIME_WINDOWS = [0.5, 1.0, 2.0, 3.0, 5.0]
N_HARMONICS = 3
BANDPASS = (6.0, 90.0)
EXPECTED_SHAPE = (64, 1500, 40, 6)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal SSVEP CCA project")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--check-data", action="store_true", help="Check dataset structure without running CCA")
    parser.add_argument("--check-preprocess", action="store_true", help="Check filtering and reference signal construction")
    parser.add_argument("--check-cca", action="store_true", help="Run CCA on one trial only")
    parser.add_argument("--check-subject", action="store_true", help="Evaluate one subject with one 5-second window")
    parser.add_argument("--run-subjects", action="store_true", help="Evaluate all requested subjects with one 5-second window")
    parser.add_argument("--run-windows", action="store_true", help="Evaluate all requested subjects across predefined time windows")
    parser.add_argument("--plot-window", action="store_true", help="Plot Nature-style window accuracy figure from CSV")
    parser.add_argument("--run-confusion", action="store_true", help="Create a 5-second confusion matrix across requested subjects")
    parser.add_argument("--subjects", type=int, nargs="+", default=SUBJECTS)
    return parser.parse_args()


def load_subject_data(subject: int, mat_dir: Path = MAT_DIR) -> np.ndarray:
    """Load one subject .mat file."""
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


def load_frequencies(raw_dir: Path = RAW_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Load target frequencies and phases."""
    path = raw_dir / "Freq_Phase.mat"
    if not path.exists():
        raise FileNotFoundError(f"Frequency file not found: {path}")

    mat = loadmat(path)
    if "freqs" not in mat or "phases" not in mat:
        raise KeyError(f"{path} should contain 'freqs' and 'phases'")

    freqs = np.asarray(mat["freqs"]).squeeze()
    phases = np.asarray(mat["phases"]).squeeze()
    if freqs.shape != (40,) or phases.shape != (40,):
        raise ValueError(f"Expected 40 freqs/phases, got {freqs.shape} and {phases.shape}")
    return freqs, phases


def load_channel_names(raw_dir: Path = RAW_DIR) -> list[str]:
    """Read channel names from 64-channels.loc."""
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
    """Return 0-based indices for selected channel names."""
    indices: list[int] = []
    for channel in selected_channels:
        name = channel.upper()
        if name not in channel_names:
            raise ValueError(f"Channel {channel} not found in channel list")
        indices.append(channel_names.index(name))
    return indices


def check_data(data_root: Path, subject: int) -> None:
    raw_dir = data_root / "raw"
    mat_dir = data_root / "mat"

    data = load_subject_data(subject, mat_dir)
    freqs, phases = load_frequencies(raw_dir)
    channel_names = load_channel_names(raw_dir)
    channel_indices = get_channel_indices(channel_names)

    print(f"Data root: {data_root}")
    print(f"S{subject} data shape: {data.shape}")
    print(f"S{subject} data dtype: {data.dtype}")
    print(f"Expected shape: {EXPECTED_SHAPE}")
    print(f"Shape OK: {data.shape == EXPECTED_SHAPE}")
    print(f"freqs shape: {freqs.shape}")
    print(f"phases shape: {phases.shape}")
    print(f"freqs first 10: {freqs[:10].tolist()}")
    print(f"phases first 10: {phases[:10].tolist()}")
    print("Selected channels:")
    for channel, idx in zip(CHANNELS, channel_indices):
        print(f"  {channel}: 0-based={idx}, 1-based={idx + 1}")


def bandpass_filter(
    eeg: np.ndarray,
    sample_rate: float = SAMPLE_RATE,
    lowcut: float = BANDPASS[0],
    highcut: float = BANDPASS[1],
    axis: int = -1,
) -> np.ndarray:
    """Apply a simple band-pass filter to EEG data along the time axis."""
    nyquist = sample_rate / 2.0
    if highcut >= nyquist:
        highcut = nyquist - 1.0
    sos = butter(4, [lowcut / nyquist, highcut / nyquist], btype="bandpass", output="sos")
    return sosfiltfilt(sos, eeg, axis=axis)


def make_reference_signals(
    frequency: float,
    n_samples: int,
    sample_rate: float = SAMPLE_RATE,
    n_harmonics: int = N_HARMONICS,
) -> np.ndarray:
    """Build sine/cosine CCA reference signals for one frequency."""
    t = np.arange(n_samples) / sample_rate
    refs = []
    for harmonic in range(1, n_harmonics + 1):
        refs.append(np.sin(2.0 * np.pi * harmonic * frequency * t))
        refs.append(np.cos(2.0 * np.pi * harmonic * frequency * t))
    return np.asarray(refs)


def check_preprocess(data_root: Path, subject: int) -> None:
    raw_dir = data_root / "raw"
    mat_dir = data_root / "mat"

    data = load_subject_data(subject, mat_dir)
    freqs, _ = load_frequencies(raw_dir)
    channel_names = load_channel_names(raw_dir)
    channel_indices = get_channel_indices(channel_names)

    start = int(STIMULUS_START * SAMPLE_RATE)
    n_samples = int(1.0 * SAMPLE_RATE)
    stop = start + n_samples
    trial = data[channel_indices, start:stop, 0, 0]
    filtered = bandpass_filter(trial)
    reference = make_reference_signals(float(freqs[0]), n_samples)

    print(f"Subject: S{subject}")
    print(f"Selected channel count: {len(channel_indices)}")
    print(f"Stimulus start sample: {start}")
    print(f"Test window samples: {n_samples}")
    print(f"Raw trial shape: {trial.shape}")
    print(f"Filtered trial shape: {filtered.shape}")
    print(f"Reference frequency: {float(freqs[0])} Hz")
    print(f"Reference shape: {reference.shape}")
    print(f"Band-pass: {BANDPASS[0]}-{BANDPASS[1]} Hz")


def first_canonical_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Return the first canonical correlation between x and y.

    x and y are shaped as features x time_points.
    """
    x_obs = x.T - x.T.mean(axis=0, keepdims=True)
    y_obs = y.T - y.T.mean(axis=0, keepdims=True)
    qx, _ = np.linalg.qr(x_obs, mode="reduced")
    qy, _ = np.linalg.qr(y_obs, mode="reduced")
    singular_values = np.linalg.svd(qx.T @ qy, compute_uv=False)
    return float(np.clip(singular_values[0], 0.0, 1.0))


def cca_classify_trial(eeg_trial: np.ndarray, references: list[np.ndarray]) -> tuple[int, np.ndarray]:
    """Classify one EEG trial with CCA."""
    scores = np.asarray([first_canonical_correlation(eeg_trial, ref) for ref in references])
    return int(np.argmax(scores)), scores


def check_cca(data_root: Path, subject: int) -> None:
    raw_dir = data_root / "raw"
    mat_dir = data_root / "mat"

    data = load_subject_data(subject, mat_dir)
    freqs, _ = load_frequencies(raw_dir)
    channel_names = load_channel_names(raw_dir)
    channel_indices = get_channel_indices(channel_names)

    target_index = 0
    block_index = 0
    n_samples = int(5.0 * SAMPLE_RATE)
    start = int(STIMULUS_START * SAMPLE_RATE)
    stop = start + n_samples

    trial = data[channel_indices, start:stop, target_index, block_index]
    filtered = bandpass_filter(trial)
    references = [make_reference_signals(float(freq), n_samples) for freq in freqs]
    pred, scores = cca_classify_trial(filtered, references)
    top_indices = np.argsort(scores)[::-1][:5]

    print(f"Subject: S{subject}")
    print(f"Window: 5.0 s ({n_samples} samples)")
    print(f"True target: {target_index} / Target {target_index + 1}")
    print(f"Predicted target: {pred} / Target {pred + 1}")
    print(f"Correct: {pred == target_index}")
    print("Top 5 CCA scores:")
    for idx in top_indices:
        print(f"  Target {idx + 1:02d} | index={idx:02d} | freq={float(freqs[idx]):.1f} Hz | rho={scores[idx]:.6f}")


def evaluate_subject(
    subject: int,
    data_root: Path = DATA_ROOT,
    time_window: float = 5.0,
) -> tuple[float, int, int]:
    """Evaluate one subject with one time window."""
    raw_dir = data_root / "raw"
    mat_dir = data_root / "mat"

    data = load_subject_data(subject, mat_dir)
    freqs, _ = load_frequencies(raw_dir)
    channel_names = load_channel_names(raw_dir)
    channel_indices = get_channel_indices(channel_names)

    eeg = data[channel_indices, :, :, :]
    eeg = bandpass_filter(eeg, axis=1)

    start = int(STIMULUS_START * SAMPLE_RATE)
    n_samples = int(time_window * SAMPLE_RATE)
    stop = start + n_samples
    references = [make_reference_signals(float(freq), n_samples) for freq in freqs]

    n_targets = eeg.shape[2]
    n_blocks = eeg.shape[3]
    correct = 0
    total = 0

    for target_index in range(n_targets):
        for block_index in range(n_blocks):
            trial = eeg[:, start:stop, target_index, block_index]
            pred, _ = cca_classify_trial(trial, references)
            correct += int(pred == target_index)
            total += 1

    accuracy = correct / total
    return accuracy, correct, total


def check_subject(data_root: Path, subject: int) -> None:
    time_window = 5.0
    accuracy, correct, total = evaluate_subject(subject, data_root, time_window)
    print(f"Subject: S{subject}")
    print(f"Window: {time_window:.1f} s")
    print(f"Trials: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {accuracy:.6f}")


def predict_subject_trials(
    subject: int,
    data_root: Path = DATA_ROOT,
    time_window: float = 5.0,
) -> tuple[list[int], list[int]]:
    raw_dir = data_root / "raw"
    mat_dir = data_root / "mat"

    data = load_subject_data(subject, mat_dir)
    freqs, _ = load_frequencies(raw_dir)
    channel_names = load_channel_names(raw_dir)
    channel_indices = get_channel_indices(channel_names)

    eeg = data[channel_indices, :, :, :]
    eeg = bandpass_filter(eeg, axis=1)

    start = int(STIMULUS_START * SAMPLE_RATE)
    n_samples = int(time_window * SAMPLE_RATE)
    stop = start + n_samples
    references = [make_reference_signals(float(freq), n_samples) for freq in freqs]

    y_true: list[int] = []
    y_pred: list[int] = []
    for target_index in range(eeg.shape[2]):
        for block_index in range(eeg.shape[3]):
            trial = eeg[:, start:stop, target_index, block_index]
            pred, _ = cca_classify_trial(trial, references)
            y_true.append(target_index)
            y_pred.append(pred)
    return y_true, y_pred


def run_subjects(data_root: Path, subjects: list[int], time_window: float = 5.0) -> None:
    rows = []
    for subject in subjects:
        accuracy, correct, total = evaluate_subject(subject, data_root, time_window)
        rows.append({"Subject": f"S{subject}", "Accuracy": accuracy, "Correct": correct, "Trials": total})
        print(f"S{subject}: accuracy={accuracy:.6f} ({correct}/{total})", flush=True)

    df = pd.DataFrame(rows)
    mean_row = pd.DataFrame([{
        "Subject": "Mean",
        "Accuracy": df["Accuracy"].mean(),
        "Correct": df["Correct"].sum(),
        "Trials": df["Trials"].sum(),
    }])
    df = pd.concat([df, mean_row], ignore_index=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS_DIR / "accuracy_by_subject.csv"
    df.to_csv(output_path, index=False)
    print(f"Mean accuracy: {float(mean_row['Accuracy'].iloc[0]):.6f}")
    print(f"Saved: {output_path}")


def run_windows(data_root: Path, subjects: list[int], windows: list[float] = TIME_WINDOWS) -> None:
    rows = []
    for subject in subjects:
        for window in windows:
            accuracy, correct, total = evaluate_subject(subject, data_root, window)
            rows.append({
                "Subject": f"S{subject}",
                "Time Window": window,
                "Accuracy": accuracy,
                "Correct": correct,
                "Trials": total,
            })
            print(f"S{subject} window={window:.1f}s: accuracy={accuracy:.6f} ({correct}/{total})", flush=True)

    subject_window_df = pd.DataFrame(rows)
    window_df = (
        subject_window_df.groupby("Time Window", as_index=False)["Accuracy"]
        .mean()
        .rename(columns={"Accuracy": "Mean Accuracy"})
        .sort_values("Time Window")
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    subject_window_path = RESULTS_DIR / "accuracy_by_subject_window.csv"
    window_path = RESULTS_DIR / "accuracy_by_window.csv"
    subject_window_df.to_csv(subject_window_path, index=False)
    window_df.to_csv(window_path, index=False)

    print("Mean accuracy by window:")
    print(window_df.to_string(index=False))
    print(f"Saved: {subject_window_path}")
    print(f"Saved: {window_path}")


def save_confusion_matrix(y_true: list[int], y_pred: list[int], results_dir: Path = RESULTS_DIR) -> None:
    n_classes = 40
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for true, pred in zip(y_true, y_pred):
        matrix[true, pred] += 1

    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "confusion_matrix.csv"
    pd.DataFrame(
        matrix,
        index=[f"T{i}" for i in range(1, n_classes + 1)],
        columns=[f"T{i}" for i in range(1, n_classes + 1)],
    ).to_csv(csv_path)

    apply_nature_style()
    fig, ax = plt.subplots(figsize=(112 / 25.4, 96 / 25.4))
    im = ax.imshow(matrix, cmap="Blues", interpolation="nearest", aspect="equal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("Trials", rotation=270, labelpad=10)
    cbar.ax.tick_params(labelsize=6, width=0.7, length=2.5)

    ticks = np.arange(0, n_classes, 5)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(ticks + 1)
    ax.set_yticklabels(ticks + 1)
    ax.set_xlabel("Predicted target")
    ax.set_ylabel("True target")
    ax.tick_params(direction="out", width=0.7, length=2.5)
    ax.spines["right"].set_visible(True)
    ax.spines["top"].set_visible(True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.45)

    accuracy = float(np.trace(matrix) / matrix.sum())
    ax.text(
        0.02,
        1.03,
        f"5 s CCA, n = {len(y_true)} trials, accuracy = {accuracy:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.5,
        color="#3c4652",
    )

    fig.tight_layout(pad=0.6)
    output = results_dir / "confusion_matrix"
    fig.savefig(f"{output}.svg", bbox_inches="tight")
    fig.savefig(f"{output}.pdf", bbox_inches="tight")
    fig.savefig(f"{output}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{output}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)

    print(f"Accuracy: {accuracy:.6f}")
    print(f"Saved: {csv_path}")
    print(f"Saved: {output}.svg")
    print(f"Saved: {output}.pdf")
    print(f"Saved: {output}.png")
    print(f"Saved: {output}.tiff")


def run_confusion(data_root: Path, subjects: list[int], time_window: float = 5.0) -> None:
    all_true: list[int] = []
    all_pred: list[int] = []
    for subject in subjects:
        y_true, y_pred = predict_subject_trials(subject, data_root, time_window)
        correct = sum(int(t == p) for t, p in zip(y_true, y_pred))
        all_true.extend(y_true)
        all_pred.extend(y_pred)
        print(f"S{subject}: accuracy={correct / len(y_true):.6f} ({correct}/{len(y_true)})", flush=True)
    save_confusion_matrix(all_true, all_pred, RESULTS_DIR)


def apply_nature_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def plot_results(results_dir: Path = RESULTS_DIR) -> None:
    """Save a Nature-style time-window accuracy figure."""
    csv_path = results_dir / "accuracy_by_window.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing source data: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {"Time Window", "Mean Accuracy"}
    if not required.issubset(df.columns):
        raise ValueError(f"{csv_path} must contain columns: {sorted(required)}")

    apply_nature_style()
    width_mm = 89
    height_mm = 62
    fig, ax = plt.subplots(figsize=(width_mm / 25.4, height_mm / 25.4))

    x = df["Time Window"].to_numpy(dtype=float)
    y = df["Mean Accuracy"].to_numpy(dtype=float)
    line_color = "#1f2933"
    marker_face = "#ffffff"

    ax.plot(
        x,
        y,
        color=line_color,
        linewidth=1.35,
        marker="o",
        markersize=4.0,
        markerfacecolor=marker_face,
        markeredgecolor=line_color,
        markeredgewidth=1.0,
        zorder=3,
    )
    ax.fill_between(x, y, 0, color="#d8e2ee", alpha=0.45, zorder=1)

    ax.set_xlabel("Time window (s)")
    ax.set_ylabel("Mean accuracy")
    ax.set_xlim(0.35, 5.15)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(x)
    ax.set_yticks(np.linspace(0, 1.0, 6))
    ax.tick_params(direction="out")
    ax.grid(axis="y", color="#d7dce2", linewidth=0.45, alpha=0.8, zorder=0)
    ax.text(
        0.02,
        0.96,
        "n = 35 subjects",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.5,
        color="#3c4652",
    )

    fig.tight_layout(pad=0.6)
    output = results_dir / "window_accuracy"
    fig.savefig(f"{output}.svg", bbox_inches="tight")
    fig.savefig(f"{output}.pdf", bbox_inches="tight")
    fig.savefig(f"{output}.tiff", dpi=600, bbox_inches="tight")
    fig.savefig(f"{output}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output}.svg")
    print(f"Saved: {output}.pdf")
    print(f"Saved: {output}.tiff")
    print(f"Saved: {output}.png")


def main() -> None:
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.check_data:
        check_data(args.data_root, args.subject)
        return
    if args.check_preprocess:
        check_preprocess(args.data_root, args.subject)
        return
    if args.check_cca:
        check_cca(args.data_root, args.subject)
        return
    if args.check_subject:
        check_subject(args.data_root, args.subject)
        return
    if args.run_subjects:
        run_subjects(args.data_root, args.subjects)
        return
    if args.run_windows:
        run_windows(args.data_root, args.subjects)
        return
    if args.plot_window:
        plot_results(RESULTS_DIR)
        return
    if args.run_confusion:
        run_confusion(args.data_root, args.subjects)
        return

    print("SSVEP CCA project skeleton is ready.")
    print(f"Data root: {args.data_root}")
    print(f"Subjects: S{SUBJECTS[0]}-S{SUBJECTS[-1]}")
    print(f"Channels: {', '.join(CHANNELS)}")
    print(f"Time windows: {TIME_WINDOWS}")


if __name__ == "__main__":
    main()
