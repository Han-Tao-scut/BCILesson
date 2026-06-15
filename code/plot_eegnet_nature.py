from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS_DIR = Path("/spaces/bci/results")
OUT_PREFIX = RESULTS_DIR / "eegnet_cca_nature_figure"
SOURCE_DATA = RESULTS_DIR / "eegnet_cca_nature_figure_source_data.csv"


mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.4,
    "legend.frameon": False,
    "figure.dpi": 150,
})


def read_eegnet_result(window: float) -> float:
    path = RESULTS_DIR / f"eegnet_{int(window)}s_results.csv"
    if window == 1.0:
        path = RESULTS_DIR / "eegnet_1s_results.csv"
    return float(pd.read_csv(path)["test_acc"].iloc[0])


def main() -> None:
    cca = pd.read_csv(RESULTS_DIR / "accuracy_by_window.csv")
    cca = cca.rename(columns={"Time Window": "window", "Mean Accuracy": "cca_accuracy"})
    cca = cca[cca["window"].isin([1.0, 2.0, 3.0, 5.0])].copy()

    multiseed = pd.read_csv(RESULTS_DIR / "eegnet_1s_multiseed_summary.csv").iloc[0]
    seed_points = pd.read_csv(RESULTS_DIR / "eegnet_1s_multiseed_results.csv")

    eegnet_values = {
        1.0: float(multiseed["test_acc_mean"]),
        2.0: read_eegnet_result(2.0),
        3.0: read_eegnet_result(3.0),
        5.0: read_eegnet_result(5.0),
    }
    eegnet_err = {
        1.0: float(multiseed["test_acc_std"]),
        2.0: np.nan,
        3.0: np.nan,
        5.0: np.nan,
    }

    plot_data = cca.copy()
    plot_data["eegnet_accuracy"] = plot_data["window"].map(eegnet_values)
    plot_data["eegnet_sd"] = plot_data["window"].map(eegnet_err)
    plot_data["delta_eegnet_minus_cca"] = plot_data["eegnet_accuracy"] - plot_data["cca_accuracy"]
    plot_data.to_csv(SOURCE_DATA, index=False)

    x = plot_data["window"].to_numpy(float)
    cca_y = plot_data["cca_accuracy"].to_numpy(float)
    eeg_y = plot_data["eegnet_accuracy"].to_numpy(float)
    eeg_sd = plot_data["eegnet_sd"].to_numpy(float)
    delta = plot_data["delta_eegnet_minus_cca"].to_numpy(float)

    colors = {
        "cca": "#5B616A",
        "eegnet": "#3978A8",
        "positive": "#5AA469",
        "negative": "#C75D5D",
        "light_blue": "#D8E8F3",
        "grid": "#D7DCE2",
        "text": "#20242A",
    }

    fig = plt.figure(figsize=(7.2, 4.4), constrained_layout=False)
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.55, 1.0],
        height_ratios=[1.0, 1.0],
        left=0.075,
        right=0.985,
        top=0.93,
        bottom=0.13,
        wspace=0.34,
        hspace=0.48,
    )
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    # Panel A: main comparison across window lengths.
    ax_a.plot(x, cca_y, marker="o", ms=4.2, lw=1.6, color=colors["cca"], label="CCA")
    ax_a.plot(x, eeg_y, marker="o", ms=4.2, lw=1.8, color=colors["eegnet"], label="EEGNet")
    ax_a.errorbar(
        [1.0],
        [eegnet_values[1.0]],
        yerr=[eegnet_err[1.0]],
        fmt="none",
        ecolor=colors["eegnet"],
        elinewidth=1.0,
        capsize=2.5,
        capthick=1.0,
        zorder=3,
    )
    ax_a.set_xlim(0.78, 5.22)
    ax_a.set_ylim(0.20, 1.00)
    ax_a.set_xticks([1, 2, 3, 5])
    ax_a.set_xlabel("Time window (s)")
    ax_a.set_ylabel("Test accuracy")
    ax_a.grid(axis="y", color=colors["grid"], linewidth=0.45, alpha=0.8)
    ax_a.legend(loc="lower right", handlelength=1.6)
    ax_a.text(1.03, 0.60, "1 s mean ± s.d.\n(n = 5 seeds)", color=colors["eegnet"], fontsize=6.2)
    ax_a.text(-0.10, 1.03, "a", transform=ax_a.transAxes, fontsize=9, fontweight="bold", va="bottom")

    # Panel B: gain/loss relative to CCA.
    bar_colors = [colors["positive"] if v >= 0 else colors["negative"] for v in delta]
    ax_b.axhline(0, color="#2F3338", linewidth=0.7)
    ax_b.bar(x.astype(str), delta, color=bar_colors, width=0.62, edgecolor="none")
    ax_b.set_ylim(-0.04, 0.30)
    ax_b.set_ylabel("Accuracy difference")
    ax_b.set_xlabel("Time window (s)")
    ax_b.grid(axis="y", color=colors["grid"], linewidth=0.45, alpha=0.8)
    ax_b.text(0.02, 0.95, "EEGNet - CCA", transform=ax_b.transAxes, ha="left", va="top", fontsize=6.5)
    for i, v in enumerate(delta):
        va = "bottom" if v >= 0 else "top"
        offset = 0.008 if v >= 0 else -0.008
        ax_b.text(i, v + offset, f"{v:+.3f}", ha="center", va=va, fontsize=5.8, color=colors["text"])
    ax_b.text(-0.20, 1.03, "b", transform=ax_b.transAxes, fontsize=9, fontweight="bold", va="bottom")

    # Panel C: 1 s multi-seed stability.
    seed_x = np.arange(len(seed_points))
    seed_y = seed_points["test_acc"].to_numpy(float)
    ax_c.scatter(seed_x, seed_y, s=26, color=colors["eegnet"], edgecolor="white", linewidth=0.5, zorder=3)
    mean_y = float(multiseed["test_acc_mean"])
    sd_y = float(multiseed["test_acc_std"])
    ax_c.axhline(mean_y, color=colors["eegnet"], linewidth=1.2)
    ax_c.fill_between([-0.45, len(seed_x) - 0.55], mean_y - sd_y, mean_y + sd_y, color=colors["light_blue"], zorder=0)
    ax_c.set_xlim(-0.45, len(seed_x) - 0.55)
    ax_c.set_ylim(0.535, 0.582)
    ax_c.set_xticks(seed_x)
    ax_c.set_xticklabels(seed_points["seed"].astype(str).tolist())
    ax_c.set_xlabel("Random seed")
    ax_c.set_ylabel("1 s test accuracy")
    ax_c.grid(axis="y", color=colors["grid"], linewidth=0.45, alpha=0.8)
    ax_c.text(0.02, 0.96, f"mean = {mean_y:.3f}\ns.d. = {sd_y:.3f}", transform=ax_c.transAxes, ha="left", va="top", fontsize=6.4)
    ax_c.text(-0.20, 1.03, "c", transform=ax_c.transAxes, fontsize=9, fontweight="bold", va="bottom")

    fig.suptitle("EEGNet improves short-window SSVEP decoding but not the long-window CCA baseline", x=0.075, y=0.985, ha="left", fontsize=8.8, fontweight="bold")

    for ext in ["svg", "pdf", "png", "tiff"]:
        dpi = 600 if ext in {"png", "tiff"} else None
        fig.savefig(f"{OUT_PREFIX}.{ext}", bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    print(f"Saved {OUT_PREFIX}.svg/.pdf/.png/.tiff")
    print(f"Saved {SOURCE_DATA}")


if __name__ == "__main__":
    main()
