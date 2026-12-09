from pathlib import Path
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# ============================================================
# PROJECT DIRECTORIES
# ============================================================

from project_paths import MANIFEST_DIR, RESULTS_DIR

RUNS = MANIFEST_DIR
OUT = RESULTS_DIR / "final_experiments"
OUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# LOAD EXPERIMENTAL DATA
# ============================================================

history_3k = pd.read_csv(
    RUNS / "synthetic_subset_training_history.csv"
)

history_10k = pd.read_csv(
    RUNS / "synthetic_extended_training_history.csv"
)

history_20k = pd.read_csv(
    RUNS / "synthetic_20k_training_history.csv"
)

history = pd.concat(
    [history_3k, history_10k, history_20k],
    ignore_index=True
)

history = (
    history.sort_values("step")
    .drop_duplicates("step", keep="last")
    .reset_index(drop=True)
)

comparison = pd.read_csv(
    OUT / "model_comparison.csv"
)

history.to_csv(
    OUT / "combined_training_history.csv",
    index=False
)

# ============================================================
# PUBLICATION STYLING
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

BLUE = "#2563A6"
ORANGE = "#D97706"
GREEN = "#16856B"
GRAY = "#64748B"


def save_figure(fig, name):
    fig.tight_layout()

    for extension in ["png", "pdf"]:
        fig.savefig(
            OUT / f"{name}.{extension}",
            dpi=300,
            bbox_inches="tight"
        )

    plt.close(fig)
    print("Saved:", name)


# ============================================================
# FIGURE 1: SYNTHETIC VALIDATION LEARNING CURVES
# ============================================================

fig, ax = plt.subplots(figsize=(8, 4.5))

ax.plot(
    history["step"],
    history["val_modal_iou"] * 100,
    color=BLUE,
    linewidth=2,
    label="Modal IoU"
)

ax.plot(
    history["step"],
    history["val_amodal_iou"] * 100,
    color=ORANGE,
    linewidth=2,
    label="Amodal IoU"
)

for step in [3000, 10000]:
    ax.axvline(
        step,
        color=GRAY,
        linestyle="--",
        alpha=0.6
    )

ax.axhline(
    comparison.iloc[0]["synthetic_modal_iou"],
    color=BLUE,
    linestyle=":",
    alpha=0.7,
    label="Official modal baseline"
)

ax.axhline(
    comparison.iloc[0]["synthetic_amodal_iou"],
    color=ORANGE,
    linestyle=":",
    alpha=0.7,
    label="Official amodal baseline"
)

selected = comparison.iloc[1:]

ax.scatter(
    selected["selected_step"],
    selected["synthetic_modal_iou"],
    color=BLUE,
    zorder=5,
    s=40
)

ax.set_xlabel("Training updates")
ax.set_ylabel("Validation IoU (%)")
ax.set_title("Synthetic-300 Validation Performance")
ax.set_xlim(0, 20500)
ax.set_ylim(0, 100)
ax.grid(alpha=0.2)
ax.legend(loc="lower right")

save_figure(
    fig,
    "figure_1_validation_curves"
)


# ============================================================
# FIGURE 2: TRAINING LOSS PROGRESSION
# ============================================================

fig, ax = plt.subplots(figsize=(8, 4.5))

loss_data = history[
    (history["step"] > 0)
    & history["train_total_loss"].notna()
].copy()

ax.plot(
    loss_data["step"],
    loss_data["train_total_loss"],
    color=BLUE,
    linewidth=2,
    label="Total training loss"
)

for step in [3000, 10000]:
    ax.axvline(
        step,
        color=GRAY,
        linestyle="--",
        alpha=0.6
    )

ax.set_xlabel("Training updates")
ax.set_ylabel("Training loss")
ax.set_title("Synthetic-300 Training Loss")
ax.grid(alpha=0.2)
ax.legend()

save_figure(
    fig,
    "figure_2_training_loss"
)


# ============================================================
# FIGURE 3: COMPLETE MODEL PERFORMANCE COMPARISON
# ============================================================

fig, ax = plt.subplots(figsize=(10, 5))

metrics = [
    "synthetic_modal_iou",
    "synthetic_amodal_iou",
    "davis17m_iou",
    "segtrack_iou"
]

labels = [
    "Synthetic\nModal",
    "Synthetic\nAmodal",
    "DAVIS17m",
    "SegTrack v2"
]

colors = [
    GRAY,
    ORANGE,
    BLUE,
    GREEN
]

model_labels = [
    "Official OCLR",
    "Synthetic-300 (3K)",
    "Synthetic-300 (10K)",
    "Synthetic-300 (20K)"
]

x = np.arange(len(metrics))
width = 0.19

for i, (_, row) in enumerate(comparison.iterrows()):

    values = [
        float(row[metric])
        for metric in metrics
    ]

    bars = ax.bar(
        x + (i - 1.5) * width,
        values,
        width,
        color=colors[i],
        label=model_labels[i]
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=3,
        fontsize=8
    )

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("IoU (%)")
ax.set_ylim(0, 105)
ax.set_title("OCLR Model Performance Comparison")
ax.legend(ncol=2, loc="upper right")
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_figure(
    fig,
    "figure_3_model_comparison"
)


# ============================================================
# FIGURE 4: REAL-WORLD GENERALIZATION
# ============================================================

fig, ax = plt.subplots(figsize=(8, 4.5))

ours = comparison.iloc[1:]
official = comparison.iloc[0]

budgets = ours["training_budget"]

ax.plot(
    budgets,
    ours["davis17m_iou"],
    marker="o",
    markersize=7,
    linewidth=2,
    color=BLUE,
    label="DAVIS17m"
)

ax.plot(
    budgets,
    ours["segtrack_iou"],
    marker="s",
    markersize=7,
    linewidth=2,
    color=GREEN,
    label="SegTrack v2"
)

ax.axhline(
    official["davis17m_iou"],
    color=BLUE,
    linestyle="--",
    alpha=0.7,
    label="Official DAVIS17m"
)

ax.axhline(
    official["segtrack_iou"],
    color=GREEN,
    linestyle="--",
    alpha=0.7,
    label="Official SegTrack"
)

for _, row in ours.iterrows():

    ax.annotate(
        f"{row['davis17m_iou']:.2f}",
        (
            row["training_budget"],
            row["davis17m_iou"]
        ),
        xytext=(0, -15),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=9
    )

    ax.annotate(
        f"{row['segtrack_iou']:.2f}",
        (
            row["training_budget"],
            row["segtrack_iou"]
        ),
        xytext=(0, -10),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=9
    )

ax.set_xticks([3000, 10000, 20000])
ax.set_xticklabels(["3K", "10K", "20K"])

ax.set_xlabel("Training update budget")
ax.set_ylabel("Real-world IoU (%)")
ax.set_title("Generalization with Limited Synthetic Data")

ax.set_xlim(2000, 21000)
ax.set_ylim(30, 75)

ax.grid(alpha=0.2)
ax.legend(ncol=2, loc="upper center")

save_figure(
    fig,
    "figure_4_real_world_generalization"
)


# ============================================================
# FIGURE 5: RELATIVE TRAINING RESOURCES AND PERFORMANCE
# ============================================================

fig, ax = plt.subplots(figsize=(8, 4.5))

official = comparison.iloc[0]
final = comparison.iloc[-1]

values = [
    final["synthetic_train_sequences"]
    / official["synthetic_train_sequences"] * 100,

    final["training_budget"]
    / official["training_budget"] * 100,

    final["davis17m_iou"]
    / official["davis17m_iou"] * 100,

    final["segtrack_iou"]
    / official["segtrack_iou"] * 100
]

labels = [
    "Training sequences",
    "Training updates",
    "DAVIS17m performance",
    "SegTrack v2 performance"
]

bars = ax.barh(
    labels,
    values,
    color=[GRAY, GRAY, BLUE, GREEN],
    height=0.55,
    zorder=3
)

# Place short-bar labels outside and long-bar labels inside.
# This avoids overlap with the 100% reference line.

for bar, value in zip(bars, values):

    y = bar.get_y() + bar.get_height() / 2

    if value < 20:

        ax.text(
            value + 1.5,
            y,
            f"{value:.2f}%",
            ha="left",
            va="center",
            color="black",
            fontsize=10
        )

    else:

        ax.text(
            value - 2,
            y,
            f"{value:.2f}%",
            ha="right",
            va="center",
            color="white",
            fontsize=10,
            fontweight="bold"
        )

ax.axvline(
    100,
    color="black",
    linestyle="--",
    linewidth=1,
    label="Official OCLR reference"
)

ax.invert_yaxis()
ax.set_xlim(0, 115)

ax.set_xlabel(
    "Percentage of official OCLR reference"
)

ax.set_title(
    "Resource-Constrained OCLR Reproduction"
)

ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)

ax.legend(loc="upper right")

save_figure(
    fig,
    "figure_5_resource_comparison"
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("FINAL FIGURES GENERATED")
print("Combined history records:", len(history))
print("Output directory:", OUT)
print("=" * 60)