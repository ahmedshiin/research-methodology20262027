"""
Paper figures from the outputs of experiments.py.

    python make_figures.py --results results --out figures

Produces:
    fig_accuracy_vs_k.pdf   test accuracy vs number of landmarks, per method and classifier
    fig_hand_subsets.pdf    landmarks selected by each method (k = 4) on a hand skeleton
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9,
                     "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8,
                     "ytick.labelsize": 8})

LANDMARK_NAMES = [
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]

# Schematic right hand, palm facing the camera (for display only).
HAND_XY = [
    (0.00, 0.00),
    (-0.35, 0.25), (-0.65, 0.50), (-0.85, 0.75), (-1.00, 1.00),
    (-0.35, 0.95), (-0.40, 1.35), (-0.43, 1.65), (-0.45, 1.92),
    (0.00, 1.00), (0.00, 1.45), (0.00, 1.78), (0.00, 2.07),
    (0.32, 0.93), (0.36, 1.33), (0.39, 1.62), (0.41, 1.88),
    (0.60, 0.80), (0.70, 1.10), (0.77, 1.33), (0.83, 1.55),
]
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
         (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]

METHODS = [  # (key in results, legend label, colour, marker)
    ("greedy", "Greedy forward (wrapper)", "#c0392b", "o"),
    ("rf", "RF importance (embedded)", "#2e7d32", "s"),
    ("manual", "Manual (Gil-Martín et al.)", "#1f5fa8", "D"),
    ("random", "Random subsets (control)", "#7f7f7f", "v"),
    ("mi", "Mutual information (filter)", "#e08a00", "^"),
]


def aggregate(per_fold_csv):
    """Mean/std over test groups, random draws averaged per fold first (as in experiments.py)."""
    df = pd.read_csv(per_fold_csv)
    per_fold = df.groupby(["model", "method", "k", "fold"], as_index=False)["accuracy"].mean()
    agg = per_fold.groupby(["model", "method", "k"])["accuracy"].agg(["mean", "std"]).reset_index()
    return agg


def plot_accuracy(agg, out_path):
    models = [m for m in ["svm", "rf"] if m in set(agg.model)]
    titles = {"svm": "SVM (RBF kernel)", "rf": "Random Forest"}
    fig, axes = plt.subplots(1, len(models), figsize=(7.0, 2.6), squeeze=False)
    for ax, model in zip(axes[0], models):
        sub = agg[agg.model == model]
        ref = sub[sub.method == "all"]["mean"].iloc[0]
        ax.axhline(100 * ref, color="black", ls="--", lw=0.9, label="All 21 landmarks")
        for key, label, color, marker in METHODS:
            m = sub[sub.method == key].sort_values("k")
            if m.empty:
                continue
            ax.errorbar(m.k, 100 * m["mean"], yerr=100 * m["std"], color=color, marker=marker,
                        ms=4, lw=1.2, capsize=2, label=label)
        ax.set_title(titles[model])
        ax.set_xlabel("Number of landmarks $k$")
        ax.set_ylabel("Test accuracy (%)")
        ax.set_xticks(sorted(sub[sub.method != "all"].k.unique()))
        ax.grid(alpha=0.3, lw=0.5)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(Path(out_path).with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_hands(selections, out_path, k=4):
    panels = [("manual", "Manual (Gil-Martín et al.)"), ("mi", "Mutual information"),
              ("rf", "RF importance"), ("greedy", "Greedy forward")]
    panels = [(key, t) for key, t in panels if f"{key}_k{k}" in selections["subsets"]]
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 2.3))
    for ax, (key, title) in zip(axes, panels):
        chosen = {LANDMARK_NAMES.index(n) for n in selections["subsets"][f"{key}_k{k}"]}
        for a, b in BONES:
            ax.plot([HAND_XY[a][0], HAND_XY[b][0]], [HAND_XY[a][1], HAND_XY[b][1]],
                    color="#b0b0b0", lw=1.2, zorder=1)
        for i, (x, y) in enumerate(HAND_XY):
            sel = i in chosen
            ax.scatter(x, y, s=55 if sel else 14, color="#c0392b" if sel else "#d9d9d9",
                       edgecolor="black" if sel else "#a0a0a0", lw=0.6, zorder=2)
        n_fingers = len({LANDMARK_NAMES[i].split("_")[0] for i in chosen} - {"wrist"})
        ax.set_title(f"{title}\n({n_fingers} finger{'s' if n_fingers > 1 else ''} covered)")
        ax.set_aspect("equal")
        ax.set_xlim(-1.2, 1.05)
        ax.set_ylim(-0.15, 2.2)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(Path(out_path).with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="figures")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plot_accuracy(aggregate(Path(args.results) / "results_per_fold.csv"), out / "fig_accuracy_vs_k.pdf")
    with open(Path(args.results) / "selections.json", encoding="utf-8") as fh:
        plot_hands(json.load(fh), out / "fig_hand_subsets.pdf")
    print(f"Figures written to {out.resolve()}")


if __name__ == "__main__":
    main()
