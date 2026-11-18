"""Training figures: per-run curves + test confusion matrix, and the confusion overview of all runs."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, no window
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import LinearSegmentedColormap

CLASS_NAMES = ["benign", "G3", "G4", "G5"]
# rows of the confusion overview: (run name prefix, suffix) -> label; run = <prefix>_<grid><suffix>
MODELS = {("cnn", "_finetune"): "ResNet-50 (Lunit MoCo v2), fine-tuned",
          ("vit", ""): "ViT-S/16 (Lunit DINO), head only"}
GRIDS = {"grid256": "124 µm", "grid512": "249 µm", "grid1024": "498 µm"}
COLOR, TRAIN_COLOR = "#2a78d6", "#eb6834"  # validation (picks model.pt), training
INK, MUTED, GRID_LINE = "#1f1f1e", "#6b6b66", "#e6e5e0"
BLUES = LinearSegmentedColormap.from_list(  # one hue, light -> dark
    "blues", ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
# panel -> (title, [(history key, series name)]); the circle marks the epoch of model.pt
PANELS = {"lr": ("learning rate", [("lr", None)]),
          "loss": ("loss (class-balanced cross-entropy)", [("train_loss", "train"), ("val_loss", "val")]),
          "balanced": ("balanced accuracy", [("train_balanced_accuracy", "train"), ("val_balanced_accuracy", "val")]),
          "accuracy": ("validation accuracy", [("val_accuracy", None)])}


def style(ax):
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(color=GRID_LINE, lw=0.8)
    ax.set_axisbelow(True)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(GRID_LINE)


def draw_confusion(ax, result, title):
    """One test.yaml confusion matrix on ax, rows normalised to the true class; returns the image."""
    counts = np.array(result["confusion"])
    share = counts / counts.sum(1, keepdims=True).clip(min=1)
    image = ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
    for t in range(4):
        for p in range(4):
            color = "white" if share[t, p] > 0.55 else INK
            ax.text(p, t - 0.1, f"{100 * share[t, p]:.0f}%", ha="center", va="center", color=color, fontsize=10)
            ax.text(p, t + 0.22, f"{counts[t, p]:,}", ha="center", va="center", color=color, fontsize=6.5)
    ax.set_title(f"{title}\nbal. acc. {result['balanced_accuracy']:.3f}, "
                 f"acc. {result['accuracy']:.3f}, {result['tiles']:,} tiles", fontsize=9, color=INK)
    ax.set_xticks(range(4), CLASS_NAMES, fontsize=8, color=MUTED)
    ax.set_yticks(range(4), CLASS_NAMES, fontsize=8, color=MUTED)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def plot_training(run: Path):
    """experiments/<run>/training.png: per epoch the lr, train and val loss, train and val balanced
    accuracy (the gap between them is the overfitting), validation accuracy (circle = best
    validation balanced accuracy, the saved model.pt), and the test-set confusion matrix."""
    history = yaml.safe_load((run / "history.yaml").read_text())
    epochs = [row["epoch"] for row in history]
    best = max(history, key=lambda row: row["val_balanced_accuracy"])
    fig, axes = plt.subplot_mosaic([["lr", "loss", "confusion"], ["accuracy", "balanced", "confusion"]],
                                   figsize=(15, 8), constrained_layout=True, width_ratios=[1, 1.3, 1.2])
    for name, (title, series) in PANELS.items():
        ax = axes[name]
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        for key, label in series:
            values = [row[key] for row in history]
            color = TRAIN_COLOR if label == "train" else COLOR
            if key == "lr":  # constant within an epoch: steps
                ax.step(epochs, values, where="mid", color=color, lw=2)
                ax.set_yscale("log")
            else:
                ax.plot(epochs, values, color=color, lw=2, label=label)
            ax.plot(best["epoch"], best[key], "o", ms=8, mfc="white", mec=color, mew=2)
            ax.annotate(f"{best[key]:.3g}", (best["epoch"], best[key]), xytext=(0, -16 if label == "train" else 9),
                        textcoords="offset points", ha="center", fontsize=8, color=INK)  # train below, val above
            if label:  # direct label at the line end
                ax.annotate(label, (epochs[-1], values[-1]), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=8, color=INK)
        if len(series) > 1:
            ax.legend(frameon=False, fontsize=8, labelcolor=INK)
        ax.set_xlabel("epoch", fontsize=8, color=MUTED)
        style(ax)
    ax = axes["confusion"]
    if (run / "test.yaml").exists():
        draw_confusion(ax, yaml.safe_load((run / "test.yaml").read_text()), "test set (fold 0), rows = true class")
        ax.set_xlabel("predicted", fontsize=8, color=MUTED)
        ax.set_ylabel("true", fontsize=8, color=MUTED)
    else:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "not tested yet", ha="center", va="center", color=MUTED)
    fig.suptitle(f"{run.name} (circle = best validation balanced accuracy, epoch {best['epoch']}, the saved model.pt)",
                 color=INK, fontsize=11)
    out = run / "training.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"saved {out}")


def plot_confusion_overview(experiments: Path):
    """experiments/confusion_matrices.png: the test confusion matrix of every <model>_<grid>[_finetune] run
    (rows normalised to the true class: diagonal = recall; cells show that share and the tile count)."""
    fig, axes = plt.subplots(len(MODELS), len(GRIDS), figsize=(13, 3.9 * len(MODELS)), constrained_layout=True,
                             squeeze=False)
    image = None
    for i, ((model, suffix), model_name) in enumerate(MODELS.items()):
        for j, (grid, grid_name) in enumerate(GRIDS.items()):
            ax = axes[i, j]
            path = experiments / f"{model}_{grid}{suffix}" / "test.yaml"
            if not path.exists():
                ax.set_axis_off()
                ax.text(0.5, 0.5, f"{model_name} · {grid}\nnot tested", ha="center", va="center", color=MUTED)
                continue
            image = draw_confusion(ax, yaml.safe_load(path.read_text()), f"{model_name} · {grid} ({grid_name})")
            if i == len(MODELS) - 1:
                ax.set_xlabel("predicted", fontsize=8, color=MUTED)
            if j == 0:
                ax.set_ylabel("true", fontsize=8, color=MUTED)
    if image is not None:
        fig.colorbar(image, ax=axes, shrink=0.4, label="share of true class")
    fig.suptitle("Test set (fold 0) confusion matrices, rows normalised to the true class", color=INK)
    out = experiments / "confusion_matrices.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"saved {out}")

