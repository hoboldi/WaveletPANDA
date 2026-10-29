import matplotlib

matplotlib.use("Agg")  # write files, no window
import matplotlib.pyplot as plt
import numpy as np
from torch import Tensor

# Mask colours: stroma and background stay uncoloured; benign epithelium, Gleason 3, 4, 5.
MASK_COLOURS = np.array([[0, 0, 0], [0, 0, 0], [0, 0.8, 0], [1, 1, 0], [1, 0.5, 0], [1, 0, 0]])


def save_explanations(images: Tensor, masks: Tensor, heatmaps: Tensor, titles: list[str], path):
    """One column per tile: the tile, its mask overlay and its heatmap overlay.

    images [N, 3, H, W] in [0, 1], masks [N, H, W] (0-5), heatmaps [N, H, W];
    each heatmap is scaled to its own 99th percentile.
    """
    n = len(images)
    fig, axes = plt.subplots(3, n, figsize=(2.2 * n, 6.8), squeeze=False)
    for i in range(n):
        image, mask = images[i].permute(1, 2, 0).numpy().clip(0, 1), masks[i].numpy()
        heat = heatmaps[i].numpy()
        heat = np.clip(heat / (np.percentile(heat, 99) + 1e-12), 0, 1)
        tinted = np.where((mask >= 2)[..., None], 0.6 * image + 0.4 * MASK_COLOURS[mask], image).clip(0, 1)
        axes[0, i].imshow(image)
        axes[0, i].set_title(titles[i], fontsize=8)
        axes[1, i].imshow(tinted)
        axes[2, i].imshow(image)
        axes[2, i].imshow(heat, cmap="inferno", alpha=0.6)
    for ax in axes.ravel():
        ax.axis("off")
    for row, label in enumerate(["tile", "mask", "heatmap"]):
        axes[row, 0].text(-0.08, 0.5, label, transform=axes[row, 0].transAxes, rotation=90, va="center", ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
