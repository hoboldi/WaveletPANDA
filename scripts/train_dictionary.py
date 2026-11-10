"""Fine-tune the Learnlet on PANDA tiles as a denoiser, as Bonjean et al. (2026, LCS) do.

uv run python scripts/train_dictionary.py configs/dict_learnlet_panda.yaml

Starts from the `dictionary` section (by default the ImageNet weights) and trains on
the config's `data` (training folds). Every colour channel of a tile is one grey
image; each gets Gaussian noise with sigma ~ U(0, sigma_max), and the loss is the MSE
to the clean channel (LCS: sigma_max 0.5, Adam, lr 1e-4). Tiles are drawn with equal
weight per class. Reports the validation PSNR (val_folds, fixed noise, one value per
`val_sigmas`) before training and after every epoch, and saves
experiments/<name>/learnlet.pt (best mean validation PSNR) and config.yaml.
"""
import shutil
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from src.data import build_dataset
from src.data.tiles import balanced_sampler
from src.dictionaries import build_dictionary

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def grey(x: torch.Tensor) -> torch.Tensor:
    """[B, 3, H, W] -> [3B, 1, H, W]: one grey image per colour channel."""
    return x.reshape(-1, 1, *x.shape[-2:])


def psnr(model, loader, sigmas, device) -> list[float]:
    """Mean PSNR (dB, range 1) of the denoised channels at each noise level, with fixed noise."""
    generator = torch.Generator(device="cpu").manual_seed(0)
    totals, count = torch.zeros(len(sigmas)), 0
    model.eval()
    with torch.no_grad():
        for x, _, _ in loader:
            x = grey(x)
            for j, sigma in enumerate(sigmas):
                noisy = x + sigma * torch.randn(x.shape, generator=generator)
                error = ((model(noisy.to(device), sigma).cpu() - x) ** 2).mean(dim=(1, 2, 3))
                totals[j] += (-10 * torch.log10(error)).sum()
            count += len(x)
    return (totals / count).tolist()


if __name__ == "__main__":
    config_path = Path(sys.argv[1])
    cfg = yaml.safe_load(config_path.read_text())
    train = cfg["train"]
    out = PROJECT_ROOT / "experiments" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(config_path, out / "config.yaml")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)

    train_set = build_dataset(**cfg["data"], augment=True)
    sampler = balanced_sampler(train_set, train["samples_per_epoch"])
    train_loader = DataLoader(train_set, train["batch_size"], sampler=sampler, num_workers=train["num_workers"])
    val_set = build_dataset(**{**cfg["data"], "folds": train["val_folds"]})
    val_set = Subset(val_set, torch.randperm(len(val_set))[:train["val_samples"]].tolist())
    val_loader = DataLoader(val_set, train["batch_size"], num_workers=train["num_workers"])

    model = build_dictionary(**cfg["dictionary"]).to(device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=train["lr"])
    sigmas = train["val_sigmas"]

    best = sum(psnr(model, val_loader, sigmas, device)) / len(sigmas)
    print(f"before fine-tuning: val PSNR {best:.2f} dB (mean over sigma {sigmas})")
    torch.save(model.state_dict(), out / "learnlet.pt")
    for epoch in range(train["epochs"]):
        model.train()
        total, count = 0.0, 0
        for x, _, _ in train_loader:
            x = grey(x).to(device)
            sigma = train["sigma_max"] * torch.rand(len(x), device=device)
            loss = ((model(x + sigma[:, None, None, None] * torch.randn_like(x), sigma) - x) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total, count = total + loss.item() * len(x), count + len(x)
        values = psnr(model, val_loader, sigmas, device)
        mean = sum(values) / len(values)
        print(f"epoch {epoch + 1}: train MSE {total / count:.5f}, val PSNR {mean:.2f} dB "
              f"({', '.join(f'{s}: {v:.2f}' for s, v in zip(sigmas, values))}), k_i {model.thresholds().detach().cpu().numpy().round(3)}")
        if mean > best:
            best = mean
            torch.save(model.state_dict(), out / "learnlet.pt")
    print(f"best val PSNR {best:.2f} dB")
