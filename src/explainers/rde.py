import torch
from torch import Tensor

from src.dictionaries import build_dictionary

from .base import Explainer


def center(t: Tensor, h: int, w: int) -> Tensor:
    """The central h x w of t [..., H, W] (a dictionary may work on a padded tile)."""
    top, left = (t.shape[-2] - h) // 2, (t.shape[-1] - w) // 2
    return t[..., top:top + h, left:left + w]


# Default l1 per representation, calibrated on resnet50_grid512 (2026-11-14; the ImageNet ResNet-50,
# fine-tuned end to end, since replaced by the Lunit one: recalibrate): RDE on one
# random validation tile (fold 1) per cancer class (G3, G4, G5), predicted class, default
# settings otherwise; l1 tried from large to small (100, 30, 10, 3, ...) and the largest
# kept whose mean |p(tile) - p(masked + noise)| was <= 0.05: pixel 0.017 at l1 3 (0.9 % of
# pixels kept; 0.053 at 10), starlet 0.014 at 3 (1.2 % kept; 0.053 at 10), shearlet 0.031
# at 10 (0.3 % kept; 0.080 at 30). Learnlet was not calibrated (a step took > 20 min) and
# keeps 1. Only three tiles of one model, so a rough guide.
L1 = {"pixel": 3.0, "starlet": 3.0, "shearlet": 10.0}


class RDE(Explainer):
    """Post-hoc: rate-distortion explanation (Macdonald et al., 2019) over a dictionary.

    Optimises a mask m in [0, 1] over the coefficients c of the tile, one mask shared
    by the three colours, so that the obfuscated tile decode(m * c + (1 - m) * v), with
    random v, still gets the target class, while few coefficients are kept:

        loss = mean_v (p - p_target(obfuscated))^2 + l1 * mean(m) + l1_spatial * mean clamp(grey(decode(m * c)), 0, 1)

    p is the tile's own probability, so the obfuscated tile should keep the model's
    output, as RDE defines the distortion. `maximize_label` sets p to 1, as the ShearletX
    code does; on PANDA that overshoots (a few coefficients plus noise drive the class
    to ~0.97, above the tile's own probability). With `representation` pixel this is
    plain RDE, with starlet a wavelet mask, with shearlet ShearletX, with learnlet the
    HistoX method of the dictionarylearning repo.

    The fill v differs from the ShearletX/HistoX code in two ways. (1) It is the
    dictionary's own levels of a white-noise image (one image for the three colours),
    each channel scaled to the std of that channel of the grey tile, so the noise of a
    level stays in that level's band. Independent noise per coefficient, as in that
    code, is filtered back into the band by the shearlet's synthesis, but the starlet
    and the Learnlet add their levels up, so it reached the image as pixel-scale speckle
    whatever level was masked. (2) It lies around the tile's mean per colour, not the
    grey mean, so masked content keeps the tile's colour instead of turning grey.
    `obfuscation` uniform gives the noise the std of mean + std * U(-1, 1), as before;
    gaussian the full std; zeros fills with 0.

    The spatial term (ShearletX) is the clamped grey explanation. It mostly charges
    for brightness: for pixel RDE it weights every kept pixel by its brightness (a lumen
    costs about twice a nucleus), so `l1_spatial` None means 0 for pixel (plain RDE has
    no such term) and 1 for the multiscale dictionaries (HistoX used 3.5). `l1` None
    takes the dictionary's value in `L1` (see there), since the dictionaries have very
    different numbers of coefficients per pixel. The expectation over v uses
    `noise_bs` fills per step (16, as the ShearletX paper), `noise_chunk` at a time, so
    memory does not grow with noise_bs. steps and lr follow the HistoX notebooks. Other
    keyword arguments go to the dictionary (e.g. the Learnlet's `checkpoint`).

    `explain` returns the kept fraction of coefficients per pixel, averaged over the
    detail levels [B, H, W] (all levels but the coarse one; pixel has a single level),
    so the heatmap does not depend on how much the coarse level weighs. It also sets
    `self.scales` (per level, coarse included, [B, L, H, W]), `self.images` (the
    explanation [B, 3, H, W]: the kept coefficients on the mean fill,
    decode(m * c + (1 - m) * E[v])) and `self.probabilities` (the target probability
    of the obfuscated tile with the final mask, mean over noise_bs fills [B], to compare
    with the tile's own). Tiles are explained one at a time.
    """

    def __init__(self, model, representation: str = "learnlet", steps: int = 150, lr: float = 0.1,
                 noise_bs: int = 16, noise_chunk: int = 4, l1: float | None = None, l1_spatial: float | None = None,
                 obfuscation: str = "uniform", maximize_label: bool = False, **dictionary_kwargs):
        super().__init__(model)
        device = next(model.parameters()).device
        self.l1 = L1.get(representation, 1.0) if l1 is None else l1
        self.dictionary = build_dictionary(representation, **dictionary_kwargs).eval().to(device)
        self.steps, self.lr, self.noise_bs, self.noise_chunk = steps, lr, noise_bs, noise_chunk
        self.l1_spatial = (0.0 if representation == "pixel" else 1.0) if l1_spatial is None else l1_spatial
        self.obfuscation, self.maximize_label = obfuscation, maximize_label
        if obfuscation not in ("uniform", "gaussian", "zeros"):
            raise ValueError(f"Unknown obfuscation {obfuscation!r}: uniform, gaussian or zeros")

    def statistics(self, level: Tensor) -> tuple[Tensor, Tensor]:
        """Mean of each colour [1, C, K, 1, 1] and std of the grey tile [1, 1, K, 1, 1] per channel; 0 for zeros."""
        if self.obfuscation == "zeros":
            return torch.zeros_like(level[:, :, :, :1, :1]), torch.zeros_like(level[:, :1, :, :1, :1])
        return level.mean(dim=(3, 4), keepdim=True), level.mean(dim=1, keepdim=True).std(dim=(3, 4), keepdim=True)

    def perturbations(self, levels: list[Tensor], size: tuple[int, int], n: int) -> list[Tensor]:
        """n random fills per level [n, C, K, H, W] (see the class docstring)."""
        if self.obfuscation == "zeros":
            return [torch.zeros_like(c[:, :1]) for c in levels]
        device = levels[0].device
        if self.obfuscation == "uniform":
            noise, spread = 2 * torch.rand(n, 1, *size, device=device) - 1, 3 ** -0.5
        else:
            noise, spread = torch.randn(n, 1, *size, device=device), 1.0
        with torch.no_grad():
            noise_levels = self.dictionary.encode(noise)
        fills = []
        for c, v in zip(levels, noise_levels):
            mean, std = self.statistics(c)
            fills.append(mean + std * spread * v / v.std(dim=(3, 4), keepdim=True).clamp_min(1e-12))
        return fills

    def obfuscate(self, masks: list[Tensor], levels: list[Tensor], size: tuple[int, int], n: int) -> Tensor:
        """decode(m * c + (1 - m) * v) for n random fills v [n, 3, H, W]."""
        fills = self.perturbations(levels, size, n)
        return self.dictionary.decode([m * c + (1 - m) * v for m, c, v in zip(masks, levels, fills)])

    def chunks(self) -> list[int]:
        return [min(self.noise_chunk, self.noise_bs - i) for i in range(0, self.noise_bs, self.noise_chunk)]

    def explain_one(self, x: Tensor, target: int) -> tuple[list[Tensor], Tensor, Tensor]:
        """Masks (one per level, [1, 1, K, H, W]), the explanation
        image [1, 3, H, W] and the target probability of the obfuscated tile for one tile x [1, 3, H, W]."""
        size = tuple(x.shape[-2:])
        with torch.no_grad():
            levels = self.dictionary.encode(x)
            p = 1.0 if self.maximize_label else self.model(x).softmax(1)[0, target]
        masks = [torch.ones_like(level[:, :1]).requires_grad_() for level in levels]
        count = sum(m.numel() for m in masks)
        optimizer = torch.optim.Adam(masks, lr=self.lr)
        for _ in range(self.steps):
            with torch.enable_grad():
                loss = self.l1 * sum(m.sum() for m in masks) / count
                if self.l1_spatial:
                    kept = self.dictionary.decode([m * c for m, c in zip(masks, levels)])
                    kept = kept.mean(1).clamp(0, 1)  # grey
                    loss = loss + self.l1_spatial * kept.mean()
                gradients = list(torch.autograd.grad(loss, masks))  # only the masks, not the model's weights
                for n in self.chunks():  # distortion: mean over noise_bs fills, summed chunk by chunk
                    p_obfuscated = self.model(self.obfuscate(masks, levels, size, n).clamp(0, 1)).softmax(1)[:, target]
                    distortion = ((p - p_obfuscated) ** 2).sum() / self.noise_bs
                    gradients = [g + d for g, d in zip(gradients, torch.autograd.grad(distortion, masks))]
            for m, g in zip(masks, gradients):
                m.grad = g
            optimizer.step()
            with torch.no_grad():
                for m in masks:
                    m.clamp_(0, 1)
        with torch.no_grad():
            p_obfuscated = sum(self.model(self.obfuscate(masks, levels, size, n).clamp(0, 1)).softmax(1)[:, target].sum()
                               for n in self.chunks()) / self.noise_bs
            image = self.dictionary.decode([m * c + (1 - m) * self.statistics(c)[0] for m, c in zip(masks, levels)])
        return [m.detach() for m in masks], image.clamp(0, 1), p_obfuscated

    def explain(self, x: Tensor, target: Tensor) -> Tensor:
        scales, images, probabilities = [], [], []
        for i in range(len(x)):
            masks, image, p_obfuscated = self.explain_one(x[i:i + 1], int(target[i]))
            scales.append(torch.stack([center(m[0].mean((0, 1)), *x.shape[-2:]) for m in masks]))  # [L, H, W]
            images.append(image[0])
            probabilities.append(p_obfuscated)
        self.scales, self.images, self.probabilities = torch.stack(scales), torch.stack(images), torch.stack(probabilities)
        detail = self.scales[:, :-1] if self.scales.shape[1] > 1 else self.scales
        return detail.mean(1)
