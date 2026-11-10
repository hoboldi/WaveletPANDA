import torch
from torch import Tensor

from src.dictionaries import build_dictionary

from .base import Explainer


class RDE(Explainer):
    """Post-hoc: rate-distortion explanation (Macdonald et al., 2019) over a dictionary.

    Optimises a mask m in [0, 1] over the coefficients c of the tile, one mask shared
    by the three colours, so that the obfuscated tile decode(m * c + (1 - m) * v), with
    random v, still gets the target class, while few coefficients are kept:

        loss = mean_v (p - p_target(obfuscated))^2 + l1 * mean(m) + l1_spatial * mean clamp(grey(decode(m * c)), 0, 1)

    p is the tile's own probability, so the obfuscated tile should keep the model's
    output, as RDE defines the distortion. `maximize_label` sets p to 1, as the ShearletX
    code does; on PANDA that overshoots (a few coefficients plus noise drive the class
    to ~0.97, above the tile's own probability). v is drawn per coefficient channel from
    the mean and std of the grey tile's coefficients, the same v for the three colours,
    and the spatial term is the clamped grey explanation, both as in the ShearletX code
    (Kolek et al., 2023). With `representation` pixel this is plain RDE, with starlet a
    wavelet mask, with shearlet ShearletX, with learnlet the HistoX method of the
    dictionarylearning repo. steps, lr, noise_bs and the weights follow that repo's
    histology notebooks (ShearletX's paper uses steps 300, noise_bs 16, l1_spatial 2);
    `jobs/explain_weights.sh` compares weights. Other keyword arguments go to the
    dictionary (e.g. the Learnlet's `checkpoint`).

    `explain` returns the kept fraction of coefficients per pixel, averaged over the
    levels [B, H, W]. It also sets `self.scales` (per level [B, L, H, W]), `self.images`
    (the explanation [B, 3, H, W]: the kept coefficients on the mean fill,
    decode(m * c + (1 - m) * E[v]), i.e. the obfuscated tile without its randomness;
    decode(m * c) alone is black once the coarse level is dropped) and
    `self.probabilities` (the target probability of the obfuscated tile with the final
    mask, mean over noise_bs fills [B], to compare with the tile's own). Tiles are
    explained one at a time.
    """

    def __init__(self, model, representation: str = "learnlet", steps: int = 150, lr: float = 0.1,
                 noise_bs: int = 4, l1: float = 1.0, l1_spatial: float = 3.5, obfuscation: str = "uniform",
                 maximize_label: bool = False, **dictionary_kwargs):
        super().__init__(model)
        device = next(model.parameters()).device
        self.dictionary = build_dictionary(representation, **dictionary_kwargs).eval().to(device)
        self.steps, self.lr, self.noise_bs = steps, lr, noise_bs
        self.l1, self.l1_spatial = l1, l1_spatial
        self.obfuscation, self.maximize_label = obfuscation, maximize_label
        if obfuscation not in ("uniform", "gaussian", "zeros"):
            raise ValueError(f"Unknown obfuscation {obfuscation!r}: uniform, gaussian or zeros")

    def statistics(self, level: Tensor) -> tuple[Tensor, Tensor]:
        """Mean and std of the fill [1, 1, K, 1, 1]: those of each of the K channels of the
        grey tile (the mean over colours) for uniform and gaussian noise, 0 for zeros."""
        if self.obfuscation == "zeros":
            zeros = torch.zeros_like(level[:, :1, :, :1, :1])
            return zeros, zeros
        grey = level.mean(dim=1, keepdim=True)
        return grey.mean(dim=(3, 4), keepdim=True), grey.std(dim=(3, 4), keepdim=True)

    def perturbation(self, level: Tensor) -> Tensor:
        """`noise_bs` random fills [noise_bs, 1, K, H, W], one for all colours."""
        mean, std = self.statistics(level)
        shape = (self.noise_bs, 1, *level.shape[2:])
        if self.obfuscation == "uniform":
            return mean + std * (2 * torch.rand(shape, device=level.device) - 1)
        return mean + std * torch.randn(shape, device=level.device)  # gaussian; zeros has mean = std = 0

    def obfuscate(self, masks: list[Tensor], levels: list[Tensor]) -> Tensor:
        """decode(m * c + (1 - m) * v) for `noise_bs` random fills v [noise_bs, 3, H, W]."""
        return self.dictionary.decode([m * c + (1 - m) * self.perturbation(c) for m, c in zip(masks, levels)])

    def explain_one(self, x: Tensor, target: int) -> tuple[list[Tensor], Tensor, Tensor]:
        """Masks (one per level, [1, 1, K, H, W]), the explanation image [1, 3, H, W] and the
        target probability of the obfuscated tile for one tile x [1, 3, H, W]."""
        with torch.no_grad():
            levels = self.dictionary.encode(x)
            p = 1.0 if self.maximize_label else self.model(x).softmax(1)[0, target]
        masks = [torch.ones_like(level[:, :1]).requires_grad_() for level in levels]
        count = sum(m.numel() for m in masks)
        optimizer = torch.optim.Adam(masks, lr=self.lr)
        for _ in range(self.steps):
            with torch.enable_grad():
                p_obfuscated = self.model(self.obfuscate(masks, levels).clamp(0, 1)).softmax(1)[:, target]
                kept = self.dictionary.decode([m * c for m, c in zip(masks, levels)])
                loss = ((p - p_obfuscated) ** 2).mean() + self.l1 * sum(m.sum() for m in masks) / count \
                    + self.l1_spatial * kept.mean(1).clamp(0, 1).mean()
                gradients = torch.autograd.grad(loss, masks)  # only the masks, not the model's weights
            for m, g in zip(masks, gradients):
                m.grad = g
            optimizer.step()
            with torch.no_grad():
                for m in masks:
                    m.clamp_(0, 1)
        with torch.no_grad():
            p_obfuscated = self.model(self.obfuscate(masks, levels).clamp(0, 1)).softmax(1)[:, target].mean()
            image = self.dictionary.decode([m * c + (1 - m) * self.statistics(c)[0] for m, c in zip(masks, levels)])
        return [m.detach() for m in masks], image.clamp(0, 1), p_obfuscated

    def explain(self, x: Tensor, target: Tensor) -> Tensor:
        scales, images, probabilities = [], [], []
        for i in range(len(x)):
            masks, image, p_obfuscated = self.explain_one(x[i:i + 1], int(target[i]))
            scales.append(torch.stack([m[0, 0].mean(0) for m in masks]))  # [L, H, W]
            images.append(image[0])
            probabilities.append(p_obfuscated)
        self.scales, self.images, self.probabilities = torch.stack(scales), torch.stack(images), torch.stack(probabilities)
        return self.scales.mean(1)
