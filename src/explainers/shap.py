from captum.attr import KernelShap

from .lime import LIME


class KernelSHAP(LIME):
    """Post-hoc: KernelSHAP (Lundberg & Lee, 2017) over the same superpixels and fill as LIME, through Captum.

    LIME with the Shapley kernel: subsets are drawn by size with probability proportional
    to (M - 1) / (|z| (M - |z|)), the full and the empty set are added with a large weight,
    and an unregularised linear regression gives each superpixel its Shapley value. The
    values sum to p(tile) - p(all superpixels hidden), so with `fill: mean` a benign
    prediction can get mostly negative values. Same arguments as LIME, kernel_width unused;
    `n_samples` defaults to the shap package's 2 M + 2048 for M superpixels (2176 for 64),
    as KernelSHAP is noisier than LIME for the same number.
    """

    def attribution(self) -> KernelShap:
        return KernelShap(self.predict)

    def samples(self, m: int) -> int:
        return self.n_samples or 2 * m + 2048
