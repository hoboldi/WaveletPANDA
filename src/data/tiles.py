"""Tiles of the shared grids, read on the fly from the slides.

`scripts/tiling.py` lays square grids over every slide (one CSV per grid, see
`grid_rows`). The datasets read the cells at any resolution `mpp`, so the grid
(field of view) and the resolution are both config choices. See
docs/preprocessing_plan.md for why things are done this way.
"""
from pathlib import Path

import numpy as np
import openslide
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEVEL0_MPP = 0.486          # µm per pixel at PANDA level 0
LABELS = {"benign": 0, "3": 1, "4": 2, "5": 3}  # tile classes: benign, Gleason 3/4/5
MIN_TISSUE = 0.5            # keep cells that are at least half tissue
MIN_PATTERN = 0.05          # a pattern counts if it covers >= 5% of the annotated tissue
SLIDE_CACHE = 64 << 20      # bytes of decoded slide tiles kept per process, shared by all its slides
                            # (OpenSlide's default, 32 MiB per slide, ran 8 workers past 64 GB)
COLOR_JITTER = 0.0          # off, as in Kabir et al. (2025); e.g. 0.05 scales/shifts stain amounts by up to 5% (sweep)

# Ruifrok & Johnston (2001) stain vectors in optical density (rows: haematoxylin, eosin, DAB),
# the same matrix as scikit-image's rgb2hed.
RGB_FROM_HED = torch.tensor([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
HED_FROM_RGB = torch.linalg.inv(RGB_FROM_HED)

# Where an explanation of each tile class should point: mask values (strict, lenient).
TARGET_PIXELS = {
    0: ({2}, {1, 2}),           # benign: benign epithelium / all non-cancer tissue
    1: ({3}, {3, 4, 5}),        # Gleason 3: pattern 3 / any cancer
    2: ({4}, {3, 4, 5}),
    3: ({5}, {3, 4, 5}),
}


def ground_truth(mask: torch.Tensor, target: int, lenient: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Bool maps (region, scored) for explaining tile class `target` on a mask [H, W].

    `scored` drops mask value 0 (background or unknown), which counts neither as hit nor miss.
    """
    region = torch.isin(mask, torch.tensor(sorted(TARGET_PIXELS[target][lenient])))
    return region, mask > 0


def augment(image: torch.Tensor, mask: torch.Tensor | None = None, jitter: float = COLOR_JITTER):
    """One of the 8 flips/90° rotations (the same for image and mask), plus HED colour jitter if `jitter` > 0."""
    k, flip = int(torch.randint(4, ())), bool(torch.rand(()) < 0.5)
    image = torch.rot90(image, k, (1, 2))
    image = image.flip(2) if flip else image
    if jitter:
        density = -torch.log(image.clamp(min=1 / 255))
        stains = torch.einsum("chw,cd->dhw", density, HED_FROM_RGB)
        scale, shift = 1 + jitter * (2 * torch.rand(3) - 1), jitter * (2 * torch.rand(3) - 1)
        stains = stains * scale[:, None, None] + shift[:, None, None]
        image = torch.exp(-torch.einsum("dhw,dc->chw", stains, RGB_FROM_HED)).clamp(0, 1)
    if mask is None:
        return image
    mask = torch.rot90(mask, k, (0, 1))
    return image, (mask.flip(1) if flip else mask)


def otsu(values: np.ndarray) -> float:
    """Otsu threshold of uint8 values."""
    hist = np.bincount(values.ravel(), minlength=256).astype(float)
    weight = np.cumsum(hist)
    mean = np.cumsum(hist * np.arange(256))
    between = (mean[-1] * weight - mean * weight[-1]) ** 2 / (weight * (weight[-1] - weight) + 1e-12)
    return float(np.argmax(between))


def tile_label(fractions: np.ndarray, tissue: float) -> str:
    """Highest Gleason pattern covering >= MIN_PATTERN of the annotated tissue,
    'benign' without cancer, '' when unclear or mostly unannotated."""
    annotated = 1 - fractions[0]  # mask 0 = background or unknown
    if annotated < MIN_TISSUE * tissue or annotated == 0:
        return ""
    if fractions[3:].sum() == 0:
        return "benign"
    for grade in (5, 4, 3):
        if fractions[grade] >= MIN_PATTERN * annotated:
            return str(grade)
    return ""


def grid_rows(image_path, mask_path, sizes=(512, 1024)) -> dict[int, list[dict]]:
    """Cells of a non-overlapping level-0 grid per cell size.

    Tissue comes from the image (Otsu on saturation at level 2, closed with a
    5 px ~ 39 µm filter so gland lumens count as tissue), never from the mask.
    The mask only gives the class fractions f0..f5 (level 1, exact labels).
    """
    slide, mask = openslide.OpenSlide(image_path), openslide.OpenSlide(mask_path)
    thumb = slide.read_region((0, 0), 2, slide.level_dimensions[2]).convert("RGB")
    saturation = np.asarray(thumb.convert("HSV"))[..., 1]
    tissue = Image.fromarray(((saturation > otsu(saturation)) * 255).astype(np.uint8))
    tissue = np.asarray(tissue.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))) > 0
    labels = np.asarray(mask.read_region((0, 0), 1, mask.level_dimensions[1]))[..., 0]
    down2, down1 = round(slide.level_downsamples[2]), round(mask.level_downsamples[1])

    rows = {}
    for size in sizes:
        c2, c1 = size // down2, size // down1  # cell size at level 2 and level 1
        n_y = min(tissue.shape[0] // c2, labels.shape[0] // c1)
        n_x = min(tissue.shape[1] // c2, labels.shape[1] // c1)
        cell_tissue = tissue[:n_y * c2, :n_x * c2].reshape(n_y, c2, n_x, c2).mean(axis=(1, 3))
        crop = labels[:n_y * c1, :n_x * c1]
        fractions = np.stack([(crop == k).reshape(n_y, c1, n_x, c1).mean(axis=(1, 3)) for k in range(6)], -1)
        rows[size] = [
            dict(image_id=Path(image_path).stem, x=j * size, y=i * size, size0=size,
                 tissue=round(float(cell_tissue[i, j]), 4),
                 **{f"f{k}": round(float(fractions[i, j, k]), 4) for k in range(6)},
                 label=tile_label(fractions[i, j], cell_tissue[i, j]))
            for i, j in zip(*np.nonzero(cell_tissue >= MIN_TISSUE))
        ]
    return rows


class _Grid(Dataset):
    """Shared reading code: one grid CSV, slides opened lazily (one handle per worker, one tile cache per worker)."""

    def __init__(self, grid, mpp=0.97, folds=None, root="data/processed", splits="data/splits.csv", augment=False):
        self.root = PROJECT_ROOT / root
        self.augment = augment  # training only; explanations are scored on un-augmented tiles
        self.factor = max(1, round(mpp / LEVEL0_MPP))  # level-0 pixels per output pixel
        cells = pd.read_csv(PROJECT_ROOT / grid, dtype={"image_id": str, "label": str})
        self.splits = pd.read_csv(PROJECT_ROOT / splits, dtype={"image_id": str}).set_index("image_id")
        if folds is not None:
            cells = cells[cells.image_id.map(self.splits.fold).isin(folds)]
        self.cells = cells.reset_index(drop=True)
        self._slides, self._cache = {}, None

    def _open(self, image_id, mask=False):
        key = (image_id, mask)
        if key not in self._slides:
            name = f"masks/{image_id}_mask.tiff" if mask else f"images/{image_id}.tiff"
            self._cache = self._cache or openslide.OpenSlideCache(SLIDE_CACHE)  # made here: workers can't receive one
            self._slides[key] = openslide.OpenSlide(self.root / name)
            self._slides[key].set_cache(self._cache)
        return self._slides[key]

    def read(self, cell) -> torch.Tensor:
        """RGB [3, H, W] in [0, 1]; H = size0 / factor, averaged over factor x factor pixels."""
        region = self._open(cell.image_id).read_region((int(cell.x), int(cell.y)), 0, (int(cell.size0),) * 2)
        rgb = np.asarray(region.convert("RGB"), dtype=np.float32) / 255
        n, f = int(cell.size0) // self.factor, self.factor
        rgb = rgb.reshape(n, f, n, f, 3).mean(axis=(1, 3))
        return torch.from_numpy(rgb).permute(2, 0, 1)

    def read_mask(self, cell) -> torch.Tensor:
        """Mask labels [H, W] (0-5), reduced by majority vote over factor x factor pixels."""
        region = self._open(cell.image_id, mask=True).read_region((int(cell.x), int(cell.y)), 0, (int(cell.size0),) * 2)
        labels = np.asarray(region)[..., 0]
        n, f = int(cell.size0) // self.factor, self.factor
        votes = np.stack([(labels == k).reshape(n, f, n, f).sum(axis=(1, 3)) for k in range(6)])
        return torch.from_numpy(votes.argmax(0))


class Tiles(_Grid):
    """Labelled tiles: (image [3, H, W], class 0-3 = benign/G3/G4/G5, mask [H, W])."""

    def __init__(self, grid, mpp=0.97, folds=None, **kwargs):
        super().__init__(grid, mpp, folds, **kwargs)
        self.cells = self.cells[self.cells.label.notna()].reset_index(drop=True)

    def __len__(self):
        return len(self.cells)

    def __getitem__(self, i):
        cell = self.cells.iloc[i]
        image, mask = self.read(cell), self.read_mask(cell)
        if self.augment:
            image, mask = augment(image, mask)
        return image, LABELS[cell.label], mask


def balanced_sampler(tiles: Tiles, num_samples: int) -> WeightedRandomSampler:
    """Draws `num_samples` tiles with equal probability per class (benign tiles outnumber the rest)."""
    labels = torch.tensor(tiles.cells.label.map(LABELS).values)
    return WeightedRandomSampler(1.0 / torch.bincount(labels).float()[labels], num_samples)


class SlideBags(_Grid):
    """All tissue tiles of a slide: (tiles [N, 3, H, W], ISUP grade 0-5).

    `max_tiles` draws a random subset per call (for training).
    """

    def __init__(self, grid, mpp=0.97, folds=None, max_tiles=None, **kwargs):
        super().__init__(grid, mpp, folds, **kwargs)
        self.max_tiles = max_tiles
        self.slides = list(self.cells.groupby("image_id").indices.items())

    def __len__(self):
        return len(self.slides)

    def __getitem__(self, i):
        image_id, rows = self.slides[i]
        if self.max_tiles is not None and len(rows) > self.max_tiles:
            rows = rows[torch.randperm(len(rows))[:self.max_tiles].numpy()]
        tiles = [self.read(self.cells.iloc[r]) for r in rows]
        if self.augment:
            tiles = [augment(tile) for tile in tiles]
        return torch.stack(tiles), int(self.splits.isup_grade[image_id])
