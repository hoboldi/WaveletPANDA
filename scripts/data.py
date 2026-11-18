"""Data preparation, one step at a time (each step was its own script until 2026-11-16; code unchanged).

uv run python scripts/data.py download         # PANDA from Kaggle (see download())
uv run python scripts/data.py filter           # data/processed: the cleaned Radboud slides and masks
uv run python scripts/data.py split            # data/splits.csv: 5 folds, stratified by ISUP grade
uv run python scripts/data.py tile [256 ...]   # data/tiles/grid256.csv, grid512.csv, grid1024.csv (default all three)
"""
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.tiles import grid_rows

Image.MAX_IMAGE_PIXELS = None  # whole-slide masks are bigger than PIL's safety limit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
N_FOLDS = 5


def download():
    """To use this, accept the competition rules and use the Kaggle API.
    See https://www.kaggle.com/docs/api#auth and https://www.kaggle.com/c/prostate-cancer-grade-assessment/

    Set the path with: KAGGLEHUB_CACHE=path uv run python scripts/data.py download
    """
    import kagglehub

    path = kagglehub.competition_download('prostate-cancer-grade-assessment')
    print("Path to competition files:", path)


def mask_gleason_score(mask_path):
    """Gleason score from the mask: the largest pattern plus the second largest
    if it covers more than 5% of the tumour, otherwise the largest twice."""
    mask = Image.open(mask_path)
    mask.seek(1)  # level 1 (4x smaller) keeps the exact labels
    labels = np.asarray(mask)[..., 0]  # the label is stored in the red channel
    areas = np.bincount(labels.ravel(), minlength=6)[3:6]  # Gleason 3, 4, 5
    patterns = sorted(((area, grade) for grade, area in zip((3, 4, 5), areas) if area > 0), reverse=True)
    if not patterns:
        return "negative"
    primary = patterns[0][1]
    if len(patterns) > 1 and patterns[1][0] > 0.05 * areas.sum():
        return f"{primary}+{patterns[1][1]}"
    return f"{primary}+{primary}"


def filter_slides():
    """Filter out the wrong WSIs. Based on Kabir et al. (https://doi.org/10.1007/s10278-025-01429-2)."""
    # Cleaning 1: keep only the Radboud slides from the clean file list
    image_list = pd.read_csv(PROJECT_ROOT / "data/clean_file_list.csv")
    image_list = image_list[image_list['data_provider'] == "radboud"]

    # Cleaning 2: drop the slides listed as suspicious
    suspicious_list = pd.read_csv(PROJECT_ROOT / "data/PANDA_Suspicious_Slides.csv")
    image_list = image_list[~image_list['image_id'].isin(suspicious_list['image_id'])]

    image_dir = Path(PROJECT_ROOT / "data/raw/images")
    mask_dir = Path(PROJECT_ROOT / "data/raw/masks")

    image_dst = Path(PROJECT_ROOT / "data/processed/images")
    mask_dst = Path(PROJECT_ROOT / "data/processed/masks")

    image_dst.mkdir(exist_ok=True)
    mask_dst.mkdir(exist_ok=True)

    for image in image_list['image_id']:
        src = Path(image_dir / (image + ".tiff"))
        dst = Path(image_dst / (image + ".tiff"))

        if not dst.exists():
            shutil.copy2(src, dst)

    for mask in image_list['image_id']:
        src = Path(mask_dir / (mask + "_mask.tiff"))
        dst = Path(mask_dst / (mask + "_mask.tiff"))

        if not dst.exists():
            shutil.copy2(src, dst)

    # Cleaning 3: drop the slides whose mask disagrees with their Gleason score
    mask_paths = [mask_dst / (image + "_mask.tiff") for image in image_list['image_id']]
    with ThreadPoolExecutor(8) as pool:
        image_list['mask_gleason_score'] = list(pool.map(mask_gleason_score, mask_paths))
    mismatch = image_list[image_list['mask_gleason_score'] != image_list['gleason_score']]
    mismatch[['image_id', 'isup_grade', 'gleason_score', 'mask_gleason_score']].to_csv(
        PROJECT_ROOT / "data/mask_mismatch_slides.csv", index=False)

    for image in mismatch['image_id']:
        Path(image_dst / (image + ".tiff")).unlink(missing_ok=True)
        Path(mask_dst / (image + "_mask.tiff")).unlink(missing_ok=True)

    print(f"Kept {len(image_list) - len(mismatch)} slides, removed {len(mismatch)} "
          f"(listed in data/mask_mismatch_slides.csv)")


def split():
    """Fixed 5-fold split of the processed slides, stratified by ISUP grade.

    PANDA has no patient IDs, so biopsies of one patient can end up in different
    folds; keeping the split fixed gives every model the same (small) optimism.
    Writes data/splits.csv (image_id, isup_grade, fold).
    """
    slides = pd.read_csv(PROJECT_ROOT / "data/raw/train.csv")
    kept = {p.stem for p in (PROJECT_ROOT / "data/processed/images").glob("*.tiff")}
    slides = slides[slides.image_id.isin(kept)][["image_id", "isup_grade"]].reset_index(drop=True)

    rng = np.random.default_rng(0)
    slides["fold"] = -1
    for _, group in slides.groupby("isup_grade"):
        order = rng.permutation(group.index)
        slides.loc[order, "fold"] = np.arange(len(order)) % N_FOLDS

    slides.to_csv(PROJECT_ROOT / "data/splits.csv", index=False)
    print(pd.crosstab(slides.isup_grade, slides.fold))


def tile(sizes):
    """Lay the shared tile grids over every processed slide.

    Writes one CSV per grid size (level-0 pixels) to data/tiles/: grid256.csv
    (124 µm cells), grid512.csv (249 µm) and grid1024.csv (498 µm). See docs/preprocessing_plan.md.
    """
    image_dir = PROJECT_ROOT / "data/processed/images"
    mask_dir = PROJECT_ROOT / "data/processed/masks"
    out_dir = PROJECT_ROOT / "data/tiles"
    out_dir.mkdir(exist_ok=True)

    images = sorted(image_dir.glob("*.tiff"))
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda p: grid_rows(p, mask_dir / f"{p.stem}_mask.tiff", sizes), images))

    for size in sizes:
        cells = pd.DataFrame([row for rows in results for row in rows[size]])
        cells.to_csv(out_dir / f"grid{size}.csv", index=False)
        per_slide = cells.groupby("image_id").size()
        print(f"grid{size}: {len(cells)} tiles from {per_slide.size} slides "
              f"(median {per_slide.median():.0f} per slide), labels: {cells.label.value_counts().to_dict()}")


STEPS = {"download": download, "filter": filter_slides, "split": split, "tile": tile}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in STEPS:
        sys.exit(__doc__)
    if sys.argv[1] == "tile":
        tile([int(s) for s in sys.argv[2:]] or [256, 512, 1024])
    else:
        STEPS[sys.argv[1]]()
