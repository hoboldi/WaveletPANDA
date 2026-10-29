"""Lay the shared tile grids over every processed slide.

Writes one CSV per grid size (level-0 pixels) to data/tiles/, e.g. grid512.csv
(249 µm cells) and grid1024.csv (498 µm cells). See docs/preprocessing_plan.md.

uv run python scripts/tiling.py            # both grids
uv run python scripts/tiling.py 512        # one grid
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from src.data.tiles import grid_rows

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sizes = [int(s) for s in sys.argv[1:]] or [512, 1024]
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
