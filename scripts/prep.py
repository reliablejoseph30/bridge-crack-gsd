"""Shared data preparation for the COMP11131 bridge-crack group project.

Everyone imports this file so images and masks are loaded identically:
- splits come from processed/splits_uavcrackx.csv (split by parent DJI photo, seed 42)
- images are scaled to 0-1; masks are 0 (background) / 1 (crack)
- tiles are padded 378 -> 384 rows (U-Net needs multiples of 32); no resizing, so the GSD is unchanged
"""
import os
import numpy as np
import pandas as pd
from PIL import Image

PAD_H = 384          # padded height (multiple of 32)
ORIG_H = 378         # true tile height
GSD_MM = {4: 6.01, 8: 3.00, 16: 1.50}   # mm per pixel at 50 m (Shan et al., 2024; verified by lane markings)


def load_split(processed_dir, split=None, zoom=None):
    """Return the split table, optionally filtered to one split ('train'/'val'/'test') and/or zoom (4/8/16)."""
    df = pd.read_csv(os.path.join(processed_dir, "splits_uavcrackx.csv"))
    if split is not None:
        df = df[df.split == split]
    if zoom is not None:
        df = df[df.zoom == zoom]
    return df.reset_index(drop=True)


def load_pair(raw_dir, row, pad=True):
    """Load one image (float32, 0-1, H x W x 3) and its mask (uint8, 0/1, H x W)."""
    img = np.asarray(Image.open(os.path.join(raw_dir, row["image"])).convert("RGB"), dtype=np.float32) / 255.0
    mask = (np.asarray(Image.open(os.path.join(raw_dir, row["mask"]))) > 0).astype(np.uint8)
    if pad:
        extra = PAD_H - img.shape[0]
        img = np.pad(img, ((0, extra), (0, 0), (0, 0)), mode="reflect")    # mirror edge pixels
        mask = np.pad(mask, ((0, extra), (0, 0)), mode="constant")         # padded rows = no crack
    return img, mask


def unpad(array):
    """Remove the padded rows before evaluation, so they never count in the metrics."""
    return array[:ORIG_H]
