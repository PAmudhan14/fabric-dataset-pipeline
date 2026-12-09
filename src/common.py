"""Shared helpers: config, manifest I/O, hashing, safe image loading, letterbox, polygons."""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

log = logging.getLogger("fabric")


def setup_logging(level=logging.INFO):
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")


# --------------------------------------------------------------------------- config
def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def P(cfg: dict, key: str) -> Path:
    """Resolve a path from cfg['paths'] relative to the project root and create the folder."""
    p = ROOT / cfg["paths"][key]
    (p.parent if p.suffix else p).mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- hashing
def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# --------------------------------------------------------------------------- manifest
# One row per raw image. Every stage reads this file, adds/updates columns, writes it back.
BASE_COLS = [
    "image_id", "source", "source_url", "page_url", "license", "author", "query", "query_class",
    "orig_label", "raw_path", "sha256", "bytes",
]


def load_manifest(cfg: dict) -> pd.DataFrame:
    p = P(cfg, "manifest")
    if p.exists():
        return pd.read_parquet(p)
    return pd.DataFrame(columns=BASE_COLS)


def save_manifest(df: pd.DataFrame, cfg: dict, csv_copy: bool = True) -> None:
    p = P(cfg, "manifest")
    tmp = p.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, p)  # atomic: a crash never leaves a half-written manifest
    if csv_copy:
        df.to_csv(p.with_suffix(".csv"), index=False)


def append_rows(cfg: dict, rows: list[dict]) -> int:
    """Add new raw images to the manifest; skip image_ids already present. Returns rows added."""
    if not rows:
        return 0
    df = load_manifest(cfg)
    new = pd.DataFrame(rows).drop_duplicates("image_id")
    new = new[~new["image_id"].isin(df["image_id"])]
    if new.empty:
        return 0
    df = pd.concat([df, new], ignore_index=True) if len(df) else new.reset_index(drop=True)
    save_manifest(df, cfg)
    return len(new)


def set_cols(df: pd.DataFrame, ids: pd.Series | list, **cols) -> None:
    """In-place update of columns for rows whose image_id is in ids (adds columns if needed)."""
    mask = df["image_id"].isin(set(ids))
    for k, v in cols.items():
        if k not in df.columns:
            df[k] = pd.Series([None] * len(df), dtype="object")
        df.loc[mask, k] = v


# --------------------------------------------------------------------------- images
def load_clean(path: str | Path) -> Image.Image:
    """Open an image the way every later stage should see it: verified, EXIF-rotated, RGB."""
    with Image.open(path) as im:
        im.load()                          # forces full decode -> raises on truncated files
        im = ImageOps.exif_transpose(im)   # fixes phone-camera rotation
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            bg = Image.new("RGB", im.size, (255, 255, 255))  # flatten transparency onto white
            im = im.convert("RGBA")
            bg.paste(im, mask=im.getchannel("A"))
            return bg
        return im.convert("RGB")


def letterbox(img: Image.Image, size: int, color=(114, 114, 114), resample=None):
    """Resize keeping aspect ratio, then pad to size x size.

    Returns (canvas, info) with info = scale_ratio, new_w, new_h, pad_left, pad_top.
    Mapping back to original pixel coords:  x_orig = (x_canvas - pad_left) / scale_ratio
    """
    w, h = img.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    if resample is None:
        resample = Image.LANCZOS if scale < 1 else Image.BICUBIC
    resized = img.resize((nw, nh), resample)
    mode = img.mode
    fill = color if mode == "RGB" else 0
    canvas = Image.new(mode, (size, size), fill)
    pad_left, pad_top = (size - nw) // 2, (size - nh) // 2
    canvas.paste(resized, (pad_left, pad_top))
    return canvas, dict(scale_ratio=scale, new_w=nw, new_h=nh, pad_left=pad_left, pad_top=pad_top)


# --------------------------------------------------------------------------- masks -> polygons
def mask_to_polygons(mask: np.ndarray, eps_frac: float = 0.002, min_part_frac: float = 0.01):
    """Binary mask (H,W) -> list of flat COCO polygons [x1,y1,x2,y2,...] (largest parts only)."""
    import cv2

    m = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    areas = [cv2.contourArea(c) for c in contours]
    amax = max(areas)
    polys = []
    for c, a in zip(contours, areas):
        if a < min_part_frac * amax or len(c) < 3:
            continue
        eps = eps_frac * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(approx) >= 3:
            polys.append(approx.astype(float).flatten().tolist())
    return polys


def polygon_area(poly: list[float]) -> float:
    xy = np.asarray(poly, dtype=float).reshape(-1, 2)
    x, y = xy[:, 0], xy[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def polygons_bbox(polys: list[list[float]]) -> list[float]:
    xy = np.concatenate([np.asarray(p, dtype=float).reshape(-1, 2) for p in polys])
    x0, y0 = xy.min(0)
    x1, y1 = xy.max(0)
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]
