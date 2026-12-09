"""Stage 3 - foreground masks + letterbox to 1024 x 1024 (aspect ratio preserved, never stretched).

For every active image:
  * rembg foreground mask (cleaned: closed, small islands removed, holes filled)
  * letterbox image AND mask with the same scale/padding
  * log scale_ratio, new_w/new_h, pad_left/pad_top, fg_ratio, border_touch, bbox (canvas coords) in the manifest

Mapping a canvas point back to the raw photo:  x_raw = (x - pad_left) / scale_ratio ,  y_raw = (y - pad_top) / scale_ratio

    python -m src.s3_preprocess
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from .common import ROOT, P, load_clean, letterbox, load_config, load_manifest, log, save_manifest, setup_logging


def clean_mask(alpha: np.ndarray) -> np.ndarray:
    """Soft alpha (H,W uint8) -> clean binary 0/255 mask."""
    m = (alpha >= 128).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = [i + 1 for i, a in enumerate(areas) if a >= 0.05 * areas.max()]   # drop dust, keep real parts
        m = np.isin(lab, keep).astype(np.uint8)
    # fill interior holes (flood-fill the background from the corner, invert)
    h, w = m.shape
    ff = np.pad(m, 1).copy()
    cv2.floodFill(ff, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 2)
    holes = ff[1:-1, 1:-1] == 0
    m[holes] = 1
    return m * 255


def make_session(name: str):
    from rembg import new_session
    return new_session(name)


def rembg_alpha(img: Image.Image, session) -> np.ndarray:
    from rembg import remove
    return np.array(remove(img, session=session, only_mask=True).convert("L"))


def mask_stats(mask: np.ndarray) -> dict:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return dict(fg_ratio=0.0, border_touch=0.0, bbox_x=np.nan, bbox_y=np.nan, bbox_w=np.nan, bbox_h=np.nan)
    h, w = mask.shape
    edge = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]]) > 0
    return dict(fg_ratio=float((mask > 0).mean()), border_touch=float(edge.mean()),
                bbox_x=int(xs.min()), bbox_y=int(ys.min()),
                bbox_w=int(xs.max() - xs.min() + 1), bbox_h=int(ys.max() - ys.min() + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--keep-bad-fg", action="store_true", help="flag bad masks but do not drop them")
    a = ap.parse_args()
    setup_logging()
    cfg = load_config(a.config)
    pc = cfg["preprocess"]
    size, ext = pc["target_size"], pc["image_format"]
    out_img = P(cfg, "processed_dir") / "images"
    out_msk = P(cfg, "processed_dir") / "masks"
    out_img.mkdir(parents=True, exist_ok=True)
    out_msk.mkdir(parents=True, exist_ok=True)

    df = load_manifest(cfg)
    new_cols = ["scale_ratio", "new_w", "new_h", "pad_left", "pad_top", "fg_ratio", "border_touch",
                "bbox_x", "bbox_y", "bbox_w", "bbox_h"]
    for c in new_cols:
        if c not in df.columns:
            df[c] = np.nan
    for c in ["norm_path", "mask_path"]:
        if c not in df.columns:
            df[c] = None
    df["bg_ok"] = df["bg_ok"] if "bg_ok" in df.columns else pd.Series([pd.NA] * len(df), dtype="boolean")

    todo = df[(df["status"] == "active") & df["norm_path"].isna()]
    log.info("to preprocess: %d", len(todo))
    session = make_session(pc["rembg_model"]) if len(todo) else None

    for idx, r in tqdm(list(todo.iterrows()), desc="mask+letterbox"):
        try:
            img = load_clean(ROOT / r["raw_path"])
            canvas, info = letterbox(img, size, tuple(pc["pad_color"]))
            box = (info["pad_left"], info["pad_top"], info["pad_left"] + info["new_w"], info["pad_top"] + info["new_h"])
            alpha_small = rembg_alpha(canvas.crop(box), session)        # run on the content area only
            alpha = np.zeros((size, size), np.uint8)
            alpha[box[1]:box[3], box[0]:box[2]] = alpha_small
            mask = clean_mask(alpha)
            st = mask_stats(mask)
            ok = (pc["min_fg_ratio"] <= st["fg_ratio"] <= pc["max_fg_ratio"]) and st["border_touch"] <= pc["max_border_touch"]

            name = f"{r['image_id']}"
            img_path = out_img / f"{name}.{ext}"
            if ext == "jpg":
                canvas.save(img_path, quality=pc["jpg_quality"], subsampling=0)
            else:
                canvas.save(img_path)
            Image.fromarray(mask).save(out_msk / f"{name}.png")

            df.loc[idx, list(info) + list(st)] = list(info.values()) + list(st.values())
            df.loc[idx, ["norm_path", "mask_path", "bg_ok"]] = [str(img_path.relative_to(ROOT)),
                                                                str((out_msk / f"{name}.png").relative_to(ROOT)), ok]
        except Exception as e:                                           # noqa: BLE001
            log.warning("preprocess failed for %s: %s", r["image_id"], e)
            df.loc[idx, ["status", "drop_reason"]] = ["dropped", "preprocess_error"]

    if not a.keep_bad_fg:
        bad = (df["status"] == "active") & (df["bg_ok"] == False).fillna(False)  # noqa: E712
        df.loc[bad, ["status", "drop_reason"]] = ["dropped", "bad_foreground"]
        log.info("dropped for bad foreground mask: %d", bad.sum())
    save_manifest(df, cfg)
    log.info("active images after stage 3: %d", (df["status"] == "active").sum())


if __name__ == "__main__":
    main()
