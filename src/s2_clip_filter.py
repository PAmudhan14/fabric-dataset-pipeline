"""Stage 2d - relevance filter with CLIP zero-shot prompts (open_clip).

Keeps clean flat-lay garment / fabric photos; drops worn, hanger, cluttered/collage and watermarked ones.
Scores are stored in the manifest so you can re-threshold without re-running the model:

    python -m src.s2_clip_filter                   # score + apply thresholds from config.yaml
    python -m src.s2_clip_filter --rethreshold     # only re-apply thresholds (fast)
    python -m src.s2_clip_filter --contact-sheet 48    # JPEG grid of the most borderline images to tune thresholds

Also writes clip_class / clip_class_prob: a zero-shot class guess used later when an image has no label.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm

from .common import ROOT, P, load_clean, load_config, load_manifest, log, save_manifest, setup_logging

PRETTY = {
    "tshirt": "t-shirt", "longsleeve": "long sleeve shirt", "polo": "polo shirt", "top": "top",
    "kerchief_square": "square kerchief", "panel_round": "round fabric panel",
    "panel_pattern_piece": "cut fabric pattern piece", "fabric_swatch": "fabric swatch",
    "bodysuit": "bodysuit", "undershirt": "undershirt",
}
GROUPS = ["good", "worn", "hanger", "clutter", "watermark"]


def score(cfg: dict, df: pd.DataFrame, device: str | None = None) -> pd.DataFrame:
    import open_clip
    import torch

    cc = cfg["clip"]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, _, preprocess = open_clip.create_model_and_transforms(cc["model"], pretrained=cc["pretrained"])
    model = model.to(device).eval()
    tok = open_clip.get_tokenizer(cc["model"])

    # text side: group prompts + class prompts, encoded once
    prompts, owner = [], []
    for g in GROUPS:
        for p in cc["prompts"][g]:
            prompts.append(p)
            owner.append(g)
    owner = np.array(owner)
    classes = cfg["classes"]
    cls_prompts = [f"a flat lay photo of a {PRETTY.get(c, c.replace('_', ' '))}" for c in classes]

    @torch.no_grad()
    def enc_text(txts):
        f = model.encode_text(tok(txts).to(device))
        return f / f.norm(dim=-1, keepdim=True)

    tf_groups, tf_classes = enc_text(prompts), enc_text(cls_prompts)
    scale = model.logit_scale.exp().item()

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(df)

        def __getitem__(self, i):
            try:
                return preprocess(load_clean(ROOT / df.iloc[i]["raw_path"])), i
            except Exception:
                return torch.zeros(3, 224, 224), -1        # stage 2a already removed unreadable files

    dl = torch.utils.data.DataLoader(DS(), batch_size=cc["batch_size"], num_workers=4)
    out = {g: np.zeros(len(df)) for g in GROUPS}
    cls_idx, cls_p = np.zeros(len(df), dtype=int), np.zeros(len(df))
    with torch.no_grad():
        for x, idx in tqdm(dl, desc="CLIP"):
            f = model.encode_image(x.to(device))
            f = f / f.norm(dim=-1, keepdim=True)
            pg = (scale * f @ tf_groups.T).softmax(-1).cpu().numpy()
            pc = (scale * f @ tf_classes.T).softmax(-1).cpu().numpy()
            for j, i in enumerate(idx.numpy()):
                if i < 0:
                    continue
                for g in GROUPS:
                    out[g][i] = pg[j][owner == g].sum()
                cls_idx[i], cls_p[i] = pc[j].argmax(), pc[j].max()
    res = pd.DataFrame({f"clip_{g}": v for g, v in out.items()}, index=df.index)
    res["clip_class"] = [classes[i] for i in cls_idx]
    res["clip_class_prob"] = cls_p
    return res


def apply_thresholds(df: pd.DataFrame, cfg: dict) -> None:
    cc = cfg["clip"]
    keep = (df["clip_good"] >= cc["keep_threshold"]) & (df["clip_watermark"] < cc["watermark_max"])
    df["clip_keep"] = keep.where(df["clip_good"].notna())
    # un-drop rows previously dropped by CLIP (so thresholds can be loosened), then re-drop
    prev = df["drop_reason"].isin(["clip_not_flatlay", "clip_watermark"])
    df.loc[prev, ["status", "drop_reason"]] = ["active", None]
    cand = df["clip_good"].notna() & (df["status"] == "active")
    wm = cand & (df["clip_watermark"] >= cc["watermark_max"])
    nf = cand & ~keep & ~wm
    df.loc[wm, ["status", "drop_reason"]] = ["dropped", "clip_watermark"]
    df.loc[nf, ["status", "drop_reason"]] = ["dropped", "clip_not_flatlay"]
    log.info("CLIP kept %d, dropped %d not-flat-lay, %d watermark", (cand & keep).sum(), nf.sum(), wm.sum())


def contact_sheet(df: pd.DataFrame, cfg: dict, n: int) -> None:
    thr = cfg["clip"]["keep_threshold"]
    d = df[df["clip_good"].notna() & (df["drop_reason"] != "unreadable")].copy()
    d["gap"] = (d["clip_good"] - thr).abs()
    d = d.nsmallest(n, "gap")
    cols, T = 6, 200
    rows = int(np.ceil(len(d) / cols))
    sheet = Image.new("RGB", (cols * T, rows * (T + 18)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, r in enumerate(d.itertuples()):
        im = load_clean(ROOT / r.raw_path)
        im.thumbnail((T, T))
        x, y = (k % cols) * T, (k // cols) * (T + 18)
        sheet.paste(im, (x, y))
        draw.text((x + 2, y + T + 2), f"good={r.clip_good:.2f} wm={r.clip_watermark:.2f}", fill="black")
    out = P(cfg, "interim_dir") / "contact_sheets"
    out.mkdir(parents=True, exist_ok=True)
    sheet.save(out / "clip_borderline.jpg", quality=90)
    log.info("wrote %s", out / "clip_borderline.jpg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--rethreshold", action="store_true")
    ap.add_argument("--contact-sheet", type=int, default=0)
    ap.add_argument("--device")
    a = ap.parse_args()
    setup_logging()
    cfg = load_config(a.config)
    df = load_manifest(cfg)

    if "clip_good" not in df.columns:
        for c in ["clip_good", "clip_worn", "clip_hanger", "clip_clutter", "clip_watermark", "clip_class_prob"]:
            df[c] = np.nan
        df["clip_class"], df["clip_keep"] = None, None
    if not a.rethreshold:
        todo = df[(df["status"] == "active") & df["clip_good"].isna()]
        if len(todo):
            res = score(cfg, todo, a.device)
            for c in res.columns:
                df.loc[todo.index, c] = res[c].values
    apply_thresholds(df, cfg)
    save_manifest(df, cfg)
    if a.contact_sheet:
        contact_sheet(df, cfg, a.contact_sheet)


if __name__ == "__main__":
    main()
