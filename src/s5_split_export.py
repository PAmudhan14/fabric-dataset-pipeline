"""Stage 5 - 70/15/15 split (stratified by class, grouped by pHash cluster) + COCO / YOLO-seg export.

    python -m src.s5_split_export                       # human-approved labels only (the real deliverable)
    python -m src.s5_split_export --allow-unreviewed    # smoke test with the auto labels (NOT a release)

Output (data/final/):
    images/{train,val,test}/<image_id>.jpg
    labels/{train,val,test}/<image_id>.txt          YOLO-seg:  <class_id> x1 y1 x2 y2 ...  (normalised 0-1)
    annotations/instances_{train,val,test}.json     COCO instance segmentation
    data.yaml                                       Ultralytics dataset file
    manifest.parquet / manifest.csv                 one row per exported image incl. split, provenance, letterbox params
    split_report.csv                                images per class per split
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import defaultdict

import numpy as np
import pandas as pd
import yaml

from .common import ROOT, P, load_config, load_manifest, log, setup_logging


def group_stratified_split(groups: pd.Series, labels: pd.Series, ratios: dict, seed: int) -> pd.Series:
    """Assign every GROUP to one split so that per-class image counts follow `ratios` as closely as possible.

    Greedy: process groups rarest-class-first (then biggest first); put each into the split whose
    per-class target is currently the most under-filled. Deterministic for a given seed.
    Returns a Series (index = original index) with split names.
    """
    rng = np.random.default_rng(seed)
    splits = list(ratios)
    classes = sorted(labels.unique())
    cidx = {c: i for i, c in enumerate(classes)}
    df = pd.DataFrame({"g": groups.values, "c": labels.map(cidx).values}, index=groups.index)

    total = np.bincount(df["c"], minlength=len(classes)).astype(float)
    target = np.array([[ratios[s] * t for t in total] for s in splits])          # (S, C)
    current = np.zeros_like(target)
    n_total, n_cur = len(df), np.zeros(len(splits))

    gc = {g: np.bincount(sub["c"], minlength=len(classes)).astype(float) for g, sub in df.groupby("g")}
    order = sorted(gc, key=lambda g: (min(total[c] for c in np.nonzero(gc[g])[0]), -gc[g].sum(), rng.random()))

    assign = {}
    for g in order:
        v = gc[g]
        # how much of the remaining class-quota would this group fill in each split?
        need = (target - current) / np.maximum(target, 1.0)                       # (S, C), >0 = under-filled
        score = (need * v).sum(1) / v.sum()
        score += 0.25 * (np.array([ratios[s] for s in splits]) * n_total - n_cur) / n_total   # keep sizes on target
        s = int(np.argmax(score + rng.random(len(splits)) * 1e-9))
        assign[g] = splits[s]
        current[s] += v
        n_cur[s] += v.sum()
    return df["g"].map(assign)


def link_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--allow-unreviewed", action="store_true")
    a = ap.parse_args()
    setup_logging()
    cfg = load_config(a.config)
    classes, size = cfg["classes"], cfg["preprocess"]["target_size"]
    ratios, seed = cfg["split"]["ratios"], cfg["split"]["seed"]
    assert abs(sum(ratios.values()) - 1) < 1e-6

    ann_path = P(cfg, "interim_dir") / ("autolabel/coco_auto.json" if a.allow_unreviewed else "annotations/coco_approved.json")
    coco = json.load(open(ann_path))
    log.info("annotations: %s%s", ann_path.relative_to(ROOT), "  [UNREVIEWED - smoke test only]" if a.allow_unreviewed else "")
    df = load_manifest(cfg)
    df = df[(df["status"] == "active") & df["image_id"].isin({im["image_id"] for im in coco["images"]})].copy()

    # primary class per image = class of its largest polygon
    img_by_id = {im["id"]: im for im in coco["images"]}
    anns_by_img = defaultdict(list)
    for an in coco["annotations"]:
        anns_by_img[an["image_id"]].append(an)
    primary = {}
    for iid, im in img_by_id.items():
        if anns_by_img[iid]:
            primary[im["image_id"]] = max(anns_by_img[iid], key=lambda x: x["area"])["category_id"]
    df = df[df["image_id"].isin(primary)].copy()
    df["class_id"] = df["image_id"].map(primary) - 1
    df["class_name"] = df["class_id"].map(dict(enumerate(classes)))
    df["phash_group"] = df["phash_group"].astype(int)

    df["split"] = group_stratified_split(df["phash_group"], df["class_name"], ratios, seed)

    # leakage check
    leak = df.groupby("phash_group")["split"].nunique()
    assert (leak == 1).all(), "a pHash group ended up in more than one split"

    out = P(cfg, "final_dir")
    if out.exists():
        shutil.rmtree(out)
    coco_img_by_imageid = {im["image_id"]: im for im in coco["images"]}
    split_coco = {s: {**{k: coco[k] for k in ("info", "licenses", "categories")}, "images": [], "annotations": []}
                  for s in ratios}
    new_img_id, new_ann_id = defaultdict(int), defaultdict(int)
    ext = cfg["preprocess"]["image_format"]
    for r in df.itertuples():
        s, im = r.split, coco_img_by_imageid[r.image_id]
        link_or_copy(ROOT / r.norm_path, out / "images" / s / f"{r.image_id}.{ext}")
        new_img_id[s] += 1
        split_coco[s]["images"].append({**im, "id": new_img_id[s], "file_name": f"{r.image_id}.{ext}"})
        lines = []
        for an in anns_by_img[im["id"]]:
            new_ann_id[s] += 1
            split_coco[s]["annotations"].append({**an, "id": new_ann_id[s], "image_id": new_img_id[s]})
            for poly in an["segmentation"]:
                pts = np.clip(np.asarray(poly, dtype=float).reshape(-1, 2) / size, 0, 1)
                lines.append(f"{an['category_id'] - 1} " + " ".join(f"{v:.6f}" for v in pts.flatten()))
        lab = out / "labels" / s / f"{r.image_id}.txt"
        lab.parent.mkdir(parents=True, exist_ok=True)
        lab.write_text("\n".join(lines) + "\n")

    (out / "annotations").mkdir(parents=True, exist_ok=True)
    for s, c in split_coco.items():
        json.dump(c, open(out / "annotations" / f"instances_{s}.json", "w"))
    yaml.safe_dump({"path": str(out.relative_to(ROOT)), "train": "images/train", "val": "images/val",
                    "test": "images/test", "names": dict(enumerate(classes))}, open(out / "data.yaml", "w"), sort_keys=False)

    keep_cols = [c for c in df.columns if c not in ("phash_group",)] + ["phash_group"]
    final = df[keep_cols].reset_index(drop=True)
    final.to_parquet(out / "manifest.parquet", index=False)
    final.to_csv(out / "manifest.csv", index=False)
    rep = pd.crosstab(final["class_name"], final["split"]).reindex(columns=list(ratios), fill_value=0)
    rep["total"] = rep.sum(axis=1)
    rep.to_csv(out / "split_report.csv")
    log.info("exported %d images to %s\n%s\nsplit sizes: %s", len(final), out.relative_to(ROOT), rep.to_string(),
             (final["split"].value_counts(normalize=True).round(3)).to_dict())
    thin = rep[(rep[list(ratios)] == 0).any(axis=1)]
    if len(thin):
        log.warning("classes missing from at least one split (too few groups): %s", ", ".join(thin.index))


if __name__ == "__main__":
    main()
