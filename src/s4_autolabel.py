"""Stage 4a - auto-label garment/fabric polygons (SAM 2, prompted with the rembg box) -> COCO JSON.

    python -m src.s4_autolabel                    # SAM 2 (GPU recommended)
    python -m src.s4_autolabel --backend rembg    # no SAM: polygons straight from the stage-3 mask

Class of each image = seed label / query class (weak). CLIP's zero-shot guess is only used to FLAG likely
label mistakes (class_conflict) so reviewers look at those first.
Output: data/interim/autolabel/coco_auto.json  (+ review columns in the manifest)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from .common import (ROOT, P, load_clean, load_config, load_manifest, log, mask_to_polygons, polygon_area,
                     polygons_bbox, save_manifest, setup_logging)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter, union = np.logical_and(a, b).sum(), np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


class Sam2:
    def __init__(self, model_id: str, device: str | None = None):
        import torch
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pred = SAM2ImagePredictor.from_pretrained(model_id, device=self.device)

    def segment(self, rgb: np.ndarray, box_xyxy):
        torch = self.torch
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if self.device == "cuda" else torch.inference_mode()
        with torch.inference_mode(), ctx:
            self.pred.set_image(rgb)
            masks, scores, _ = self.pred.predict(box=np.array(box_xyxy, dtype=np.float32)[None],
                                                 multimask_output=False)
        return masks[0].astype(bool), float(scores[0])


def coco_skeleton(classes):
    return {"info": {"description": "fabric/garment dataset - auto labels"},
            "licenses": [], "images": [], "annotations": [],
            "categories": [{"id": i + 1, "name": c, "supercategory": "fabric"} for i, c in enumerate(classes)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--backend", choices=["sam2", "rembg"], default="sam2")
    ap.add_argument("--device")
    a = ap.parse_args()
    setup_logging()
    cfg = load_config(a.config)
    ac, classes = cfg["autolabel"], cfg["classes"]
    cat_id = {c: i + 1 for i, c in enumerate(classes)}

    df = load_manifest(cfg)
    todo = df[(df["status"] == "active") & df["norm_path"].notna()].copy()
    log.info("images to auto-label: %d (backend=%s)", len(todo), a.backend)
    sam = Sam2(ac["sam2_model"], a.device) if a.backend == "sam2" and len(todo) else None

    coco = coco_skeleton(classes)
    ann_id, rows = 1, {}
    for img_id, r in enumerate(tqdm(list(todo.itertuples()), desc="auto-label"), start=1):
        label = r.query_class
        if label not in cat_id:
            log.warning("%s: class %r not in config.classes - skipped", r.image_id, label)
            continue
        base_mask = np.array(Image.open(ROOT / r.mask_path)) > 0
        if sam is not None:
            rgb = np.array(load_clean(ROOT / r.norm_path))
            box = [r.bbox_x, r.bbox_y, r.bbox_x + r.bbox_w, r.bbox_y + r.bbox_h]
            mask, score = sam.segment(rgb, box)
        else:
            mask, score = base_mask, float("nan")
        polys = mask_to_polygons(mask, ac["approx_epsilon"], ac["min_part_area_frac"])
        if not polys:
            rows[r.image_id] = dict(auto_score=score, auto_iou=0.0, review_priority="high", class_conflict=False)
            continue
        m_iou = iou(mask, base_mask)
        conflict = bool(r.clip_class is not None and r.clip_class == r.clip_class and r.clip_class != label
                        and (r.clip_class_prob or 0) > 0.6)
        low = (score == score and score < ac["min_sam_score"]) or m_iou < ac["min_iou_with_rembg"]
        rows[r.image_id] = dict(auto_score=score, auto_iou=m_iou,
                                review_priority="high" if (low or conflict) else "normal", class_conflict=conflict)

        coco["images"].append(dict(id=img_id, image_id=r.image_id, file_name=r.norm_path.split("/")[-1],
                                   width=cfg["preprocess"]["target_size"], height=cfg["preprocess"]["target_size"]))
        for poly in polys:
            coco["annotations"].append(dict(id=ann_id, image_id=img_id, category_id=cat_id[label],
                                            segmentation=[poly], bbox=polygons_bbox([poly]),
                                            area=polygon_area(poly), iscrowd=0,
                                            attributes={"source": f"auto:{a.backend}", "review_status": "pending"}))
            ann_id += 1

    out = P(cfg, "interim_dir") / "autolabel"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "coco_auto.json", "w") as f:
        json.dump(coco, f)
    for c in ["auto_score", "auto_iou", "review_priority", "class_conflict"]:
        if c not in df.columns:
            df[c] = None
    for k, v in rows.items():
        df.loc[df["image_id"] == k, list(v)] = list(v.values())
    save_manifest(df, cfg)
    log.info("wrote %s | %d images, %d polygons | high-priority review: %d", out / "coco_auto.json",
             len(coco["images"]), len(coco["annotations"]),
             sum(v["review_priority"] == "high" for v in rows.values()))


if __name__ == "__main__":
    main()
