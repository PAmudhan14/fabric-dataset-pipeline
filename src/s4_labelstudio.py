"""Stage 4b - human QA in Label Studio (pre-annotations in, approved COCO out).

    python -m src.s4_labelstudio config                 # writes labeling_config.xml (paste into LS project)
    python -m src.s4_labelstudio to-tasks               # coco_auto.json -> ls_tasks.json (import into LS)
    python -m src.s4_labelstudio from-export export.json   # LS JSON export -> coco_approved.json + manifest status

Run Label Studio with local file serving pointed at the project's data/ folder:
    export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
    export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=$(pwd)/data
    label-studio start
  -> Project > Settings > Cloud Storage > Add Source Storage > "Local files",
     Absolute local path = <repo>/data/processed/images   (leave "Import method" off - we import tasks ourselves)

Reviewer workflow per task: fix polygon edges / class, then choose review = approved (or rejected) and Submit.
Tasks with review_priority=high (low SAM score, low mask agreement, CLIP class conflict) come first.
"""
from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

import pandas as pd

from .common import ROOT, P, load_config, load_manifest, log, polygon_area, polygons_bbox, save_manifest, setup_logging


def labeling_config(classes) -> str:
    labels = "\n".join(f'    <Label value="{c}"/>' for c in classes)
    return f"""<View>
  <Header value="$image_id  |  priority: $review_priority  |  clip guess: $clip_class"/>
  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="false"/>
  <PolygonLabels name="label" toName="image" strokeWidth="2" pointSize="small" opacity="0.3">
{labels}
  </PolygonLabels>
  <Choices name="review" toName="image" choice="single" showInline="true">
    <Choice value="approved"/>
    <Choice value="rejected"/>
  </Choices>
</View>
"""


def to_tasks(cfg: dict) -> None:
    classes = cfg["classes"]
    rel = Path(cfg["paths"]["processed_dir"]).relative_to(cfg["paths"]["data_dir"]).as_posix()   # relative to LS document root
    coco = json.load(open(P(cfg, "interim_dir") / "autolabel" / "coco_auto.json"))
    cat = {c["id"]: c["name"] for c in coco["categories"]}
    man = load_manifest(cfg).set_index("image_id")
    anns: dict[int, list] = {}
    for an in coco["annotations"]:
        anns.setdefault(an["image_id"], []).append(an)

    tasks = []
    for im in coco["images"]:
        W, H = im["width"], im["height"]
        m = man.loc[im["image_id"]]
        result = []
        for an in anns.get(im["id"], []):
            pts = [[x / W * 100, y / H * 100] for x, y in zip(an["segmentation"][0][0::2], an["segmentation"][0][1::2])]
            result.append({"id": uuid.uuid4().hex[:10], "type": "polygonlabels", "from_name": "label",
                           "to_name": "image", "original_width": W, "original_height": H, "image_rotation": 0,
                           "value": {"points": pts, "closed": True, "polygonlabels": [cat[an["category_id"]]]}})
        tasks.append({
            "data": {"image": f"/data/local-files/?d={rel}/images/{im['file_name']}", "image_id": im["image_id"],
                     "review_priority": m["review_priority"], "clip_class": str(m.get("clip_class"))},
            "predictions": [{"model_version": "sam2-auto", "score": float(m["auto_score"]) if pd.notna(m["auto_score"]) else 0.0,
                             "result": result}],
        })
    tasks.sort(key=lambda t: t["data"]["review_priority"] != "high")   # high-priority first
    out = P(cfg, "interim_dir") / "autolabel"
    (out / "labeling_config.xml").write_text(labeling_config(classes))
    json.dump(tasks, open(out / "ls_tasks.json", "w"))
    log.info("wrote %d tasks -> %s (+ labeling_config.xml)", len(tasks), out / "ls_tasks.json")


def from_export(cfg: dict, export_path: str, accept_all: bool) -> None:
    classes = cfg["classes"]
    cat_id = {c: i + 1 for i, c in enumerate(classes)}
    size = cfg["preprocess"]["target_size"]
    tasks = json.load(open(export_path))

    coco = {"info": {"description": "fabric/garment dataset - human reviewed"}, "licenses": [], "images": [],
            "annotations": [], "categories": [{"id": i + 1, "name": c, "supercategory": "fabric"}
                                              for i, c in enumerate(classes)]}
    status, ann_id, img_id = {}, 1, 1
    for t in tasks:
        iid = t["data"]["image_id"]
        anns = [a for a in t.get("annotations", []) if not a.get("was_cancelled")]
        if not anns:
            status[iid] = "not_reviewed"
            continue
        a = anns[-1]                                           # latest submission wins
        choice = next((r["value"]["choices"][0] for r in a["result"] if r["type"] == "choices"), None)
        approved = choice == "approved" or (accept_all and choice is None)
        status[iid] = "approved" if approved else "rejected"
        if not approved:
            continue
        coco["images"].append(dict(id=img_id, image_id=iid, file_name=t["data"]["image"].rsplit("/", 1)[-1],
                                   width=size, height=size))
        for r in a["result"]:
            if r["type"] != "polygonlabels":
                continue
            W, H = r.get("original_width", size), r.get("original_height", size)
            label = r["value"]["polygonlabels"][0]
            if label not in cat_id:
                raise ValueError(f"unknown class {label!r} in {iid}")
            flat = [v for x, y in r["value"]["points"] for v in (x / 100 * W, y / 100 * H)]
            coco["annotations"].append(dict(id=ann_id, image_id=img_id, category_id=cat_id[label],
                                            segmentation=[flat], bbox=polygons_bbox([flat]), area=polygon_area(flat),
                                            iscrowd=0, attributes={"source": "human_reviewed", "review_status": "approved"}))
            ann_id += 1
        img_id += 1

    out = P(cfg, "interim_dir") / "annotations"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(coco, open(out / "coco_approved.json", "w"))
    df = load_manifest(cfg)
    df["review_status"] = df["image_id"].map(status).fillna("not_reviewed")
    save_manifest(df, cfg)
    log.info("approved images: %d (%d polygons) | rejected: %d | not reviewed: %d",
             len(coco["images"]), len(coco["annotations"]),
             sum(v == "rejected" for v in status.values()), sum(v == "not_reviewed" for v in status.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("config")
    sub.add_parser("to-tasks")
    fe = sub.add_parser("from-export")
    fe.add_argument("export_json")
    fe.add_argument("--accept-all-submitted", action="store_true",
                    help="treat any submitted annotation without an explicit review choice as approved")
    a = ap.parse_args()
    setup_logging()
    cfg = load_config(a.config)
    if a.cmd == "config":
        p = P(cfg, "interim_dir") / "autolabel"
        p.mkdir(parents=True, exist_ok=True)
        (p / "labeling_config.xml").write_text(labeling_config(cfg["classes"]))
        log.info("wrote %s", p / "labeling_config.xml")
    elif a.cmd == "to-tasks":
        to_tasks(cfg)
    else:
        from_export(cfg, a.export_json, a.accept_all_submitted)


if __name__ == "__main__":
    main()
