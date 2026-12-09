"""Offline end-to-end smoke test on synthetic images (no network, no model downloads).

Replaces only the three ML pieces (CLIP scores, rembg mask, SAM 2) with simple stand-ins so the data plumbing
- manifest, cleaning, dedup, letterbox maths, COCO/Label Studio round trip, split, YOLO export - is exercised.

    python -m tests.smoke_test
"""
from __future__ import annotations

import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw

from src import common, s1_collect_seed, s2_clean, s2_clip_filter, s3_preprocess, s4_autolabel, s4_labelstudio, s5_split_export
from src.common import ROOT, append_rows, load_config, load_manifest, save_manifest, sha256_bytes

TEST_DIR = "data_smoke"
rng = np.random.default_rng(0)


def fake_garment(seed: int, size=(900, 700), kind="tshirt") -> Image.Image:
    r = np.random.default_rng(seed)
    bg = (238, 236, 232)
    im = Image.new("RGB", size, bg)
    d = ImageDraw.Draw(im)
    w, h = size
    col = tuple(int(x) for x in r.integers(20, 200, 3))
    cx, cy = int(w * r.uniform(0.35, 0.65)), int(h * r.uniform(0.35, 0.65))
    sw, sh = int(w * r.uniform(0.28, 0.40)), int(h * r.uniform(0.28, 0.40))
    k = r.integers(5, 9)                                               # random polygon => distinct pHash
    ang = np.sort(r.uniform(0, 2 * np.pi, k))
    pts = [(cx + sw * np.cos(a) * r.uniform(0.75, 1.0), cy + sh * np.sin(a) * r.uniform(0.75, 1.0)) for a in ang]
    d.polygon(pts, fill=col)
    for _ in range(int(r.integers(0, 3))):                             # texture blobs
        x, y = r.integers(0, w), r.integers(0, h)
        d.ellipse([x, y, x + int(r.integers(4, 14)), y + int(r.integers(4, 14))], fill=tuple(int(c) for c in r.integers(0, 255, 3)))
    return im


def build_fake_kaggle(cfg):
    root = ROOT / cfg["paths"]["raw_dir"] / cfg["seed"]["raw_subdir"]
    img_dir = root / "images_original"
    img_dir.mkdir(parents=True, exist_ok=True)
    labels = ["T-Shirt"] * 14 + ["Pants"] * 14 + ["Dress"] * 10 + ["Shoes"] * 3 + ["Skirt"] * 8
    recs = []
    for i, lab in enumerate(labels):
        size = [(900, 700), (700, 900), (1000, 1000), (800, 640)][i % 4]
        im = fake_garment(i, size)
        name = f"img{i:04d}"
        im.save(img_dir / f"{name}.jpg", quality=92)
        recs.append(dict(image=name, sender_id=i % 5, label=lab, kids=False))
    # near duplicate: re-encoded + downscaled copy of img0000
    Image.open(img_dir / "img0000.jpg").resize((800, 622)).save(img_dir / "img_neardup.jpg", quality=70)
    recs.append(dict(image="img_neardup", sender_id=1, label="T-Shirt", kids=False))
    # too small
    fake_garment(999, (300, 300)).save(img_dir / "img_small.jpg")
    recs.append(dict(image="img_small", sender_id=1, label="Pants", kids=False))
    # corrupt (truncated jpeg)
    buf = io.BytesIO()
    fake_garment(1000).save(buf, "JPEG")
    (img_dir / "img_corrupt.jpg").write_bytes(buf.getvalue()[: len(buf.getvalue()) // 2])
    recs.append(dict(image="img_corrupt", sender_id=1, label="Dress", kids=False))
    # EXIF-rotated: pixels stored landscape, EXIF says rotate 90 -> real size 700x900
    im = fake_garment(1001, (900, 700))
    ex = Image.Exif()
    ex[0x0112] = 6
    im.save(img_dir / "img_exif.jpg", exif=ex)
    recs.append(dict(image="img_exif", sender_id=1, label="Skirt", kids=False))
    pd.DataFrame(recs).to_csv(root / "images.csv", index=False)
    return img_dir


def fake_clip_scores(cfg, df, device=None):
    cls = cfg["classes"]
    res = pd.DataFrame(index=df.index)
    res["clip_good"] = 0.9
    res["clip_worn"], res["clip_hanger"], res["clip_clutter"], res["clip_watermark"] = 0.04, 0.02, 0.04, 0.0
    res["clip_class"] = df["query_class"].fillna("tshirt").values
    res["clip_class_prob"] = 0.8
    # make one image look "worn" so the filter has something to drop
    res.iloc[0, res.columns.get_loc("clip_good")] = 0.1
    return res


def fake_alpha(img, session):                                          # stand-in for rembg
    a = np.asarray(img).astype(int)
    return (np.abs(a - np.array([238, 236, 232])).sum(2) > 45).astype(np.uint8) * 255


def main():
    cfg = load_config()
    cfg["paths"]["data_dir"] = TEST_DIR
    for k in ("raw_dir", "interim_dir", "processed_dir", "final_dir"):
        cfg["paths"][k] = f"{TEST_DIR}/{k}"
    cfg["paths"]["manifest"] = f"{TEST_DIR}/manifest/manifest.parquet"
    cfg["clean"]["phash_group_dist"] = 6
    cfg["preprocess"]["min_fg_ratio"] = 0.015          # synthetic garments are small
    shutil.rmtree(ROOT / TEST_DIR, ignore_errors=True)

    # ---- stage 1 -------------------------------------------------------------------------------
    build_fake_kaggle(cfg)
    s1_collect_seed.register(cfg)
    m = load_manifest(cfg)
    assert len(m) == 53 and m["image_id"].is_unique, len(m)
    # an "online" copy of an existing file => exact duplicate across sources
    src_row = m.iloc[3]
    data = (ROOT / src_row["raw_path"]).read_bytes()
    p = ROOT / TEST_DIR / "raw/online/pexels/pe_dup.jpg"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    append_rows(cfg, [dict(image_id="pe_dup", source="pexels", source_url="http://x/y.jpg", page_url="http://x",
                           license="Pexels License", author="a", query="t-shirt flat lay", query_class="tshirt",
                           orig_label=None, raw_path=str(p.relative_to(ROOT)), sha256=sha256_bytes(data), bytes=len(data))])

    # ---- stage 2 -------------------------------------------------------------------------------
    import src.common as C
    cfg_path = ROOT / TEST_DIR / "config_test.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(cfg_path, "w"))
    sys.argv = ["x", "--config", str(cfg_path), "--workers", "2"]
    s2_clean.main()
    m = load_manifest(cfg)
    reasons = m["drop_reason"].value_counts().to_dict()
    print("drop reasons:", reasons)
    assert reasons.get("non_target_class") == 3          # shoes
    assert reasons.get("unreadable") == 1                # corrupt jpeg
    assert reasons.get("too_small") == 1
    assert reasons.get("exact_duplicate") == 1
    assert reasons.get("near_duplicate") == 1, reasons
    exif_row = m[m["raw_path"].str.endswith("img_exif.jpg")].iloc[0]
    assert (exif_row["width"], exif_row["height"]) == (700, 900), "EXIF rotation not applied"

    # CLIP stage with stand-in scores
    s2_clip_filter.score = fake_clip_scores
    sys.argv = ["x", "--config", str(cfg_path)]
    s2_clip_filter.main()
    m = load_manifest(cfg)
    assert (m["drop_reason"] == "clip_not_flatlay").sum() == 1
    # loosen the threshold -> the dropped image must come back; tighten again -> dropped again (no re-scoring)
    loose = yaml.safe_load(open(cfg_path)); loose["clip"]["keep_threshold"] = 0.05
    loose_path = ROOT / TEST_DIR / "config_loose.yaml"; yaml.safe_dump(loose, open(loose_path, "w"))
    sys.argv = ["x", "--config", str(loose_path), "--rethreshold"]; s2_clip_filter.main()
    assert (load_manifest(cfg)["drop_reason"] == "clip_not_flatlay").sum() == 0
    sys.argv = ["x", "--config", str(cfg_path), "--rethreshold"]; s2_clip_filter.main()
    assert (load_manifest(cfg)["drop_reason"] == "clip_not_flatlay").sum() == 1

    # ---- stage 3 -------------------------------------------------------------------------------
    s3_preprocess.make_session = lambda name: None
    s3_preprocess.rembg_alpha = fake_alpha
    sys.argv = ["x", "--config", str(cfg_path)]
    s3_preprocess.main()
    m = load_manifest(cfg)
    act = m[m["status"] == "active"]
    for r in act.head(10).itertuples():                  # every normalized image is exactly 1024x1024
        assert Image.open(ROOT / r.norm_path).size == (1024, 1024)
    r = act[act["raw_path"].str.endswith("img_exif.jpg")].iloc[0]            # 700x900 -> scale 1024/900
    assert abs(r["scale_ratio"] - 1024 / 900) < 1e-9 and r["pad_left"] == (1024 - r["new_w"]) // 2 and r["pad_top"] == 0
    # letterbox inverse: mask bbox mapped back to the raw photo must lie inside it
    x0 = (r["bbox_x"] - r["pad_left"]) / r["scale_ratio"]
    assert 0 <= x0 <= 700

    # ---- stage 4 -------------------------------------------------------------------------------
    sys.argv = ["x", "--config", str(cfg_path), "--backend", "rembg"]
    s4_autolabel.main()
    sys.argv = ["x", "--config", str(cfg_path), "to-tasks"]
    s4_labelstudio.main()
    tasks = json.load(open(ROOT / TEST_DIR / "interim_dir/autolabel/ls_tasks.json"))
    assert tasks and tasks[0]["predictions"][0]["result"][0]["type"] == "polygonlabels"
    # simulate reviewers: approve everything except 2 tasks, nudge nothing
    export = []
    for i, t in enumerate(tasks):
        res = [dict(r) for r in t["predictions"][0]["result"]]
        choice = "rejected" if i < 2 else "approved"
        res.append({"type": "choices", "from_name": "review", "to_name": "image", "value": {"choices": [choice]}})
        export.append({"data": t["data"], "annotations": [{"was_cancelled": False, "result": res}]})
    ex_path = ROOT / TEST_DIR / "ls_export.json"
    json.dump(export, open(ex_path, "w"))
    sys.argv = ["x", "--config", str(cfg_path), "from-export", str(ex_path)]
    s4_labelstudio.main()
    coco = json.load(open(ROOT / TEST_DIR / "interim_dir/annotations/coco_approved.json"))
    assert len(coco["images"]) == len(tasks) - 2

    # ---- stage 5 -------------------------------------------------------------------------------
    sys.argv = ["x", "--config", str(cfg_path)]
    s5_split_export.main()
    fin = pd.read_parquet(ROOT / TEST_DIR / "final_dir/manifest.parquet")
    print(fin["split"].value_counts().to_dict())
    assert set(fin["split"]) <= {"train", "val", "test"}
    assert fin.groupby("phash_group")["split"].nunique().max() == 1
    f = next((ROOT / TEST_DIR / "final_dir/labels/train").glob("*.txt"))
    first = f.read_text().split("\n")[0].split()
    assert len(first) >= 7 and all(0 <= float(v) <= 1 for v in first[1:]), first
    assert (ROOT / TEST_DIR / "final_dir/data.yaml").exists()
    n_img = sum(len(list((ROOT / TEST_DIR / f"final_dir/images/{s}").glob("*"))) for s in ("train", "val", "test"))
    assert n_img == len(fin)
    print("\nSMOKE TEST PASSED -", len(fin), "images exported")
    shutil.rmtree(ROOT / TEST_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
