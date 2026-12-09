"""Export boundary-following candidate stitch paths, not observed seam labels.
Pixel inset is illustrative only; physical sewing requires calibration and human QA.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=Path("data/final"))
    p.add_argument("--inset-px", type=int, default=8)
    a = p.parse_args()
    if not 0 <= a.inset_px <= 100:
        p.error("inset must be between 0 and 100 pixels")
    out = a.dataset / "stitch_candidates"
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        coco = json.loads((a.dataset / "annotations" / f"instances_{split}.json").read_text())
        images = {im["id"]: im for im in coco["images"]}
        records = []
        for ann in coco["annotations"]:
            im = images[ann["image_id"]]
            mask = np.zeros((im["height"], im["width"]), np.uint8)
            for poly in ann["segmentation"]:
                pts = np.rint(np.asarray(poly).reshape(-1, 2)).astype(np.int32)
                cv2.fillPoly(mask, [pts], 255)
            if a.inset_px:
                k = 2 * a.inset_px + 1
                mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), borderType=cv2.BORDER_CONSTANT, borderValue=0)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            paths = []
            for contour in contours:
                if cv2.contourArea(contour) <= 0:
                    continue
                pts = cv2.approxPolyDP(contour, 1.0, True).reshape(-1, 2).tolist()
                if len(pts) >= 3:
                    paths.append({"points": pts + [pts[0]], "closed": True})
            records.append({"image_id": im.get("image_id", im["file_name"]), "file_name": im["file_name"],
                            "annotation_id": ann["id"], "category_id": ann["category_id"],
                            "inset_px": a.inset_px, "coordinate_system": "normalized_canvas_pixels",
                            "review_status": "unreviewed_candidate", "paths": paths})
        (out / f"{split}.json").write_text(json.dumps(records, indent=2))
        print(split, len(records), "candidate records")
if __name__ == "__main__":
    main()
