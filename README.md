# Flat-lay garment & fabric-panel dataset (1024x1024) - boundary detection / stitch paths

Plain Python (pandas + PIL + OpenCV), one script per stage, one manifest that every stage reads and updates.

```
data/raw/            untouched downloads (kaggle_clothing/, online/<source>/)
data/manifest/       manifest.parquet (+ .csv)  <- single source of truth
data/processed/      images/ (1024x1024)  masks/ (rembg foreground, same letterbox)
data/interim/        autolabel/ (coco_auto.json, ls_tasks.json)  annotations/ (coco_approved.json)  contact_sheets/
data/final/          images|labels/{train,val,test}  annotations/instances_*.json  data.yaml  manifest.parquet  split_report.csv
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision                      # pick the build for your CPU/CUDA first
pip install -r requirements.txt
pip install "git+https://github.com/facebookresearch/sam2.git"     # SAM 2 (Python >= 3.10)
# Kaggle: put kaggle.json in ~/.kaggle/ (chmod 600) or export KAGGLE_USERNAME / KAGGLE_KEY
# Stock APIs: export PEXELS_API_KEY=...  UNSPLASH_ACCESS_KEY=...
python -m tests.smoke_test                         # offline check of the plumbing (no models, no network)
```

## Run
| Step | Command | What it does |
|---|---|---|
| 1a | `python -m src.s1_collect_seed` | `kaggle datasets download -d agrigorev/clothing-dataset-full --unzip` into `data/raw/kaggle_clothing/`, hashes every file, maps Kaggle labels -> classes |
| 1b | `python -m src.s1_collect_online --backends pexels unsplash ddg` | swatches / panels / kerchiefs from stock APIs + DuckDuckGo (`--backends bing` uses icrawler) |
| 2 | `python -m src.s2_clean --workers 8` | drop corrupt, EXIF-fix, RGB, `<512px`, sha256 + pHash dedup, pHash leakage groups |
| 2d | `python -m src.s2_clip_filter --contact-sheet 48` | CLIP flat-lay filter; `--rethreshold` re-applies thresholds without re-scoring |
| 3 | `python -m src.s3_preprocess` | rembg mask, letterbox to 1024, `scale_ratio`/`pad_left`/`pad_top` in manifest |
| 4a | `python -m src.s4_autolabel` | SAM 2 (box prompt from the rembg mask) -> `coco_auto.json` |
| 4b | `python -m src.s4_labelstudio to-tasks` | `ls_tasks.json` + `labeling_config.xml` for Label Studio |
| 4c | `python -m src.s4_labelstudio from-export export.json` | approved tasks -> `coco_approved.json`, `review_status` in manifest |
| 5 | `python -m src.s5_split_export` | 70/15/15 split, COCO + YOLO-seg, final manifest |

`python run_pipeline.py` chains 1-4b, skipping online collection by default; `python run_pipeline.py --finalize export.json` does 4c + 5.
Nothing is ever deleted: dropped images stay in the manifest with `status=dropped` and a `drop_reason`.

## Label Studio QA
```bash
export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=$(pwd)/data
label-studio start
```
1. New project -> Labeling Setup -> Custom template -> paste `data/interim/autolabel/labeling_config.xml`.
2. Settings -> Cloud Storage -> Add Source Storage -> *Local files*, absolute path `<repo>/data/processed/images` (do not sync).
3. Import `ls_tasks.json` (SAM 2 polygons arrive as pre-annotations; `review_priority=high` tasks come first).
4. Fix polygons / class, choose `review = approved` (or `rejected`), Submit.
5. Export -> **JSON** (full) -> `python -m src.s4_labelstudio from-export export.json`.

## Manifest columns (data/manifest/manifest.parquet)
provenance: `image_id, source, source_url, page_url, license, author, query, query_class, orig_label, raw_path, sha256, bytes`
cleaning: `status, drop_reason, dup_of, width, height, phash, phash_group` | CLIP: `clip_good|worn|hanger|clutter|watermark, clip_class, clip_class_prob, clip_keep`
preprocess: `norm_path, mask_path, scale_ratio, new_w, new_h, pad_left, pad_top, fg_ratio, border_touch, bbox_*, bg_ok`
labels/QA: `auto_score, auto_iou, review_priority, class_conflict, review_status` | export: `class_id, class_name, split`

Canvas -> raw photo:  `x_raw = (x - pad_left) / scale_ratio`,  `y_raw = (y - pad_top) / scale_ratio`.

## Version with DVC
```bash
git init && dvc init
dvc add data/raw data/processed data/final data/manifest
git add data/*.dvc data/.gitignore .dvc .gitignore config.yaml src && git commit -m "dataset v1"
dvc remote add -d storage <s3://bucket/path | gdrive://<folder-id> | /mnt/shared/dvc>
dvc push && git tag dataset-v1
```

## Things to know
* **Use the full-resolution Kaggle images.** The compressed folder is ~400 px and would fail the 512 px gate; the seed script picks `images_original/` automatically.
* **Licences.** Kaggle seed: CC0 (per the dataset owner). Pexels/Unsplash: their own licences (check the API terms before redistributing). DDG/Bing results are logged as `unverified:*` - a search-engine licence filter is not a legal guarantee. Keep those, and anything scraped, out of a public Hugging Face upload unless you have checked each source.
* **The Kaggle seed is mostly worn / floor / bed photos**, so expect CLIP to drop a large share; that is why stage 1b exists. Tune `clip.keep_threshold` using `data/interim/contact_sheets/clip_borderline.jpg`.
* White garment on white table defeats background removal: those images fail `bg_ok` (low `fg_ratio`) and are dropped as `bad_foreground`; rerun with `--keep-bad-fg` if you prefer to rescue them by hand.
* pHash groups use single linkage; if one group exceeds ~5% of the data (the script warns), lower `clean.phash_group_dist`.
* Seams are not polygons. Actual stitch lines need separate human-reviewed polyline annotations. The candidate exporter below is not seam ground truth.


## Permission-cleared collection and candidate stitch paths

The default runner skips stock APIs and search scraping. Do not use those sources for ML without verifying their current terms and obtaining required authorization. To fill class gaps, photograph your own flat-lay garments and panels or obtain explicitly authorized photos. Register them with:

```bash
python -m src.s1_collect_authorized authorized_images.csv
```

CSV header: `file,source_url,license,author,query_class,permission_reference`.
The operator must verify the permission evidence, including redistribution rights. Raw bytes and SHA256 are preserved.

After human QA and final export:

```bash
python -m src.s6_stitch_candidates --inset-px 8
```

This writes candidate closed polylines in `data/final/stitch_candidates/{train,val,test}.json`, in normalized canvas pixel coordinates. Candidates are explicitly unreviewed; they are not observed seams, and pixels do not establish physical seam allowance. Calibration and human review are required before any physical sewing use.

## Release status

This repository contains pipeline source code. A real dataset release requires successful downloads, model inference, actual human annotation approval, license verification, validation, and DVC storage configuration. The synthetic smoke test is not evidence of real-data quality.
