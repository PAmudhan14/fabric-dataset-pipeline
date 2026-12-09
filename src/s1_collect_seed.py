"""Stage 1a - seed dataset from Kaggle.

    python -m src.s1_collect_seed            # download (if needed) + register in manifest
    python -m src.s1_collect_seed --skip-download

Needs Kaggle credentials: ~/.kaggle/kaggle.json (or KAGGLE_USERNAME / KAGGLE_KEY env vars).
Files stay exactly as Kaggle ships them under data/raw/<seed.raw_subdir>/ (never rewritten).
"""
from __future__ import annotations

import argparse
import subprocess
import sys

import pandas as pd
from tqdm import tqdm

from .common import IMG_EXTS, ROOT, P, append_rows, load_config, log, setup_logging, sha256_file


def download(cfg: dict):
    dest = ROOT / cfg["paths"]["raw_dir"] / cfg["seed"]["raw_subdir"]
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", "-d", cfg["seed"]["kaggle_slug"], "-p", str(dest), "--unzip"]
    log.info("running: %s", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        sys.exit("kaggle CLI not found -> pip install kaggle, then put kaggle.json in ~/.kaggle/")
    except subprocess.CalledProcessError as e:
        sys.exit(f"kaggle download failed ({e}). Check credentials and that you accepted the dataset terms.")
    return dest


def find_images_dir(root) -> "Path":
    # Prefer the full-resolution folder: the compressed one is ~400 px and would fail the 512 px gate.
    for name in ("images_original", "images"):
        for d in root.rglob(name):
            if d.is_dir() and any(p.suffix.lower() in IMG_EXTS for p in d.iterdir()):
                return d
    candidates = [d for d in root.rglob("*") if d.is_dir() and "compress" not in d.name.lower()
                  and any(p.suffix.lower() in IMG_EXTS for p in d.iterdir())]
    if not candidates:
        sys.exit(f"no image folder found under {root}")
    return max(candidates, key=lambda d: sum(1 for _ in d.iterdir()))


def register(cfg: dict) -> int:
    root = ROOT / cfg["paths"]["raw_dir"] / cfg["seed"]["raw_subdir"]
    csv_path = next(iter(root.rglob("images.csv")), None)
    if csv_path is None:
        sys.exit(f"images.csv not found under {root}")
    img_dir = find_images_dir(root)
    log.info("images.csv: %s | image folder: %s", csv_path, img_dir)

    meta = pd.read_csv(csv_path)
    label_map = cfg["seed"]["label_map"]
    slug = cfg["seed"]["kaggle_slug"]
    unmapped = sorted(set(meta["label"].astype(str)) - set(label_map))
    if unmapped:
        log.warning("labels not in seed.label_map (treated as non-target): %s", unmapped)

    # index files by stem so we are robust to .jpg/.jpeg/.png differences
    files = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS}
    rows, missing = [], 0
    for r in tqdm(meta.itertuples(index=False), total=len(meta), desc="hashing seed"):
        p = files.get(str(r.image))
        if p is None:
            missing += 1
            continue
        sha = sha256_file(p)
        label = str(r.label)
        rows.append(dict(
            image_id=f"kg_{sha[:12]}",
            source="kaggle",
            source_url=f"https://www.kaggle.com/datasets/{slug}#{p.name}",
            page_url=f"https://www.kaggle.com/datasets/{slug}",
            license=cfg["seed"]["license"],
            author=f"kaggle_sender_{getattr(r, 'sender_id', 'na')}",
            query=None,
            query_class=label_map.get(label),       # None => not a garment/fabric target
            orig_label=label,
            raw_path=str(p.relative_to(ROOT)),
            sha256=sha,
            bytes=p.stat().st_size,
            kids=bool(getattr(r, "kids", False)),
        ))
    if missing:
        log.warning("%d rows in images.csv had no matching file", missing)
    added = append_rows(cfg, rows)
    log.info("seed rows added to manifest: %d", added)
    return added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--skip-download", action="store_true")
    a = ap.parse_args()
    setup_logging()
    cfg = load_config(a.config)
    if not a.skip_download:
        download(cfg)
    register(cfg)


if __name__ == "__main__":
    main()
