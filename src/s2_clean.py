"""Stage 2a-c - verify, quality gate, exact + near-duplicate removal.

Nothing is deleted from disk. Rows are marked in the manifest:
    status = active | dropped,  drop_reason, dup_of
and survivors get width/height (after EXIF fix), phash and phash_group (for leakage-safe splitting).

    python -m src.s2_clean --workers 8
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import imagehash
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from tqdm import tqdm

from .common import ROOT, load_clean, load_config, load_manifest, log, save_manifest, setup_logging


# ----------------------------------------------------------------------------- per-image inspection
def inspect_one(args):
    image_id, rel_path, hash_size = args
    try:
        im = load_clean(ROOT / rel_path)         # raises on truncated/corrupt files
        w, h = im.size
        ph = str(imagehash.phash(im, hash_size=hash_size))
        return dict(image_id=image_id, ok=True, width=w, height=h, phash=ph, err=None)
    except Exception as e:                        # noqa: BLE001 - any decode problem => unreadable
        return dict(image_id=image_id, ok=False, width=None, height=None, phash=None, err=repr(e)[:200])


# ----------------------------------------------------------------------------- hamming clustering
def _popcount(a: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):             # numpy >= 2.0
        return np.bitwise_count(a)
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return lut[a.view(np.uint8).reshape(*a.shape, 8)].sum(-1)


def hash_to_u64(hexes) -> np.ndarray:
    return np.array([int(h, 16) for h in hexes], dtype=np.uint64)


def hamming_clusters(hashes: np.ndarray, thresh: int, chunk: int = 512) -> np.ndarray:
    """Single-linkage clusters of 64-bit hashes whose Hamming distance <= thresh. Returns label per row."""
    n = len(hashes)
    if n == 0:
        return np.array([], dtype=int)
    rows, cols = [], []
    for i in range(0, n, chunk):
        d = _popcount(hashes[i:i + chunk, None] ^ hashes[None, :])
        ii, jj = np.nonzero(d <= thresh)
        ii = ii + i
        keep = ii < jj
        rows.append(ii[keep])
        cols.append(jj[keep])
    r, c = np.concatenate(rows), np.concatenate(cols)
    g = coo_matrix((np.ones(len(r), dtype=np.int8), (r, c)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def drop(df, mask, reason, dup_map: dict | None = None):
    """Mark rows as dropped (kept in the manifest for provenance); optionally record which image they duplicate."""
    df.loc[mask, "status"] = "dropped"
    df.loc[mask, "drop_reason"] = reason
    if dup_map:
        m = df["image_id"].isin(dup_map)
        df.loc[m, "dup_of"] = df.loc[m, "image_id"].map(dup_map)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    setup_logging()
    cfg = load_config(a.config)
    c = cfg["clean"]

    df = load_manifest(cfg)
    for col, default in [("status", "active"), ("drop_reason", None), ("dup_of", None)]:
        if col not in df.columns:
            df[col] = default
    df["status"] = df["status"].fillna("active")
    n0 = len(df)

    # 1) class gate (seed rows whose Kaggle label is shoes/hats/etc.)
    gate = (df["status"] == "active") & df["query_class"].isna()
    drop(df, gate, "non_target_class")
    log.info("non-target class: %d", gate.sum())

    # 2) verify / EXIF / RGB / pHash for rows not inspected yet
    if "phash" not in df.columns:
        df["phash"] = None
        df["width"] = np.nan
        df["height"] = np.nan
    todo = df[(df["status"] == "active") & df["phash"].isna()]
    jobs = [(r.image_id, r.raw_path, c["phash_size"]) for r in todo.itertuples()]
    if jobs:
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(tqdm(ex.map(inspect_one, jobs, chunksize=16), total=len(jobs), desc="verify+phash"))
        r = pd.DataFrame(res).set_index("image_id")
        idx = df["image_id"].isin(r.index)
        sub = r.loc[df.loc[idx, "image_id"]]
        df.loc[idx, "width"] = sub["width"].values
        df.loc[idx, "height"] = sub["height"].values
        df.loc[idx, "phash"] = sub["phash"].values
        bad = df["image_id"].isin(r.index[~r["ok"]])
        drop(df, bad, "unreadable")
        log.info("unreadable/corrupt: %d", bad.sum())

    # 3) quality gate
    short = np.minimum(df["width"], df["height"])
    small = (df["status"] == "active") & (short < c["min_short_side"])
    drop(df, small, "too_small")
    log.info("shortest side < %d px: %d", c["min_short_side"], small.sum())

    # 4) exact duplicates (sha256) - keep the largest, then lowest id
    act = df[df["status"] == "active"].copy()
    act["px"] = act["width"] * act["height"]
    act = act.sort_values(["px", "bytes", "image_id"], ascending=[False, False, True])
    keeper = act.groupby("sha256")["image_id"].transform("first")
    is_dup = act["image_id"] != keeper
    dup_map = dict(zip(act.loc[is_dup, "image_id"], keeper[is_dup]))
    drop(df, df["image_id"].isin(dup_map), "exact_duplicate", dup_map)
    log.info("exact duplicates: %d", len(dup_map))

    # 5) near duplicates (pHash) + leakage groups
    act = df[df["status"] == "active"].copy()
    act["px"] = act["width"] * act["height"]
    act["cl"] = hamming_clusters(hash_to_u64(act["phash"]), c["phash_drop_dist"])
    act = act.sort_values(["px", "bytes", "image_id"], ascending=[False, False, True])
    keeper = act.groupby("cl")["image_id"].transform("first")
    is_dup = act["image_id"] != keeper
    dup_map = dict(zip(act.loc[is_dup, "image_id"], keeper[is_dup]))
    drop(df, df["image_id"].isin(dup_map), "near_duplicate", dup_map)
    log.info("near duplicates (<= %d bits): %d", c["phash_drop_dist"], len(dup_map))

    surv = df[df["status"] == "active"]
    grp = hamming_clusters(hash_to_u64(surv["phash"]), c["phash_group_dist"])
    df["phash_group"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df.loc[surv.index, "phash_group"] = grp
    sizes = pd.Series(grp).value_counts()
    log.info("leakage groups (<= %d bits): %d groups, largest has %d images (%.1f%% of data)",
             c["phash_group_dist"], len(sizes), sizes.iloc[0], 100 * sizes.iloc[0] / max(len(surv), 1))
    if sizes.iloc[0] > 0.05 * len(surv):
        log.warning("one pHash group is >5%% of the data - lower clean.phash_group_dist or the split will be skewed")

    save_manifest(df, cfg)
    log.info("active: %d / %d  | drop reasons:\n%s", (df["status"] == "active").sum(), n0,
             df[df["status"] == "dropped"]["drop_reason"].value_counts().to_string())


if __name__ == "__main__":
    main()
