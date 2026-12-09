"""Stage 1b - fill gaps (swatches, cut panels, kerchiefs...) from stock APIs and targeted web search.

    export PEXELS_API_KEY=...  UNSPLASH_ACCESS_KEY=...
    python -m src.s1_collect_online --backends pexels unsplash ddg
    python -m src.s1_collect_online --backends bing --classes panel_round kerchief_square

Every image is written once to data/raw/online/<backend>/<image_id>.<ext> exactly as downloaded, and
logged with source_url / page_url / license / author / sha256.

License column:  Pexels -> "Pexels License", Unsplash -> "Unsplash License",
                 ddg / bing -> "unverified:*"  (a search-engine filter is NOT a legal guarantee;
                 keep these out of anything you publish until you have checked each source page).
"""
from __future__ import annotations

import argparse
import io
import os
import shutil
import tempfile
import time

import requests
from PIL import Image
from tqdm import tqdm

from .common import ROOT, append_rows, load_config, load_manifest, log, setup_logging, sha256_bytes

UA = {"User-Agent": "Mozilla/5.0 (dataset-builder; research use)"}
MAX_PAGES = 8                                            # hard stop per query (API quotas are small)
FMT2EXT = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp", "TIFF": ".tif", "MPO": ".jpg"}


class Collector:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        o = cfg["online"]
        self.timeout, self.sleep = o["request_timeout"], o["sleep_between_calls"]
        self.known_sha = set(load_manifest(cfg)["sha256"].dropna())
        self.rows: list[dict] = []

    # -- save raw bytes untouched ------------------------------------------------------------
    def save(self, data: bytes, backend: str, **meta) -> bool:
        sha = sha256_bytes(data)
        if sha in self.known_sha:
            return False
        try:
            with Image.open(io.BytesIO(data)) as im:       # sniff format only; bytes are not modified
                ext = FMT2EXT.get(im.format)
        except Exception:
            return False
        if ext is None:
            return False
        image_id = f"{backend[:2]}_{sha[:12]}"
        out = ROOT / self.cfg["paths"]["raw_dir"] / "online" / backend / f"{image_id}{ext}"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        self.known_sha.add(sha)
        self.rows.append(dict(image_id=image_id, source=backend, raw_path=str(out.relative_to(ROOT)),
                              sha256=sha, bytes=len(data), orig_label=None, **meta))
        return True

    def get(self, url, **kw):
        r = requests.get(url, headers={**UA, **kw.pop("headers", {})}, timeout=self.timeout, **kw)
        r.raise_for_status()
        return r

    def flush(self):
        n = append_rows(self.cfg, self.rows)
        log.info("manifest: +%d rows", n)
        self.rows = []

    # -- Pexels --------------------------------------------------------------------------------
    def pexels(self, cls: str, query: str, n: int):
        key = os.environ.get("PEXELS_API_KEY")
        if not key:
            return log.warning("PEXELS_API_KEY not set - skipping pexels")
        size, got, page = self.cfg["online"]["pexels_size"], 0, 1
        while got < n and page <= MAX_PAGES:
            r = self.get("https://api.pexels.com/v1/search", headers={"Authorization": key},
                         params=dict(query=query, per_page=min(80, n), page=page))
            photos = r.json().get("photos", [])
            if not photos:
                break
            for p in photos:
                if got >= n:
                    break
                url = p["src"].get(size) or p["src"]["original"]
                try:
                    data = self.get(url).content
                except Exception as e:
                    log.debug("pexels download failed %s: %s", url, e)
                    continue
                if self.save(data, "pexels", source_url=url, page_url=p["url"], license="Pexels License",
                             author=p.get("photographer"), query=query, query_class=cls):
                    got += 1
            page += 1
            time.sleep(self.sleep)

    # -- Unsplash ------------------------------------------------------------------------------
    def unsplash(self, cls: str, query: str, n: int):
        key = os.environ.get("UNSPLASH_ACCESS_KEY")
        if not key:
            return log.warning("UNSPLASH_ACCESS_KEY not set - skipping unsplash")
        auth = {"Authorization": f"Client-ID {key}"}
        size, got, page = self.cfg["online"]["unsplash_size"], 0, 1
        while got < n and page <= MAX_PAGES:
            r = self.get("https://api.unsplash.com/search/photos", headers=auth,
                         params=dict(query=query, per_page=min(30, n), page=page))
            results = r.json().get("results", [])
            if not results:
                break
            for p in results:
                if got >= n:
                    break
                url = p["urls"].get(size) or p["urls"]["regular"]
                try:
                    data = self.get(url).content
                    self.get(p["links"]["download_location"], headers=auth)  # API guideline: ping on download
                except Exception as e:
                    log.debug("unsplash download failed %s: %s", url, e)
                    continue
                if self.save(data, "unsplash", source_url=url, page_url=p["links"]["html"],
                             license="Unsplash License", author=p["user"]["name"], query=query, query_class=cls):
                    got += 1
            page += 1
            time.sleep(self.sleep)

    # -- DuckDuckGo image search ---------------------------------------------------------------
    def ddg(self, cls: str, query: str, n: int):
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS
        lic = self.cfg["online"]["ddg_license_filter"]
        min_side = self.cfg["online"]["min_side_hint"]
        with DDGS() as d:
            try:
                results = list(d.images(query, max_results=n * 2, size="Large", type_image="photo",
                                        license_image=lic))
            except TypeError:                                   # older / newer signature
                results = list(d.images(query, max_results=n * 2))
        got = 0
        for r in tqdm(results, desc=f"ddg: {query[:30]}", leave=False):
            if got >= n:
                break
            if min(r.get("width") or 10**6, r.get("height") or 10**6) < min_side:
                continue
            try:
                data = self.get(r["image"]).content
            except Exception:
                continue
            if self.save(data, "ddg", source_url=r["image"], page_url=r.get("url"),
                         license=f"unverified:ddg-filter-{lic}", author=r.get("source"),
                         query=query, query_class=cls):
                got += 1
        time.sleep(self.sleep)

    # -- icrawler (Bing) -----------------------------------------------------------------------
    def bing(self, cls: str, query: str, n: int):
        from icrawler import ImageDownloader
        from icrawler.builtin import BingImageCrawler

        seen: list[tuple[str, str]] = []

        class MetaDownloader(ImageDownloader):               # captures the real source URL per file
            def process_meta(self, task):
                if task.get("success") and task.get("filename"):
                    seen.append((task["file_url"], task["filename"]))

        tmp = tempfile.mkdtemp(prefix="icrawler_")
        try:
            crawler = BingImageCrawler(downloader_cls=MetaDownloader, storage={"root_dir": tmp},
                                       feeder_threads=1, parser_threads=1, downloader_threads=4)
            crawler.crawl(keyword=query, max_num=n, min_size=(self.cfg["online"]["min_side_hint"],) * 2)
            for url, fname in seen:
                data = open(os.path.join(tmp, fname), "rb").read()
                self.save(data, "bing", source_url=url, page_url=None, license="unverified:bing-scrape",
                          author=None, query=query, query_class=cls)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--backends", nargs="+", default=["pexels", "unsplash", "ddg"],
                    choices=["pexels", "unsplash", "ddg", "bing"])
    ap.add_argument("--classes", nargs="*", help="only these query classes (default: all in config)")
    ap.add_argument("--per-query", type=int)
    a = ap.parse_args()
    setup_logging()
    cfg = load_config(a.config)
    n = a.per_query or cfg["online"]["per_query"]
    col = Collector(cfg)
    for cls, queries in cfg["online"]["queries"].items():
        if a.classes and cls not in a.classes:
            continue
        for q in queries:
            for be in a.backends:
                log.info("[%s] %s / %r", be, cls, q)
                try:
                    getattr(col, be)(cls, q, n)
                except Exception as e:                     # one failing backend must not kill the run
                    log.warning("backend %s failed on %r: %s", be, q, e)
                col.flush()


if __name__ == "__main__":
    main()
