"""Register permission-cleared fabric photos without changing their bytes.

CSV columns: file,source_url,license,author,query_class,permission_reference.
Paths in 'file' are relative to the CSV directory (or absolute).
permission_reference must identify evidence permitting ML use and redistribution.
"""
import argparse
import csv
import shutil
from pathlib import Path
from .common import ROOT, IMG_EXTS, append_rows, load_config, sha256_file

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv_file", type=Path)
    p.add_argument("--config")
    a = p.parse_args()
    cfg = load_config(a.config)
    rows = []
    with a.csv_file.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"file", "source_url", "license", "author", "query_class", "permission_reference"}
        if not required.issubset(reader.fieldnames or []):
            p.error("Missing CSV columns: " + ", ".join(sorted(required - set(reader.fieldnames or []))))
        for line, r in enumerate(reader, 2):
            if not all((r.get(k) or "").strip() for k in required):
                p.error(f"Empty required field at CSV line {line}")
            if r["query_class"] not in cfg["classes"]:
                p.error(f"Unknown class at line {line}: {r['query_class']}")
            src = (a.csv_file.parent / r["file"]).resolve()
            if not src.is_file() or src.suffix.lower() not in IMG_EXTS:
                p.error(f"Invalid image path at line {line}: {src}")
            sha = sha256_file(src)
            iid = "local_" + sha[:24]
            dest = ROOT / cfg["paths"]["raw_dir"] / "authorized" / (iid + src.suffix.lower())
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copyfile(src, dest)
            if sha256_file(dest) != sha:
                raise ValueError(f"Raw file checksum mismatch: {dest}")
            rows.append(dict(image_id=iid, source="authorized", source_url=r["source_url"],
                             page_url=r["source_url"], license=r["license"], author=r["author"],
                             query=None, query_class=r["query_class"], orig_label=None,
                             raw_path=str(dest.relative_to(ROOT)), sha256=sha, bytes=dest.stat().st_size,
                             permission_reference=r["permission_reference"]))
    print("Registered", append_rows(cfg, rows), "images; permission evidence is supplied by the operator.")

if __name__ == "__main__":
    main()
