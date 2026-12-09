"""Run the automatic stages in order.  Human QA (Label Studio) sits between `qa-prepare` and `finalize`.

    python run_pipeline.py                       # collect -> clean -> clip -> preprocess -> autolabel -> qa-prepare
    python run_pipeline.py --only clean clip     # just some steps
    python run_pipeline.py --finalize export.json   # after QA: Label Studio export -> COCO -> split -> YOLO/COCO files
"""
import argparse
import subprocess
import sys

STEPS = {
    "seed":        ["-m", "src.s1_collect_seed"],
    "online":      ["-m", "src.s1_collect_online", "--backends", "pexels", "unsplash", "ddg"],
    "clean":       ["-m", "src.s2_clean", "--workers", "8"],
    "clip":        ["-m", "src.s2_clip_filter", "--contact-sheet", "48"],
    "preprocess":  ["-m", "src.s3_preprocess"],
    "autolabel":   ["-m", "src.s4_autolabel"],
    "qa-prepare":  ["-m", "src.s4_labelstudio", "to-tasks"],
}

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="+", choices=STEPS)
ap.add_argument("--skip", nargs="+", default=["online"], choices=STEPS)
ap.add_argument("--finalize", metavar="LS_EXPORT_JSON")
ap.add_argument("--enable-online", action="store_true", help="Only use after verifying source terms permit this collection and ML use")
a = ap.parse_args()
if a.enable_online or (a.only and "online" in a.only):
    a.skip = [s for s in a.skip if s != "online"]

def run(args):
    print("\n>>>", "python", *args, flush=True)
    subprocess.run([sys.executable, *args], check=True)

if a.finalize:
    run(["-m", "src.s4_labelstudio", "from-export", a.finalize])
    run(["-m", "src.s5_split_export"])
else:
    for name in (a.only or STEPS):
        if name not in a.skip:
            run(STEPS[name])
    if not a.only:
        print("\nNext: import data/interim/autolabel/ls_tasks.json into Label Studio (see README), review, export JSON, then\n"
              "      python run_pipeline.py --finalize <export.json>")
