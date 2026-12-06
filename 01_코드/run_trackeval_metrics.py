# Run TrackEval on predictions created by evaluate_visdrone_tracking.py.
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from project_paths import OUTPUTS_DIR, TRACKEVAL_DIR

OUT_DIR = OUTPUTS_DIR / "visdrone_mot_eval_car"
TRACKEVAL = TRACKEVAL_DIR
MODEL_NAMES = ["M1", "M1_UAV", "M1_UAV_SONGDO"]
BENCHMARK = "VisDroneMOT"
SPLIT = "val"
GT_SET = f"{BENCHMARK}-{SPLIT}"


def patch_numpy_aliases(repo: Path) -> None:
    """Patch legacy NumPy aliases in this TrackEval checkout, as the old script did."""
    replacements = [
        (re.compile(r"\bnp\.float\b"), "float"),
        (re.compile(r"\bnp\.int\b"), "int"),
        (re.compile(r"\bnp\.bool\b"), "bool"),
    ]
    changed = 0
    for source in (repo / "trackeval").rglob("*.py"):
        original = source.read_text(encoding="utf-8")
        updated = original
        for pattern, replacement in replacements:
            updated = pattern.sub(replacement, updated)
        if updated != original:
            source.write_text(updated, encoding="utf-8")
            changed += 1
    print(f"NumPy alias patches: {changed}")


def copy_data() -> None:
    src_gt = OUT_DIR / "trackeval_data" / "gt" / "mot_challenge"
    dst_gt = TRACKEVAL / "data" / "gt" / "mot_challenge"
    (dst_gt / "seqmaps").mkdir(parents=True, exist_ok=True)
    if (dst_gt / GT_SET).exists():
        shutil.rmtree(dst_gt / GT_SET)
    shutil.copytree(src_gt / GT_SET, dst_gt / GT_SET)
    shutil.copy2(src_gt / "seqmaps" / f"{GT_SET}.txt", dst_gt / "seqmaps" / f"{GT_SET}.txt")

    dst_trackers = TRACKEVAL / "data" / "trackers" / "mot_challenge" / GT_SET
    if dst_trackers.exists():
        shutil.rmtree(dst_trackers)
    for model in MODEL_NAMES:
        source = OUT_DIR / "trackers" / model
        if not source.exists():
            raise FileNotFoundError(f"Prediction folder missing: {source}")
        shutil.copytree(source, dst_trackers / model / "data")
    print("Copied GT, sequence map, and tracker predictions.")


def run_trackeval() -> None:
    script = TRACKEVAL / "scripts" / "run_mot_challenge.py"
    command = [
        sys.executable, str(script),
        "--BENCHMARK", BENCHMARK, "--SPLIT_TO_EVAL", SPLIT,
        "--TRACKERS_TO_EVAL", *MODEL_NAMES,
        "--METRICS", "HOTA", "CLEAR", "Identity",
        "--DO_PREPROC", "False", "--USE_PARALLEL", "False", "--PRINT_CONFIG", "False",
    ]
    print(" ".join(command))
    result = subprocess.run(command, cwd=TRACKEVAL, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (OUT_DIR / "trackeval_log.txt").write_text(result.stdout, encoding="utf-8")
    if result.returncode:
        print(result.stdout[-3000:])
        raise RuntimeError(f"TrackEval failed; see {OUT_DIR / 'trackeval_log.txt'}")


def collect() -> None:
    rows = []
    base = TRACKEVAL / "data" / "trackers" / "mot_challenge" / GT_SET
    for model in MODEL_NAMES:
        summary = base / model / "pedestrian_summary.txt"
        lines = [line for line in summary.read_text(encoding="utf-8").splitlines() if line.strip()]
        header, values = lines[0].split(), lines[1].split()
        rows.append({"model": model, **dict(zip(header, map(float, values)))})
    frame = pd.DataFrame(rows)
    output = OUT_DIR / "trackeval_summary.csv"
    frame.to_csv(output, index=False, encoding="utf-8-sig")
    columns = [name for name in ["model", "HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW", "Frag", "CLR_TP", "CLR_FN", "CLR_FP"] if name in frame.columns]
    pd.set_option("display.width", 200)
    print("\n=== TrackEval results (HOTA/DetA/AssA/MOTA/IDF1 are 0-100) ===")
    print(frame[columns].round(3).to_string(index=False))
    print(f"\nSaved: {output}")


def main() -> None:
    if not TRACKEVAL.exists():
        raise FileNotFoundError(
            f"TrackEval folder not found: {TRACKEVAL}. Set TRACKEVAL_HOME to its location."
        )
    patch_numpy_aliases(TRACKEVAL)
    copy_data()
    run_trackeval()
    collect()


if __name__ == "__main__":
    main()
