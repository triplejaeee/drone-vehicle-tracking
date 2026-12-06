"""Central paths for this project, based on this file and not the shell's current folder."""
from __future__ import annotations

import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "02_실험결과"
RUNS_DIR = RESULTS_DIR / "runs"
OUTPUTS_DIR = RESULTS_DIR / "outputs"
INPUT_DIR = PROJECT_ROOT / "03_입력자료"
DATASET_DIR = PROJECT_ROOT / "04_파인튜닝_데이터셋"


def _env_path(variable: str, candidates: tuple[Path, ...]) -> Path:
    """Honor an explicit environment path; otherwise use the first existing layout."""
    raw = os.environ.get(variable)
    if raw:
        path = Path(os.path.expandvars(raw)).expanduser()
        return path if path.is_absolute() else PROJECT_ROOT / path
    return next((path for path in candidates if path.exists()), candidates[0])


VISDRONE_VAL_ROOT = _env_path(
    "VISDRONE_VAL_ROOT",
    (DATASET_DIR / "VisDrone2019-VID-val", PROJECT_ROOT / "VisDrone2019-VID-val", PROJECT_ROOT.parent / "VisDrone2019-VID-val"),
)
UAVDT_IMAGES_DIR = _env_path(
    "UAVDT_IMAGES_DIR",
    (DATASET_DIR / "UAV-benchmark-M", PROJECT_ROOT / "datasets" / "UAV-benchmark-M", PROJECT_ROOT.parent / "UAV-benchmark-M"),
)
UAVDT_GT_DIR = _env_path(
    "UAVDT_GT_DIR",
    (DATASET_DIR / "UAV-benchmark-MOTD_v1.0" / "UAV-benchmark-MOTD_v1.0" / "GT", DATASET_DIR / "UAV-benchmark-MOTD_v1.0" / "GT"),
)
TRACKEVAL_DIR = _env_path(
    "TRACKEVAL_HOME", (PROJECT_ROOT / "TrackEval", PROJECT_ROOT.parent / "TrackEval")
)
