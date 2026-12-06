# evaluate_visdrone_tracking.py
# Evaluate YOLO + ByteTrack models on VisDrone-MOT validation set.
# Outputs: MOTChallenge predictions, detection metrics, MOT metrics, FPS.
#
# Install:
#   pip install ultralytics opencv-python numpy pandas scipy motmetrics
#   pip install trackeval
#
# Expected dataset layouts (either is supported):
# A) VAL_ROOT/
#      sequences/<sequence_name>/img1/0000001.jpg
#      annotations/<sequence_name>.txt
# B) VAL_ROOT/
#      <sequence_name>/img1/0000001.jpg
#      <sequence_name>/gt/gt.txt
#
# VisDrone MOT annotation columns:
# frame, id, left, top, width, height, score, category, truncation, occlusion
#
# Default GT vehicle categories: 4(car), 5(van), 6(truck), 7(tricycle),
# 8(awning-tricycle), 9(bus), 10(motor). Change VEHICLE_CATEGORY_IDS if needed.
#
# IMPORTANT:
# - Predictions from each YOLO model are treated as one "vehicle" class.
# - Evaluate all frames in the val sequences; do not use the single-target
#   Re-ID/CSRT target-lock logic from target_lockon_multimodel.py for MOT metrics.
# - TrackEval HOTA is run separately using the exported MOTChallenge files.
#
from __future__ import annotations

import configparser
import csv
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
import motmetrics as mm


# --------------------------- USER SETTINGS ---------------------------

from project_paths import PROJECT_ROOT as PJ, RUNS_DIR as RUNS, OUTPUTS_DIR, VISDRONE_VAL_ROOT


# Set this to the extracted VisDrone-MOT val directory.
VAL_ROOT = VISDRONE_VAL_ROOT

MODELS = {
    "M1": RUNS / "compare" / "m1_visdrone" / "weights" / "best.pt",
    "M1_UAV": RUNS / "detect" / "m1_uav_combined" / "weights" / "best.pt",
    "M1_UAV_SONGDO": RUNS / "finetune" / "m1_uav_songdo" / "weights" / "best.pt",
}

OUT_DIR = OUTPUTS_DIR / "visdrone_mot_eval_car"   # 기존 결과와 분리
TRACKER_YAML = OUT_DIR / "bytetrack.yaml"

CONF = 0.10
IMGSZ = 736
IOU_THRESHOLD = 0.50
DEVICE = 0 if torch.cuda.is_available() else "cpu"

# Official VisDrone category IDs (1-based):
# 1 pedestrian, 2 people, 3 bicycle, 4 car, 5 van, 6 truck,
# 7 tricycle, 8 awning-tricycle, 9 bus, 10 motor
VEHICLE_CATEGORY_IDS = {4, 5, 6, 9}   # 승용/밴/트럭/버스 -> 하나의 car 클래스

# 이 category의 GT 박스(motor, tricycle, awning-tricycle 및 VisDrone ignore region=0) 위의
# 검출은 평가에서 제외한다 (evaluate_visdrone_detection.py 와 같은 기준).
IGNORE_CATEGORY_IDS = {0, 7, 8, 10}
IGNORE_IOA_THR = 0.5

# 자동차 GT가 없는 시퀀스는 평가에서 제외
EXCLUDE_SEQUENCES = {"uav0000086_00000_v"}

# Skip frames only for quick debugging. Keep 1 for final results.
FRAME_STRIDE = 1
MAX_FRAMES_PER_SEQUENCE = 0  # 0 = all frames

# If your images are stored under another folder name, add it here.
IMAGE_DIR_NAMES = ("img1", "sequences", "images")

# Set to True to create annotated preview videos (slower and larger).
SAVE_PREVIEW = False

# --------------------------------------------------------------------


def write_tracker_yaml(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join([
            "tracker_type: bytetrack",
            "track_high_thresh: 0.3",
            "track_low_thresh: 0.05",
            "new_track_thresh: 0.4",
            "track_buffer: 90",
            "match_thresh: 0.8",
            "fuse_score: True",
        ]),
        encoding="utf-8",
    )
    return str(path)


def natural_key(path: Path):
    return [int(x) if x.isdigit() else x.lower()
            for x in re.split(r"(\d+)", path.name)]


def find_sequences(root: Path):
    """Find sequence image folders and their matching VisDrone MOT GT files."""
    found = []

    # Layout A: sequences/<seq>/img1 and annotations/<seq>.txt
    seq_root_candidates = [root / "sequences", root]
    ann_root_candidates = [root / "annotations", root / "gt"]

    for seq_root in seq_root_candidates:
        if not seq_root.exists():
            continue
        for child in sorted([p for p in seq_root.iterdir() if p.is_dir()]):
            image_dir = child / "img1"
            if not image_dir.exists():
                image_dir = child
            images = list_images(image_dir)
            if not images:
                continue

            gt_candidates = [
                root / "annotations" / f"{child.name}.txt",
                root / "annotations" / child.name / "gt.txt",
                child / "gt" / "gt.txt",
                child / "gt.txt",
            ]
            gt_file = next((p for p in gt_candidates if p.exists()), None)
            if gt_file:
                found.append((child.name, image_dir, gt_file))

    # Avoid duplicate sequences discovered via root and root/sequences.
    unique = {}
    for item in found:
        unique[(item[0], str(item[1].resolve()))] = item
    found = list(unique.values())

    if not found:
        raise FileNotFoundError(
            f"Val sequence/annotation 구조를 찾지 못했습니다: {root}\n"
            "기대 구조 예시: sequences/SEQ/img1/*.jpg + annotations/SEQ.txt\n"
            "또는 SEQ/img1/*.jpg + SEQ/gt/gt.txt"
        )
    return sorted(found, key=lambda x: x[0])


def list_images(folder: Path):
    if not folder.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted([p for p in folder.iterdir()
                   if p.is_file() and p.suffix.lower() in exts],
                  key=natural_key)


def read_visdrone_gt(gt_file: Path):
    """Return {frame_number: [(id, xyxy, category)]}; frame numbers are 1-based."""
    result = {}
    with gt_file.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 8:
                raise ValueError(
                    f"GT 형식 오류: {gt_file}:{line_no} - {line}"
                )
            vals = [float(x) for x in parts]
            frame_id, track_id = int(vals[0]), int(vals[1])
            left, top, width, height = vals[2:6]
            category = int(vals[7])

            if category not in VEHICLE_CATEGORY_IDS or track_id < 0:
                continue
            if width <= 0 or height <= 0:
                continue

            box = (left, top, left + width, top + height)
            result.setdefault(frame_id, []).append((track_id, box, category))
    return result


def read_visdrone_ignore(gt_file: Path):
    """{frame: [xyxy]} - IGNORE_CATEGORY_IDS 에 해당하는 GT 박스."""
    result = {}
    with gt_file.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            v = [float(x) for x in line.split(",")]
            if len(v) < 8 or v[4] <= 0 or v[5] <= 0:
                continue
            if int(v[7]) in IGNORE_CATEGORY_IDS or v[6] == 0:
                result.setdefault(int(v[0]), []).append(
                    (v[2], v[3], v[2] + v[4], v[3] + v[5]))
    return result


def in_ignore_region(box, ignore_boxes):
    if not ignore_boxes:
        return False
    ign = np.asarray(ignore_boxes, dtype=np.float32)
    x1 = np.maximum(box[0], ign[:, 0]); y1 = np.maximum(box[1], ign[:, 1])
    x2 = np.minimum(box[2], ign[:, 2]); y2 = np.minimum(box[3], ign[:, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)
    return bool((inter / area).max() > IGNORE_IOA_THR)


def box_iou_matrix(gt_boxes, pred_boxes):
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return np.zeros((len(gt_boxes), len(pred_boxes)), dtype=np.float32)
    g = np.asarray(gt_boxes, dtype=np.float32)
    p = np.asarray(pred_boxes, dtype=np.float32)
    xx1 = np.maximum(g[:, None, 0], p[None, :, 0])
    yy1 = np.maximum(g[:, None, 1], p[None, :, 1])
    xx2 = np.minimum(g[:, None, 2], p[None, :, 2])
    yy2 = np.minimum(g[:, None, 3], p[None, :, 3])
    inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
    ga = np.maximum(0, g[:, 2] - g[:, 0]) * np.maximum(0, g[:, 3] - g[:, 1])
    pa = np.maximum(0, p[:, 2] - p[:, 0]) * np.maximum(0, p[:, 3] - p[:, 1])
    union = ga[:, None] + pa[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def detection_counts(gt_by_frame, pred_by_frame, frame_numbers, iou_thr):
    tp = fp = fn = 0
    for frame_no in frame_numbers:
        gt = gt_by_frame.get(frame_no, [])
        pred = pred_by_frame.get(frame_no, [])
        ious = box_iou_matrix([x[1] for x in gt], [x[1] for x in pred])
        if ious.size:
            cost = 1.0 - ious
            cost[ious < iou_thr] = 1e6
            rows, cols = linear_sum_assignment(cost)
            matches = sum(1 for r, c in zip(rows, cols) if ious[r, c] >= iou_thr)
        else:
            matches = 0
        tp += matches
        fn += len(gt) - matches
        fp += len(pred) - matches
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "TP": tp, "FP": fp, "FN": fn,
        "Precision@IoU50": precision,
        "Recall@IoU50": recall,
        "F1@IoU50": f1,
    }


def motmetrics_for_sequence(gt_by_frame, pred_by_frame, frame_numbers, iou_thr):
    acc = mm.MOTAccumulator(auto_id=False)
    for frame_no in frame_numbers:
        gt = gt_by_frame.get(frame_no, [])
        pred = pred_by_frame.get(frame_no, [])
        gt_ids = [x[0] for x in gt]
        pred_ids = [x[0] for x in pred]
        ious = box_iou_matrix([x[1] for x in gt], [x[1] for x in pred])
        distances = 1.0 - ious
        distances[ious < iou_thr] = np.nan
        acc.update(gt_ids, pred_ids, distances, frameid=frame_no)
    mh = mm.metrics.create()
    summary = mh.compute(
        acc,
        metrics=[
            "num_frames", "num_objects", "num_predictions", "num_matches",
            "num_misses", "num_false_positives", "num_switches",
            "num_fragmentations", "mota", "motp", "idf1", "idp", "idr",
        ],
        name="sequence",
    )
    return summary.iloc[0].to_dict()


def write_mot_file(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for frame_no, track_id, box, conf in rows:
            x1, y1, x2, y2 = box
            writer.writerow([
                frame_no, track_id, round(x1, 3), round(y1, 3),
                round(x2 - x1, 3), round(y2 - y1, 3),
                round(conf, 6), -1, -1, -1
            ])


def make_trackeval_gt(gt_root: Path, seq_name: str, image_dir: Path,
                      gt_by_frame, frame_count: int, width: int, height: int):
    seq_dir = gt_root / seq_name
    gt_dir = seq_dir / "gt"
    gt_dir.mkdir(parents=True, exist_ok=True)
    gt_rows = []
    for frame_no, objects in gt_by_frame.items():
        for track_id, box, _category in objects:
            x1, y1, x2, y2 = box
            gt_rows.append([
                frame_no, track_id, x1, y1, x2 - x1, y2 - y1,
                1, 1, 1
            ])
    with (gt_dir / "gt.txt").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(gt_rows)

    cfg = configparser.ConfigParser()
    cfg["Sequence"] = {
        "name": seq_name,
        "imDir": "img1",
        "frameRate": "30",
        "seqLength": str(frame_count),
        "imWidth": str(width),
        "imHeight": str(height),
        "imExt": ".jpg",
    }
    with (seq_dir / "seqinfo.ini").open("w", encoding="utf-8") as f:
        cfg.write(f)


def main():
    if not VAL_ROOT.exists():
        raise FileNotFoundError(f"VisDrone validation set not found: {VAL_ROOT}. Set VISDRONE_VAL_ROOT to the extracted validation folder.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tracker_yaml = write_tracker_yaml(TRACKER_YAML)
    sequences = [s for s in find_sequences(VAL_ROOT)
                 if s[0] not in EXCLUDE_SEQUENCES]

    active_models = {}
    for name, weight in MODELS.items():
        weight = Path(weight)
        if weight.exists():
            active_models[name] = weight
        else:
            print(f"[WARNING] {name} 가중치 없음: {weight}")
    if not active_models:
        raise FileNotFoundError("MODELS에 지정한 .pt 가중치가 하나도 없습니다.")

    print("Device:", DEVICE)
    print("Sequences:", [s[0] for s in sequences])
    print("Models:", list(active_models))

    all_summary_rows = []
    all_frame_rows = []

    # TrackEval-compatible GT tree and seqmap are generated once.
    trackeval_root = OUT_DIR / "trackeval_data"
    gt_root = trackeval_root / "gt" / "mot_challenge" / "VisDroneMOT-val"
    seqmap_dir = trackeval_root / "gt" / "mot_challenge" / "seqmaps"
    seqmap_dir.mkdir(parents=True, exist_ok=True)
    seq_names = [s[0] for s in sequences]
    with (seqmap_dir / "VisDroneMOT-val.txt").open("w", encoding="utf-8") as f:
        f.write("name\n" + "\n".join(seq_names) + "\n")

    for model_name, weight_path in active_models.items():
        print(f"\n========== {model_name} ==========")
        model_out = OUT_DIR / "trackers" / model_name
        model_out.mkdir(parents=True, exist_ok=True)

        model_totals = {
            "frames": 0, "det_total": 0, "inference_seconds": 0.0,
            "tp": 0, "fp": 0, "fn": 0,
        }
        model_seq_metrics = []

        for seq_name, image_dir, gt_file in sequences:
            print(f"[{model_name}] sequence={seq_name}")
            # Create a fresh YOLO instance per sequence so ByteTrack state does not
            # leak from the previous video sequence.
            model = YOLO(str(weight_path))
            images = list_images(image_dir)
            if not images:
                continue

            gt_by_frame = read_visdrone_gt(gt_file)
            ign_by_frame = read_visdrone_ignore(gt_file)
            first = cv2.imread(str(images[0]))
            if first is None:
                raise RuntimeError(f"이미지 읽기 실패: {images[0]}")
            height, width = first.shape[:2]

            # Detection 평가와 MOT 평가를 분리한다.
            # ID가 없는 검출도 Detection 지표에는 포함하고,
            # ID가 있는 검출만 ID 기반 MOT 지표에 포함한다.
            pred_by_frame = {}
            tracked_by_frame = {}
            mot_rows = []
            preview_writer = None
            if SAVE_PREVIEW:
                preview_path = OUT_DIR / "preview" / model_name / f"{seq_name}.mp4"
                preview_path.parent.mkdir(parents=True, exist_ok=True)
                preview_writer = cv2.VideoWriter(
                    str(preview_path), cv2.VideoWriter_fourcc(*"mp4v"),
                    30.0, (width, height)
                )

            elapsed = 0.0
            processed_frames = 0
            for image_index, image_path in enumerate(images, start=1):
                if FRAME_STRIDE > 1 and (image_index - 1) % FRAME_STRIDE != 0:
                    continue
                if MAX_FRAMES_PER_SEQUENCE and processed_frames >= MAX_FRAMES_PER_SEQUENCE:
                    break

                frame = cv2.imread(str(image_path))
                if frame is None:
                    print(f"[WARNING] 이미지 읽기 실패, 건너뜀: {image_path}")
                    continue

                t0 = time.perf_counter()
                result = model.track(
                    frame,
                    persist=True,
                    tracker=tracker_yaml,
                    imgsz=IMGSZ,
                    conf=CONF,
                    device=DEVICE,
                    verbose=False,
                )[0]
                # CUDA synchronization makes timing more representative.
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed += time.perf_counter() - t0
                processed_frames += 1

                frame_no = image_index
                detections = []
                tracked_detections = []
                boxes = result.boxes
                if boxes is not None and len(boxes) > 0:
                    xyxys = boxes.xyxy.detach().cpu().numpy()
                    confs = boxes.conf.detach().cpu().numpy()
                    ids = boxes.id

                    # boxes.id가 None이면 검출은 됐지만 추적 ID가 할당되지 않은 상태.
                    # 이 검출은 Detection 지표에는 포함하되 ID 기반 MOT 지표에서는 제외한다.
                    if ids is None:
                        track_ids = [None] * len(xyxys)
                    else:
                        track_ids = ids.detach().cpu().numpy().astype(int)

                    for box, tid, score in zip(xyxys, track_ids, confs):
                        x1, y1, x2, y2 = map(float, box)
                        if x2 <= x1 or y2 <= y1:
                            continue

                        box_xyxy = (x1, y1, x2, y2)
                        if in_ignore_region(box_xyxy, ign_by_frame.get(frame_no)):
                            continue
                        # Detection 평가는 ID 유무와 관계없이 모든 YOLO 검출을 사용.
                        detections.append(
                            (int(tid) if tid is not None else -1, box_xyxy, float(score))
                        )

                        # MOT 평가는 실제 ByteTrack ID가 존재하는 검출만 사용.
                        if tid is not None:
                            tracked_detections.append(
                                (int(tid), box_xyxy, float(score))
                            )
                            mot_rows.append(
                                (frame_no, int(tid), box_xyxy, float(score))
                            )

                pred_by_frame[frame_no] = detections
                tracked_by_frame[frame_no] = tracked_detections
                if SAVE_PREVIEW and preview_writer is not None:
                    preview = result.plot()
                    preview_writer.write(preview)

                all_frame_rows.append({
                    "model": model_name, "sequence": seq_name,
                    "frame": frame_no, "gt_objects": len(gt_by_frame.get(frame_no, [])),
                    "pred_objects": len(detections),
                })

            if preview_writer is not None:
                preview_writer.release()

            frame_numbers = list(range(1, len(images) + 1))
            if FRAME_STRIDE > 1:
                frame_numbers = [n for n in frame_numbers if (n - 1) % FRAME_STRIDE == 0]
            if MAX_FRAMES_PER_SEQUENCE:
                frame_numbers = frame_numbers[:MAX_FRAMES_PER_SEQUENCE]

            det_metrics = detection_counts(
                gt_by_frame, pred_by_frame, frame_numbers, IOU_THRESHOLD
            )
            mot_metrics = motmetrics_for_sequence(
                gt_by_frame, tracked_by_frame, frame_numbers, IOU_THRESHOLD
            )

            # Export tracker result in MOTChallenge 10-column format.
            write_mot_file(model_out / f"{seq_name}.txt", mot_rows)

            # Export TrackEval-compatible GT sequence.
            make_trackeval_gt(
                gt_root, seq_name, image_dir, gt_by_frame,
                len(images), width, height
            )

            fps = processed_frames / elapsed if elapsed > 0 else 0.0
            row = {
                "model": model_name, "sequence": seq_name,
                "frames": processed_frames, "FPS": fps,
                "avg_inference_ms": (elapsed / processed_frames * 1000)
                    if processed_frames else 0.0,
                **det_metrics,
                "IDSW": mot_metrics.get("num_switches", np.nan),
                "IDF1_motmetrics": mot_metrics.get("idf1", np.nan),
                "MOTA": mot_metrics.get("mota", np.nan),
                "MOTP": mot_metrics.get("motp", np.nan),
                "Fragmentation": mot_metrics.get("num_fragmentations", np.nan),
                "GT_objects": mot_metrics.get("num_objects", np.nan),
                "matches": mot_metrics.get("num_matches", np.nan),
                "misses": mot_metrics.get("num_misses", np.nan),
                "false_positives": mot_metrics.get("num_false_positives", np.nan),
            }
            all_summary_rows.append(row)
            model_seq_metrics.append(row)

            model_totals["frames"] += processed_frames
            model_totals["inference_seconds"] += elapsed
            model_totals["tp"] += det_metrics["TP"]
            model_totals["fp"] += det_metrics["FP"]
            model_totals["fn"] += det_metrics["FN"]

            print(
                f"  frames={processed_frames}, FPS={fps:.2f}, "
                f"P={det_metrics['Precision@IoU50']:.4f}, "
                f"R={det_metrics['Recall@IoU50']:.4f}, "
                f"IDSW={row['IDSW']}, IDF1={row['IDF1_motmetrics']:.4f}, "
                f"MOTA={row['MOTA']:.4f}, Frag={row['Fragmentation']}"
            )

        # Per-model aggregate detection metrics (micro average).
        tp, fp, fn = model_totals["tp"], model_totals["fp"], model_totals["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        all_summary_rows.append({
            "model": model_name, "sequence": "ALL_SEQUENCES",
            "frames": model_totals["frames"],
            "FPS": model_totals["frames"] / model_totals["inference_seconds"]
                if model_totals["inference_seconds"] else 0.0,
            "avg_inference_ms": model_totals["inference_seconds"] /
                max(model_totals["frames"], 1) * 1000,
            "TP": tp, "FP": fp, "FN": fn,
            "Precision@IoU50": precision, "Recall@IoU50": recall,
            "F1@IoU50": f1,
        })

    summary_path = OUT_DIR / "metrics_by_sequence.csv"
    pd.DataFrame(all_summary_rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(all_frame_rows).to_csv(
        OUT_DIR / "frame_counts.csv", index=False, encoding="utf-8-sig"
    )

    # Write TrackEval folder metadata and instructions.
    readme = OUT_DIR / "TRACK_EVAL_README.txt"
    readme.write_text(
        f"""TrackEval 실행 안내

1) TrackEval 저장소를 clone하고 설치:
   git clone https://github.com/JonathonLuiten/TrackEval.git
   cd TrackEval
   pip install -r requirements.txt

2) 이 스크립트가 생성한 폴더를 TrackEval 기본 구조로 복사:
   {trackeval_root / 'gt' / 'mot_challenge' / 'VisDroneMOT-val'}
     -> TrackEval/data/gt/mot_challenge/VisDroneMOT-val

   {trackeval_root / 'gt' / 'mot_challenge' / 'seqmaps' / 'VisDroneMOT-val.txt'}
     -> TrackEval/data/gt/mot_challenge/seqmaps/VisDroneMOT-val.txt

   각 모델 예측 파일:
   {OUT_DIR / 'trackers' / '<MODEL_NAME>'}
     -> TrackEval/data/trackers/mot_challenge/VisDroneMOT-val/<MODEL_NAME>/data

   위 예측 폴더 안에 sequence별 <sequence_name>.txt 파일이 있어야 합니다.

3) TrackEval 실행 예시 (TrackEval 폴더에서):
   python scripts/run_mot_challenge.py
     --BENCHMARK VisDroneMOT
     --SPLIT_TO_EVAL val
     --TRACKERS_TO_EVAL M1 M1_UAV M1_UAV_SONGDO
     --METRICS HOTA CLEAR Identity
     --DO_PREPROC False

주의:
- TrackEval 버전에 따라 CLI 옵션/폴더 인자가 조금 다를 수 있으므로
  `python scripts/run_mot_challenge.py --help`로 확인하세요.
- HOTA는 TrackEval 결과의 HOTA 열을 사용하세요.
- CLEAR의 Frag, IDSW와 Identity의 IDF1도 TrackEval 결과를 최종 보고값으로
  사용하는 것을 권장합니다.
- 이 스크립트의 IDF1/MOTA/IDSW/Fragmentation(motmetrics)은 교차 확인용입니다.
- GT는 VisDrone의 차량 category만 남기고 모든 GT class를 class 1로 통합합니다.
- 모델의 모든 검출 결과도 동일한 단일 vehicle class로 평가합니다.
- GT category filter가 연구 목적과 맞는지 확인하세요.
""",
        encoding="utf-8",
    )

    print("\n========== 완료 ==========")
    print("요약 CSV:", summary_path)
    print("프레임 CSV:", OUT_DIR / "frame_counts.csv")
    print("MOT predictions:", OUT_DIR / "trackers")
    print("TrackEval 안내:", readme)
    print("\n중요: HOTA는 TRACK_EVAL_README.txt 안내에 따라 TrackEval로 실행하세요.")


if __name__ == "__main__":
    main()