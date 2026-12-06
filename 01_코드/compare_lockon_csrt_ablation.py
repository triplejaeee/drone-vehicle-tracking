# lockon_csrt_ablation.py
# target_lockon_multimodel.py 의 락온 로직(TargetTracker)을 그대로 쓰되, 시각 추적기(CSRT) 사용 여부만 바꿔서 비교한다.
#   - "csrt" : target_lockon_multimodel.py 원본 동작 (검출 공백 시 CSRT로 계속 추적)
#   - "none" : CSRT 없음 (검출 공백 시 속도 기반 위치 예측만 사용 - 원본 코드의 fallback 경로)
#
# 정답(GT) 타깃: VisDrone-MOT val 의 자동차 궤적(id)을 타깃으로 삼는다.
#   - 시퀀스마다 길이 MIN_TRACK_LEN 이상인 궤적 TARGETS_PER_SEQUENCE 개를 무작위(SEED 고정)로 선택
#   - 클립 = 그 궤적이 처음~마지막 나타나는 프레임 구간
#   - 참조 이미지(TARGET) = 클립 첫 프레임에서 GT 박스로 자른 이미지
#   - 락온 박스가 GT 타깃 박스와 IoU >= 0.5 이면 "정상 락온"
#
# 공정성: YOLO(+ByteTrack)는 프레임당 한 번만 돌리고 그 결과를 두 모드가 함께 쓴다.
#         (락온 로직은 YOLO 결과에 영향을 주지 않으므로 검출 조건이 완전히 같다.)
#         FPS는 [YOLO 시간 + 모드별 락온 로직 시간]으로 계산한다.
#
# 측정 지표
#   락온 유지율        : 첫 정상 락온 이후, GT 타깃이 보이는 프레임 중 정상 락온인 비율
#   공백 구간 유지율   : 위 중에서 YOLO가 타깃을 못 잡은(검출 IoU<0.5) 프레임만의 유지율 (CSRT 효과가 드러나는 구간)
#   클립당 락온 해제   : 락온 상태 -> 해제(LOST) 로 바뀐 횟수 / 클립
#   오락온 프레임      : 락온 중이지만 박스가 GT 타깃과 어긋난 프레임 수 (다른 차로 옮겨 감)
#   유령 락온 프레임   : GT 타깃이 사라졌는데 락온을 유지하고 있는 프레임 수
#   FPS 변화율         : (FPS_csrt - FPS_none) / FPS_none
#
# 실행:  target_lockon_multimodel.py, visdrone_mot_eval.py 와 같은 폴더에서
#        python compare_lockon_csrt_ablation.py

from __future__ import annotations

import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

import target_lockon_multimodel as lk
from evaluate_visdrone_tracking import VAL_ROOT, find_sequences, list_images

# --------------------------- SETTINGS ---------------------------
MODEL_NAMES = ["M1"]                 # m1_test.MODELS 의 키. 여러 개 넣으면 모델마다 반복
EXCLUDE_SEQUENCES = {"uav0000086_00000_v"}
CAR_IDS = {4, 5, 6, 9}
TARGETS_PER_SEQUENCE = 3
MIN_TRACK_LEN = 100                  # 타깃 궤적 최소 프레임 수
MIN_COVERAGE = 0.8                   # (궤적 프레임 수 / 첫~끝 구간 길이) 최소값
MIN_TARGET_SIZE_PX = 24              # 타깃 박스 크기(sqrt(w*h)) 중앙값 최소값
SEED = 0
FPS_VIDEO = 30.0                     # VisDrone 시퀀스 프레임레이트 (MAX_LOST 계산용)
LOCK_IOU = 0.5
OUT_DIR = lk.OUT_DIR / "lockon_ablation"
# ----------------------------------------------------------------


# ------------------- 타깃 선택 (VisDrone GT) -------------------
def read_car_tracks(gt_file: Path):
    tracks = {}
    with gt_file.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            v = [float(x) for x in line.split(",")]
            if len(v) < 8 or v[4] <= 0 or v[5] <= 0 or v[6] == 0:
                continue
            if int(v[7]) not in CAR_IDS:
                continue
            tracks.setdefault(int(v[1]), {})[int(v[0])] = (
                v[2], v[3], v[2] + v[4], v[3] + v[5])
    return tracks


def select_targets(sequences):
    rng = random.Random(SEED)
    rows = []
    for seq_name, image_dir, gt_file in sequences:
        if seq_name in EXCLUDE_SEQUENCES:
            continue
        cands = []
        for tid, fr in sorted(read_car_tracks(gt_file).items()):
            frames = sorted(fr)
            span = frames[-1] - frames[0] + 1
            sizes = [np.sqrt((b[2] - b[0]) * (b[3] - b[1])) for b in fr.values()]
            if (len(frames) >= MIN_TRACK_LEN and len(frames) / span >= MIN_COVERAGE
                    and np.median(sizes) >= MIN_TARGET_SIZE_PX):
                cands.append((tid, frames[0], frames[-1], len(frames)))
        rng.shuffle(cands)
        for tid, first, last, n in cands[:TARGETS_PER_SEQUENCE]:
            rows.append({"sequence": seq_name, "target_id": tid,
                         "first_frame": first, "last_frame": last, "gt_frames": n})
        if not cands:
            print(f"[경고] {seq_name}: 조건에 맞는 타깃 궤적 없음")
    return pd.DataFrame(rows)


# ------------------- 락온 변형 -------------------
class TargetTrackerNoCSRT(lk.TargetTracker):
    """시각 추적기를 쓰지 않는 변형: 검출 공백 시 속도 예측(PREDICTED)만 사용."""

    def _init_visual_tracker(self, frame, box):
        self.visual_tracker = None
        return False


MODES = {"csrt": lk.TargetTracker, "none": TargetTrackerNoCSRT}


# ------------------- 지표 계산 (순수 함수) -------------------
def iou_one(box, gt_box):
    x1 = max(box[0], gt_box[0]); y1 = max(box[1], gt_box[1])
    x2 = min(box[2], gt_box[2]); y2 = min(box[3], gt_box[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    b = max(0.0, gt_box[2] - gt_box[0]) * max(0.0, gt_box[3] - gt_box[1])
    return inter / max(a + b - inter, 1e-9)


def first_correct(rec):
    idx = np.flatnonzero(rec["correct"])
    return int(idx[0]) if len(idx) else None


def clip_metrics(rec, start):
    """rec: 모드 하나의 프레임별 기록(dict of arrays). start 이후 프레임만 평가."""
    sl = slice(start, None)
    vis = rec["gt_vis"][sl]
    correct = rec["correct"][sl]
    locked = rec["locked"][sl]
    det_hit = rec["det_hit"][sl]
    gap = vis & ~det_hit
    prev = np.concatenate([[True], locked[:-1]])          # start 프레임은 락온 상태로 시작
    releases = int((prev & ~locked).sum())
    return {
        "eval_frames": int(vis.sum()),
        "hold_frames": int((correct & vis).sum()),
        "gap_frames": int(gap.sum()),
        "gap_hold_frames": int((correct & gap).sum()),
        "releases": releases,
        "wrong_lock_frames": int((locked & vis & ~correct).sum()),
        "ghost_lock_frames": int((locked & ~vis).sum()),
    }


# ------------------- 실행 -------------------
def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_clip(model_path, embedder, images, gt_tracks, row, tracker_cfg, device):
    tid, first, last = row["target_id"], row["first_frame"], row["last_frame"]
    gt = gt_tracks[tid]
    n = last - first + 1

    ref_frame = cv2.imread(str(images[first - 1]))
    x1, y1, x2, y2 = lk.clip_box(gt[first], ref_frame.shape)
    ref_crop = ref_frame[y1:y2, x1:x2].copy()

    model = YOLO(str(model_path))                     # 클립마다 새 ByteTrack 상태
    tts = {m: cls(embedder, ref_crop, FPS_VIDEO) for m, cls in MODES.items()}
    rec = {m: {k: np.zeros(n, dtype=bool) for k in ("gt_vis", "det_hit", "locked", "correct")}
           for m in MODES}
    yolo_s, upd_s = 0.0, {m: 0.0 for m in MODES}

    for i, f in enumerate(range(first, last + 1)):
        frame = cv2.imread(str(images[f - 1]))
        t0 = time.perf_counter()
        result = model.track(frame, persist=True, tracker=tracker_cfg, imgsz=lk.IMGSZ,
                             conf=lk.CONF, device=device, verbose=False)[0]
        sync()
        yolo_s += time.perf_counter() - t0

        gt_box = gt.get(f)
        det_hit = False
        if gt_box is not None and result.boxes is not None and len(result.boxes):
            dets = result.boxes.xyxy.detach().cpu().numpy()
            det_hit = max(iou_one(d, gt_box) for d in dets) >= LOCK_IOU

        for m, tt in tts.items():
            t0 = time.perf_counter()
            target = tt.update(result, frame, f)
            sync()
            upd_s[m] += time.perf_counter() - t0

            r = rec[m]
            r["gt_vis"][i] = gt_box is not None
            r["det_hit"][i] = det_hit
            r["locked"][i] = bool(tt.locked and target is not None
                                  and target.get("box") is not None)
            if r["locked"][i] and gt_box is not None:
                r["correct"][i] = iou_one(target["box"], gt_box) >= LOCK_IOU

    return rec, n, yolo_s, upd_s


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = 0 if torch.cuda.is_available() else "cpu"
    sequences = find_sequences(VAL_ROOT)
    targets = select_targets(sequences)
    targets.to_csv(OUT_DIR / "targets.csv", index=False, encoding="utf-8-sig")
    print(f"타깃 클립 {len(targets)}개 선택 (targets.csv 저장)")

    seq_info = {s[0]: s for s in sequences}
    tracks_cache, image_cache = {}, {}
    tracker_cfg = lk.create_tracker_config()
    embedder = lk.Embedder(device="cuda" if torch.cuda.is_available() else "cpu")

    # 전역 워밍업
    warm = YOLO(str(lk.MODELS[MODEL_NAMES[0]]))
    first_seq = seq_info[targets.iloc[0]["sequence"]]
    for p in list_images(first_seq[1])[:20]:
        warm.predict(cv2.imread(str(p)), imgsz=lk.IMGSZ, conf=lk.CONF,
                     device=device, verbose=False)
    sync()

    clip_rows, time_rows = [], []
    for model_name in MODEL_NAMES:
        for _, row in targets.iterrows():
            seq = row["sequence"]
            if seq not in tracks_cache:
                tracks_cache[seq] = read_car_tracks(seq_info[seq][2])
                image_cache[seq] = list_images(seq_info[seq][1])
            print(f"[{model_name}] {seq} target={row['target_id']} "
                  f"frames {row['first_frame']}-{row['last_frame']}")
            rec, n, yolo_s, upd_s = run_clip(
                lk.MODELS[model_name], embedder, image_cache[seq],
                tracks_cache[seq], row, tracker_cfg, device)

            starts = {m: first_correct(rec[m]) for m in MODES}
            acquired = all(s is not None for s in starts.values())
            start = max(starts.values()) if acquired else None
            for m in MODES:
                time_rows.append({"model": model_name, "mode": m, "frames": n,
                                  "yolo_s": yolo_s, "update_s": upd_s[m]})
                base = {"model": model_name, "mode": m, "sequence": seq,
                        "target_id": row["target_id"], "clip_frames": n,
                        "acquired": acquired}
                if acquired:
                    base.update(clip_metrics(rec[m], start))
                    base["lock_start_frame"] = int(row["first_frame"] + start)
                clip_rows.append(base)
            if not acquired:
                print("   -> 정상 락온 실패(어느 한 모드라도): 락온 유지 지표에서 제외")

    clips = pd.DataFrame(clip_rows)
    clips.to_csv(OUT_DIR / "lockon_clips.csv", index=False, encoding="utf-8-sig")

    ok = clips[clips.acquired]
    agg = ok.groupby(["model", "mode"]).agg(
        clips=("sequence", "count"), eval_frames=("eval_frames", "sum"),
        hold_frames=("hold_frames", "sum"), gap_frames=("gap_frames", "sum"),
        gap_hold_frames=("gap_hold_frames", "sum"), releases=("releases", "sum"),
        wrong_lock_frames=("wrong_lock_frames", "sum"),
        ghost_lock_frames=("ghost_lock_frames", "sum")).reset_index()
    agg["hold_rate"] = agg.hold_frames / agg.eval_frames.clip(lower=1)
    agg["gap_hold_rate"] = agg.gap_hold_frames / agg.gap_frames.clip(lower=1)
    agg["releases_per_clip"] = agg.releases / agg.clips

    tm = pd.DataFrame(time_rows).groupby(["model", "mode"]).sum().reset_index()
    tm["FPS"] = tm.frames / (tm.yolo_s + tm.update_s)
    tm["ms_yolo"] = tm.yolo_s / tm.frames * 1000
    tm["ms_lock_logic"] = tm.update_s / tm.frames * 1000
    summary = agg.merge(tm[["model", "mode", "FPS", "ms_yolo", "ms_lock_logic"]],
                        on=["model", "mode"])
    summary.to_csv(OUT_DIR / "lockon_summary.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\n=== CSRT 사용 여부 비교 ===")
    print(summary[["model", "mode", "clips", "eval_frames", "hold_rate", "gap_frames",
                   "gap_hold_rate", "releases_per_clip", "wrong_lock_frames",
                   "ghost_lock_frames", "FPS", "ms_lock_logic"]].round(3).to_string(index=False))
    for mdl, g in summary.groupby("model"):
        g = g.set_index("mode")
        if {"csrt", "none"} <= set(g.index):
            print(f"[{mdl}] FPS 변화율 (CSRT vs 없음): "
                  f"{(g.loc['csrt', 'FPS'] / g.loc['none', 'FPS'] - 1) * 100:+.1f}%")
    print(f"\n저장: {OUT_DIR}")


if __name__ == "__main__":
    main()
