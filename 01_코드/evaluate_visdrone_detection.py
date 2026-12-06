# evaluate_visdrone_detection.py
# evaluate_visdrone_tracking.py 와 같은 폴더에 두고 실행하세요.
#   python evaluate_visdrone_detection.py
#
# 목적 (트래커 없이 순수 검출기 성능만 평가):
#   1) mAP50 (단일 "vehicle" 클래스, COCO식 101점 보간) - 전체 합산 + 시퀀스별
#   2) 신뢰도 기준별 Precision/Recall (0.10 / 0.25 / 0.40 / 0.50)
#   3) GT 박스 크기(sqrt(w*h) px)별 Recall  -> M1_UAV가 왜 Recall이 낮은지 확인
#   4) 시퀀스별 GT 크기 분포 -> 086번 시퀀스가 왜 검출이 안 되는지 확인
#   5) 평가 기준: 승용/밴/트럭/버스(4,5,6,9)를 하나의 'car' 클래스로 통합 (GT_SETS에서 변경 가능)
#
# 설정(MODELS, VAL_ROOT, IMGSZ, OUT_DIR, DEVICE)은 evaluate_visdrone_tracking.py 것을 그대로 씁니다.

from __future__ import annotations

import pickle
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from evaluate_visdrone_tracking import (
    DEVICE, IMGSZ, MODELS, OUT_DIR, VAL_ROOT, find_sequences, list_images,
)

# --------------------------- SETTINGS ---------------------------
PRED_CONF = 0.001            # mAP용: 낮은 신뢰도까지 전부 수집
PRED_IOU_NMS = 0.6
MAX_DET = 300
IOU_THR = 0.50
CONF_POINTS = [0.001, 0.10, 0.25, 0.40, 0.50]   # Precision/Recall 보고용 기준
SIZE_BINS = [0, 16, 32, 64, float("inf")]        # sqrt(w*h) px
SIZE_LABELS = ["<16", "16-32", "32-64", ">=64"]

# 평가할 GT 구성. 안에 든 VisDrone category를 전부 하나의 클래스로 합쳐서 평가한다.
GT_SETS = {
    "car(4,5,6,9)": {4, 5, 6, 9},          # 주 평가: 모든 자동차를 1개 클래스로
    # "veh(4-10)": {4, 5, 6, 7, 8, 9, 10}, # 참고용: motor/tricycle까지 포함하려면 주석 해제
}
MAIN_SET = next(iter(GT_SETS))

# GT_SET에 포함되지 않은 이 category(tricycle, awning-tricycle, motor)의 GT 박스는
# ignore region으로 취급: 그 위의 검출을 FP로 세지 않는다.
# (모델이 motor까지 'vehicle'로 학습됐다면 car 평가에서 불공정하게 FP가 늘어나는 것을 방지)
# 끄려면 빈 집합 set() 으로.
IGNORE_OTHER_VEHICLE_CATEGORIES = {7, 8, 10}

# 해당 기준의 GT가 0개인 시퀀스(예: 086)는 평가에서 제외
SKIP_SEQUENCES_WITHOUT_GT = True

# VisDrone GT에서 score==0 인 행(평가 제외 표시)을 ignore region으로 취급할지
IGNORE_SCORE0 = True
# 이미 돌린 예측을 재사용 (가중치/IMGSZ를 바꿨다면 캐시 파일을 지우세요)
USE_CACHE = True

DET_DIR = OUT_DIR / "det_eval"
# ----------------------------------------------------------------


# ----------------------------- GT -----------------------------
def read_gt_rows(gt_file: Path):
    """[(frame, (x1,y1,x2,y2), score, category)] - 필터링 없이 전부."""
    rows = []
    with gt_file.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            v = [float(x) for x in line.split(",")]
            if len(v) < 8 or v[4] <= 0 or v[5] <= 0:
                continue
            rows.append((int(v[0]), (v[2], v[3], v[2] + v[4], v[3] + v[5]),
                         v[6], int(v[7])))
    return rows


def build_gt(rows, vehicle_ids):
    gt, ign, n_score0_vehicle = {}, {}, 0
    for frame, box, score, cat in rows:
        is_ignore = (cat == 0) or (IGNORE_SCORE0 and score == 0)
        if is_ignore:
            if cat in vehicle_ids:
                n_score0_vehicle += 1
            ign.setdefault(frame, []).append(box)
        elif cat in vehicle_ids:
            gt.setdefault(frame, []).append(box)
        elif cat in IGNORE_OTHER_VEHICLE_CATEGORIES:
            ign.setdefault(frame, []).append(box)
    return gt, ign, n_score0_vehicle


# --------------------------- matching ---------------------------
def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ba = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ba[None, :] - inter, 1e-9)


def ioa_with_ignore(det_box, ign_boxes):
    """검출 박스 면적 대비 ignore region과 겹친 비율의 최댓값."""
    ign = np.asarray(ign_boxes, dtype=np.float32)
    x1 = np.maximum(det_box[0], ign[:, 0])
    y1 = np.maximum(det_box[1], ign[:, 1])
    x2 = np.minimum(det_box[2], ign[:, 2])
    y2 = np.minimum(det_box[3], ign[:, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area = max((det_box[2] - det_box[0]) * (det_box[3] - det_box[1]), 1e-9)
    return float((inter / area).max())


def match_sequence(preds, gt, ign, n_frames):
    """신뢰도 내림차순 greedy 매칭 (COCO/VisDrone 방식).

    prefix-consistent: 어떤 신뢰도 t 이상의 검출만 남겨도 매칭 결과가 같으므로
    GT마다 '매칭된 검출의 conf'만 저장하면 임의의 t에서 Recall을 구할 수 있다.
    return: det_conf, det_tp, gt_matched_conf, gt_size
    """
    det_conf, det_tp, gt_mconf, gt_size = [], [], [], []
    for fr in range(1, n_frames + 1):
        boxes, confs = preds.get(fr, (np.zeros((0, 4)), np.zeros(0)))
        g = gt.get(fr, [])
        ious = iou_matrix(g, boxes)
        taken = np.zeros(len(g), dtype=bool)
        mconf = np.full(len(g), -1.0)
        ign_boxes = ign.get(fr, [])
        for j in range(len(boxes)):
            hit = False
            if len(g):
                cand = np.where(taken, -1.0, ious[:, j])
                i = int(cand.argmax())
                if cand[i] >= IOU_THR:
                    taken[i] = True
                    mconf[i] = confs[j]
                    hit = True
            if hit:
                det_conf.append(confs[j]); det_tp.append(1)
            else:
                if ign_boxes and ioa_with_ignore(boxes[j], ign_boxes) > 0.5:
                    continue  # ignore region 안의 오검출은 FP로 세지 않음
                det_conf.append(confs[j]); det_tp.append(0)
        gt_mconf.extend(mconf.tolist())
        gt_size.extend([float(np.sqrt((b[2] - b[0]) * (b[3] - b[1]))) for b in g])
    return (np.asarray(det_conf), np.asarray(det_tp),
            np.asarray(gt_mconf), np.asarray(gt_size))


def ap101(conf, tp, n_gt):
    if n_gt == 0 or len(conf) == 0:
        return 0.0
    o = np.argsort(-conf, kind="stable")
    tp = tp[o]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    # COCO 방식: 도달한 최대 Recall보다 큰 Recall 구간의 Precision은 0.
    # (np.interp로 (1.0, 0.0)까지 선형 보간하면 Recall이 낮은 모델의 AP가 부풀려짐)
    mrec = np.concatenate([[0.0], rec])
    mpre = np.concatenate([[1.0], prec])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    idx = np.searchsorted(mrec, x, side="left")
    q = np.zeros_like(x)
    ok = idx < len(mpre)
    q[ok] = mpre[idx[ok]]
    return float(q.mean())


def pr_at(conf, tp, gt_mconf, t):
    keep = conf >= t
    tp_n = int(tp[keep].sum())
    fp_n = int(keep.sum()) - tp_n
    n_gt = len(gt_mconf)
    rec_n = int((gt_mconf >= t).sum())
    p = tp_n / (tp_n + fp_n) if tp_n + fp_n else 0.0
    r = rec_n / n_gt if n_gt else 0.0
    return p, r


# --------------------------- inference ---------------------------
def collect_predictions(model_name, weight, sequences):
    cache = DET_DIR / f"pred_cache_{model_name}_imgsz{IMGSZ}.pkl"
    if USE_CACHE and cache.exists():
        print(f"[{model_name}] 캐시 사용: {cache.name}")
        return pickle.loads(cache.read_bytes())

    model = YOLO(str(weight))
    print(f"[{model_name}] model.names = {model.names}")
    out = {}
    for seq_name, image_dir, _ in sequences:
        images = list_images(image_dir)
        preds = {}
        t0 = time.perf_counter()
        for idx, p in enumerate(images, 1):
            frame = cv2.imread(str(p))
            if frame is None:
                continue
            r = model.predict(frame, imgsz=IMGSZ, conf=PRED_CONF, iou=PRED_IOU_NMS,
                              max_det=MAX_DET, device=DEVICE, verbose=False)[0]
            if r.boxes is None or len(r.boxes) == 0:
                continue
            b = r.boxes.xyxy.detach().cpu().numpy()
            c = r.boxes.conf.detach().cpu().numpy()
            o = np.argsort(-c, kind="stable")
            preds[idx] = (b[o], c[o])
        out[seq_name] = (len(images), preds)
        print(f"[{model_name}] {seq_name}: {len(images)} frames, "
              f"{time.perf_counter() - t0:.1f}s")
    DET_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(out))
    return out


# ----------------------------- main -----------------------------
def main():
    DET_DIR.mkdir(parents=True, exist_ok=True)
    sequences = find_sequences(VAL_ROOT)
    gt_rows = {s[0]: read_gt_rows(s[2]) for s in sequences}
    models = {n: Path(w) for n, w in MODELS.items() if Path(w).exists()}
    if not models:
        raise FileNotFoundError("MODELS 가중치가 없습니다.")

    # ---- GT 크기 분포 (모델과 무관) ----
    size_rows = []
    for set_name, ids in GT_SETS.items():
        for seq_name, rows in gt_rows.items():
            gt, _, n0 = build_gt(rows, ids)
            sizes = np.array([np.sqrt((b[2] - b[0]) * (b[3] - b[1]))
                              for bs in gt.values() for b in bs])
            row = {"gt_set": set_name, "sequence": seq_name, "GT_objects": len(sizes),
                   "median_size_px": float(np.median(sizes)) if len(sizes) else 0.0,
                   "score0_vehicle_rows_ignored": n0}
            hist = np.histogram(sizes, bins=SIZE_BINS)[0] if len(sizes) else [0] * 4
            for lab, h in zip(SIZE_LABELS, hist):
                row[f"share_{lab}"] = h / len(sizes) if len(sizes) else 0.0
            size_rows.append(row)
    pd.DataFrame(size_rows).to_csv(DET_DIR / "gt_size_by_sequence.csv",
                                   index=False, encoding="utf-8-sig")

    map_rows, pr_rows, size_recall_rows = [], [], []
    for model_name, weight in models.items():
        preds_all = collect_predictions(model_name, weight, sequences)
        for set_name, ids in GT_SETS.items():
            pooled = {"conf": [], "tp": [], "mconf": [], "size": []}
            for seq_name, _, _ in sequences:
                n_frames, preds = preds_all[seq_name]
                gt, ign, _ = build_gt(gt_rows[seq_name], ids)
                if SKIP_SEQUENCES_WITHOUT_GT and not any(gt.values()):
                    if model_name == next(iter(models)):
                        print(f"[{set_name}] GT 0개 -> 제외: {seq_name}")
                    continue
                dc, dt, gm, gs = match_sequence(preds, gt, ign, n_frames)
                map_rows.append({
                    "model": model_name, "gt_set": set_name, "sequence": seq_name,
                    "GT_objects": len(gm), "AP50": ap101(dc, dt, len(gm)),
                })
                for k, v in zip(pooled, (dc, dt, gm, gs)):
                    pooled[k].append(v)
            conf = np.concatenate(pooled["conf"]); tp = np.concatenate(pooled["tp"])
            mconf = np.concatenate(pooled["mconf"]); size = np.concatenate(pooled["size"])

            map_rows.append({"model": model_name, "gt_set": set_name,
                             "sequence": "ALL_POOLED", "GT_objects": len(mconf),
                             "AP50": ap101(conf, tp, len(mconf))})
            for t in CONF_POINTS:
                p, r = pr_at(conf, tp, mconf, t)
                pr_rows.append({"model": model_name, "gt_set": set_name,
                                "conf_thr": t, "Precision": p, "Recall": r})
            bins = np.digitize(size, SIZE_BINS[1:-1])  # 0..3
            for bi, lab in enumerate(SIZE_LABELS):
                sel = bins == bi
                row = {"model": model_name, "gt_set": set_name,
                       "size_bin_px": lab, "GT_objects": int(sel.sum())}
                for t in CONF_POINTS:
                    row[f"Recall@{t}"] = (float((mconf[sel] >= t).mean())
                                          if sel.any() else float("nan"))
                size_recall_rows.append(row)

    map_df = pd.DataFrame(map_rows)
    pr_df = pd.DataFrame(pr_rows)
    sz_df = pd.DataFrame(size_recall_rows)
    map_df.to_csv(DET_DIR / "map50_by_sequence.csv", index=False, encoding="utf-8-sig")
    pr_df.to_csv(DET_DIR / "pr_at_conf.csv", index=False, encoding="utf-8-sig")
    sz_df.to_csv(DET_DIR / "recall_by_gt_size.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print("\n=== mAP50 (전체 합산) ===")
    print(map_df[map_df.sequence == "ALL_POOLED"]
          .pivot(index="model", columns="gt_set", values="AP50").round(4))
    print(f"\n=== 시퀀스별 AP50 ({MAIN_SET}) ===")
    print(map_df[(map_df.gt_set == MAIN_SET) & (map_df.sequence != "ALL_POOLED")]
          .pivot(index="sequence", columns="model", values="AP50").round(3))
    print(f"\n=== 신뢰도별 Precision/Recall ({MAIN_SET}) ===")
    print(pr_df[pr_df.gt_set == MAIN_SET].round(4).to_string(index=False))
    print(f"\n=== GT 크기별 Recall ({MAIN_SET}) ===")
    print(sz_df[sz_df.gt_set == MAIN_SET].round(3).to_string(index=False))
    print(f"\n=== 시퀀스별 GT 크기 ({MAIN_SET}) ===")
    sz = pd.DataFrame(size_rows)
    print(sz[sz.gt_set == MAIN_SET].round(3).to_string(index=False))
    print(f"\n저장 위치: {DET_DIR}")


if __name__ == "__main__":
    main()