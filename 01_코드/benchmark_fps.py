# benchmark_fps.py
# 모델 3종의 FPS를 공정하게 재측정한다.
#   - 워밍업(측정 제외), 같은 프레임으로 반복 측정
#   - 반복마다 모델 실행 순서를 돌려서 GPU 온도/클럭 영향이 한 모델에 몰리지 않게 함
#   - 모델 사이에 쿨다운, GPU 상태(온도/클럭/전력) 기록
#   - detect(검출만) / track(검출+ByteTrack) 두 모드를 따로 측정
# evaluate_visdrone_tracking.py 와 같은 폴더에서 실행:  python benchmark_fps.py

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import cv2
import pandas as pd
import torch
from ultralytics import YOLO

from evaluate_visdrone_tracking import (
    DEVICE, IMGSZ, MODELS, OUT_DIR, TRACKER_YAML, VAL_ROOT,
    find_sequences, list_images, write_tracker_yaml,
)

# --------------------------- SETTINGS ---------------------------
SEQUENCES = ["uav0000117_02622_v", "uav0000182_00000_v"]  # 보통 밀도 / 고밀도 시퀀스
N_FRAMES = 150          # 시퀀스당 사용할 연속 프레임 수 (메모리에 미리 올림)
WARMUP_FRAMES = 30      # 전역 워밍업
SETUP_FRAMES = 5        # 시퀀스마다 측정 제외(트래커/predictor 초기화)
REPEATS = 3
COOLDOWN_SEC = 15
CONF = 0.10
MODES = ("detect", "track")
OUT_CSV = OUT_DIR / "fps_runs.csv"
SUMMARY_CSV = OUT_DIR / "fps_summary.csv"
# ----------------------------------------------------------------


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def gpu_state():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,power.draw",
             "--format=csv,noheader,nounits"], text=True, timeout=5).strip()
        t, c, p = [x.strip() for x in out.splitlines()[0].split(",")]
        return float(t), float(c), p
    except Exception:
        return float("nan"), float("nan"), ""


def load_frames():
    seqs = {s[0]: s for s in find_sequences(VAL_ROOT)}
    data = []
    for name in SEQUENCES:
        _, image_dir, _ = seqs[name]
        imgs = list_images(image_dir)[:N_FRAMES]
        frames = [cv2.imread(str(p)) for p in imgs]
        data.append((name, [f for f in frames if f is not None]))
        print(f"프레임 로드: {name} {len(data[-1][1])}장")
    return data


def run_once(weight, mode, data, tracker_yaml):
    timed_frames, seconds = 0, 0.0
    model = None
    for _, frames in data:
        model = YOLO(str(weight))        # 시퀀스마다 새로 만들어 트래커 상태 초기화
        for i, fr in enumerate(frames):
            t0 = time.perf_counter()
            if mode == "track":
                model.track(fr, persist=True, tracker=tracker_yaml, imgsz=IMGSZ,
                            conf=CONF, device=DEVICE, verbose=False)
            else:
                model.predict(fr, imgsz=IMGSZ, conf=CONF, device=DEVICE, verbose=False)
            sync()
            dt = time.perf_counter() - t0
            if i >= SETUP_FRAMES:
                seconds += dt
                timed_frames += 1
    return timed_frames / seconds, seconds / timed_frames * 1000


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tracker_yaml = write_tracker_yaml(TRACKER_YAML)
    models = {n: Path(w) for n, w in MODELS.items() if Path(w).exists()}
    names = list(models)
    data = load_frames()

    # 전역 워밍업 (CUDA/cuDNN 초기화, GPU 클럭 올리기)
    warm = YOLO(str(models[names[0]]))
    for fr in data[0][1][:WARMUP_FRAMES]:
        warm.predict(fr, imgsz=IMGSZ, conf=CONF, device=DEVICE, verbose=False)
    sync()

    rows = []
    for rep in range(REPEATS):
        order = names[rep % len(names):] + names[:rep % len(names)]
        for mode in MODES:
            for pos, name in enumerate(order):
                fps, ms = run_once(models[name], mode, data, tracker_yaml)
                temp, clk, power = gpu_state()
                rows.append({"repeat": rep + 1, "order_pos": pos + 1, "mode": mode,
                             "model": name, "FPS": fps, "ms_per_frame": ms,
                             "gpu_temp_C": temp, "sm_clock_MHz": clk,
                             "power_W": power})
                print(f"[rep {rep + 1}] {mode:6s} {name:14s} "
                      f"FPS={fps:6.2f}  {ms:5.1f} ms  temp={temp}C clk={clk}MHz")
                time.sleep(COOLDOWN_SEC)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    summ = (df.groupby(["mode", "model"])["FPS"]
              .agg(median="median", min="min", max="max").reset_index())
    base = summ[summ.model == names[0]].set_index("mode")["median"]
    summ["vs_" + names[0] + "_%"] = [
        (r["median"] / base[r["mode"]] - 1) * 100 for _, r in summ.iterrows()]
    summ.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print("\n=== FPS 요약 (반복 중앙값) ===")
    print(summ.round(2).to_string(index=False))
    print(f"\n저장: {SUMMARY_CSV}\n      {OUT_CSV}")


if __name__ == "__main__":
    main()
