# compare_models.py
# TARGET.JPG 기반 차량 락온 + 검출 공백 시 시각 추적 + 재검출 시 검증
#
# 핵심 동작
# 1) TARGET 이미지로 목표 차량의 외형 특징을 생성
# 2) M1 YOLO 검출 + ByteTrack ID를 사용해 최초 락온
# 3) 락온 후에는 OpenCV CSRT/KCF 추적기로 매 프레임 목표 영역 추적
# 4) YOLO가 목표 차량을 놓쳐도 시각 추적을 유지
# 5) YOLO 검출이 다시 나타나면 위치/외형 유사도로 기존 목표와 재연결
# 6) 확신이 낮으면 다른 차량으로 임의 전환하지 않고 UNCERTAIN 상태 표시
#
# 참고:
# - pip install ultralytics opencv-contrib-python torchvision
# - OpenCV 버전에 따라 CSRT/KCF 생성 API가 다를 수 있어 호환 함수를 포함함.
# - 현재 Re-ID는 ImageNet 사전학습 ResNet18 특징을 사용합니다.
#   항공 차량에 특화된 Re-ID 모델은 아니므로 실제 영상으로 검증하세요.

import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from ultralytics import YOLO
from project_paths import PROJECT_ROOT, RUNS_DIR, INPUT_DIR, OUTPUTS_DIR, CODE_DIR, RESULTS_DIR


# ---------------------------------------------------------------------
# 0. 설정
# ---------------------------------------------------------------------
PJ = PROJECT_ROOT

VIDEO_DIR = INPUT_DIR / "DV"
VIDEO_NAME = "1 (2).mp4"
REF_DIR = INPUT_DIR / "ref"
OUT_DIR = OUTPUTS_DIR

VIDEO = VIDEO_DIR / VIDEO_NAME
REF_IMAGE = REF_DIR / f"{VIDEO.stem}_target.jpg"  # 사용자가 지정한 타겟 이미지
WEIGHTS = RESULTS_DIR / "VisDrone_기본모델_검증결과" / "weights" / "best.pt"

OUT_VIDEO = OUT_DIR / f"{VIDEO.stem}_m1_reid_visual_tracking.mp4"
OUT_CSV = OUT_DIR / f"{VIDEO.stem}_m1_reid_visual_tracking.csv"

CONF = 0.10
IMGSZ = 640
MAX_FRAMES = 100000
SHOW = True
PANEL_W = 1280

USE_TRACKER = True
TRACKER_TYPE = "bytetrack"  # bytetrack 또는 botsort
TRACKER_YAML = CODE_DIR / "bytetrack_config.yaml"

# 최초 락온 조건
MATCH_THRESH = 0.80
MATCH_MARGIN = 0.08
CONFIRM_FRAMES = 3

# 재연결 조건: 기존 0.45 단독 기준보다 보수적으로 시작
REID_THRESH = 0.75
REID_MARGIN = 0.12
MAX_RECONNECT_DISTANCE = 90.0

# 검출 공백 허용 시간. 영상 FPS를 기준으로 프레임 수로 변환
MAX_LOST_SECONDS = 5.0

# Re-ID 점수 비중. 특징 임베딩만 사용하며 HSV 색상 히스토그램은 사용하지 않음.
# ImageNet ResNet18은 항공 차량 전용 모델이 아니라 baseline입니다.
W_EMB = 1.0

# 시각 추적기: "CSRT" 또는 "KCF"
# CSRT는 일반적으로 더 견고하지만 KCF보다 느릴 수 있음.
VISUAL_TRACKER = "CSRT"

# YOLO 재검출 후보를 기존 목표와 연결할 때 허용하는 박스 크기 비율
MIN_BOX_SCALE = 0.35
MAX_BOX_SCALE = 2.8

# Debug
DEBUG_SCORES = True


# ---------------------------------------------------------------------
# 1. Tracker 설정 및 호환 함수
# ---------------------------------------------------------------------
def create_tracker_config():
    TRACKER_YAML.write_text(
        """
tracker_type: bytetrack
track_high_thresh: 0.3
track_low_thresh: 0.05
new_track_thresh: 0.4
track_buffer: 90
match_thresh: 0.8
fuse_score: True
""".strip(),
        encoding="utf-8",
    )
    return str(TRACKER_YAML)


def create_visual_tracker():
    name = VISUAL_TRACKER.upper()
    # OpenCV contrib tracker API 호환
    if name == "CSRT":
        if hasattr(cv2, "TrackerCSRT_create"):
            return cv2.TrackerCSRT_create()
        if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
            return cv2.legacy.TrackerCSRT_create()
        raise RuntimeError(
            "CSRT를 찾을 수 없습니다. opencv-contrib-python을 설치하거나 "
            "VISUAL_TRACKER='KCF'로 바꿔 보세요."
        )
    if name == "KCF":
        if hasattr(cv2, "TrackerKCF_create"):
            return cv2.TrackerKCF_create()
        if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerKCF_create"):
            return cv2.legacy.TrackerKCF_create()
        raise RuntimeError(
            "KCF를 찾을 수 없습니다. opencv-contrib-python을 설치하세요."
        )
    raise ValueError("VISUAL_TRACKER는 'CSRT' 또는 'KCF'여야 합니다.")


def clip_box(box, frame_shape):
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = map(float, box)
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(1, min(w, x2))
    y2 = max(1, min(h, y2))
    if x2 <= x1:
        x2 = min(w, x1 + 2)
    if y2 <= y1:
        y2 = min(h, y1 + 2)
    return int(x1), int(y1), int(x2), int(y2)


def xyxy_to_xywh(box):
    x1, y1, x2, y2 = map(float, box)
    return (x1, y1, max(2.0, x2 - x1), max(2.0, y2 - y1))


def xywh_to_xyxy(box):
    x, y, w, h = map(float, box)
    return (x, y, x + w, y + h)


def center_of(box):
    x1, y1, x2, y2 = map(float, box)
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def box_area(box):
    x1, y1, x2, y2 = map(float, box)
    return max(1.0, x2 - x1) * max(1.0, y2 - y1)


def cosine_similarity(a, b):
    if a is None or b is None:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


# ---------------------------------------------------------------------
# 2. 임베딩 모델: ResNet18 특징 벡터
# ---------------------------------------------------------------------
class Embedder:
    def __init__(self, device):
        self.device = device
        weights = torchvision.models.ResNet18_Weights.DEFAULT
        model = torchvision.models.resnet18(weights=weights)
        model.fc = torch.nn.Identity()
        self.model = model.eval().to(device)
        self.mean = torch.tensor(
            [0.485, 0.456, 0.406], device=device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.229, 0.224, 0.225], device=device
        ).view(1, 3, 1, 1)
        self.input_size = 128

    @staticmethod
    def _square(img):
        h, w = img.shape[:2]
        side = max(h, w)
        padded = np.full((side, side, 3), 114, dtype=np.uint8)
        y0 = (side - h) // 2
        x0 = (side - w) // 2
        padded[y0:y0 + h, x0:x0 + w] = img
        return padded

    @torch.no_grad()
    def embed(self, bgr_images):
        if not bgr_images:
            return np.empty((0, 512), dtype=np.float32)

        batch = []
        for image in bgr_images:
            if image is None or image.size == 0:
                image = np.zeros((8, 8, 3), dtype=np.uint8)
            square = self._square(image)
            resized = cv2.resize(square, (self.input_size, self.input_size))
            batch.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))

        x = torch.from_numpy(np.stack(batch)).to(self.device)
        x = x.permute(0, 3, 1, 2).float() / 255.0
        x = (x - self.mean) / self.std
        features = F.normalize(self.model(x), dim=1)
        return features.cpu().numpy().astype(np.float32)

    def reference_embedding(self, bgr):
        # 회전 방향 변화에 대응하기 위해 0/90/180/270도 특징을 저장
        views = [np.ascontiguousarray(np.rot90(bgr, k)) for k in range(4)]
        return self.embed(views)


# ---------------------------------------------------------------------
# 3. Re-ID + Visual tracking 상태 관리자
# ---------------------------------------------------------------------
class TargetTracker:
    def __init__(self, embedder, ref_bgr, fps):
        self.embedder = embedder
        self.ref_embeddings = embedder.reference_embedding(ref_bgr)
        self.ref_area = float(ref_bgr.shape[0] * ref_bgr.shape[1])
        self.fps = fps if fps > 0 else 30.0
        self.max_lost_frames = max(1, int(MAX_LOST_SECONDS * self.fps))
        self.reset()

    def reset(self):
        self.locked = False
        self.state = "SEARCHING"
        self.target_id = None
        self.target_box = None
        self.target_center = None
        self.visual_tracker = None
        self.lost_frames = 0
        self.candidate_hits = {}
        self.last_similarity = 0.0
        self.last_yolo_conf = 0.0
        self.last_update_frame = 0
        self.debug_candidates = []
        self.trajectory = []
        self.velocity = (0.0, 0.0)
        self.previous_center = None
        self.tracker_failed = False

    def _crop(self, frame, box):
        x1, y1, x2, y2 = clip_box(box, frame.shape)
        return frame[y1:y2, x1:x2]

    def _reid_similarity(self, crops):
        feats = self.embedder.embed(crops)
        if len(feats) == 0:
            return np.empty((0,), dtype=np.float32)
        # 각 회전 참조 특징과 비교한 코사인 유사도 중 최댓값
        sims = feats @ self.ref_embeddings.T
        return np.maximum(sims.max(axis=1), 0.0)

    def _candidate_list(self, result, frame):
        candidates = []
        if result.boxes is None:
            return candidates

        for b in result.boxes:
            xyxy = b.xyxy[0].detach().cpu().numpy().tolist()
            x1, y1, x2, y2 = xyxy
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue

            track_id = None
            if b.id is not None:
                track_id = int(b.id[0].item())

            conf = float(b.conf[0].item()) if b.conf is not None else 0.0
            candidates.append({
                "box": (x1, y1, x2, y2),
                "center": center_of((x1, y1, x2, y2)),
                "id": track_id,
                "conf": conf,
            })

        if candidates:
            crops = [self._crop(frame, c["box"]) for c in candidates]
            scores = self._reid_similarity(crops)
            for c, score in zip(candidates, scores):
                c["reid"] = float(score)
        return candidates

    def _init_visual_tracker(self, frame, box):
        x1, y1, x2, y2 = clip_box(box, frame.shape)
        roi = (x1, y1, x2 - x1, y2 - y1)
        tracker = create_visual_tracker()
        ok = tracker.init(frame, roi)
        # OpenCV 일부 버전은 init 성공 시 None을 반환함
        if ok is False:
            self.visual_tracker = None
            return False
        self.visual_tracker = tracker
        return True

    def _accept_lock(self, candidate, frame, frame_idx):
        self.locked = True
        self.state = "LOCKED"
        self.target_id = candidate["id"]
        self.target_box = tuple(candidate["box"])
        self.target_center = candidate["center"]
        self.previous_center = candidate["center"]
        self.velocity = (0.0, 0.0)
        self.lost_frames = 0
        self.last_similarity = candidate.get("reid", 0.0)
        self.last_yolo_conf = candidate.get("conf", 0.0)
        self.last_update_frame = frame_idx
        self.trajectory.append(self.target_center)
        self._init_visual_tracker(frame, self.target_box)
        return candidate

    def _update_motion(self, new_center):
        if self.target_center is not None:
            vx = new_center[0] - self.target_center[0]
            vy = new_center[1] - self.target_center[1]
            # EMA 속도 추정
            self.velocity = (
                0.65 * self.velocity[0] + 0.35 * vx,
                0.65 * self.velocity[1] + 0.35 * vy,
            )
        self.previous_center = self.target_center
        self.target_center = new_center

    def _predicted_center(self):
        if self.target_center is None:
            return None
        # 단순 속도 기반 예측. 장시간 예측에는 오차가 누적됨.
        return (
            self.target_center[0] + self.velocity[0],
            self.target_center[1] + self.velocity[1],
        )

    def _find_reconnect_candidate(self, candidates):
        if not candidates or self.target_center is None:
            return None

        predicted = self._predicted_center()
        scored = []
        for c in candidates:
            distance = math.hypot(
                c["center"][0] - predicted[0],
                c["center"][1] - predicted[1],
            )
            old_area = box_area(self.target_box)
            ratio = box_area(c["box"]) / max(old_area, 1.0)

            # 위치 범위와 박스 크기 변화가 지나치면 제외
            max_dist = MAX_RECONNECT_DISTANCE * (
                1.0 + 0.35 * min(self.lost_frames / max(self.fps, 1.0), 4.0)
            )
            if distance > max_dist:
                continue
            if ratio < MIN_BOX_SCALE or ratio > MAX_BOX_SCALE:
                continue

            # 위치 점수는 거리 기반. Re-ID를 주 점수로 사용하고 위치는 보조로 사용
            position_score = math.exp(-distance / max(max_dist, 1.0))
            score = 0.80 * c.get("reid", 0.0) + 0.20 * position_score
            c["reconnect_score"] = score
            c["distance"] = distance
            scored.append(c)

        if not scored:
            return None

        scored.sort(key=lambda c: c["reconnect_score"], reverse=True)
        best = scored[0]
        second_score = scored[1]["reconnect_score"] if len(scored) > 1 else 0.0

        if (
            best["reconnect_score"] >= REID_THRESH
            and best["reconnect_score"] - second_score >= REID_MARGIN
        ):
            return best
        return None

    def update(self, result, frame, frame_idx):
        candidates = self._candidate_list(result, frame)
        self.debug_candidates = candidates

        # -------------------------------------------------------------
        # A. 아직 락온 전: TARGET과 가장 비슷한 검출 객체 탐색
        # -------------------------------------------------------------
        if not self.locked:
            if not candidates:
                self.candidate_hits.clear()
                return None

            candidates.sort(key=lambda c: c.get("reid", 0.0), reverse=True)
            best = candidates[0]
            second = candidates[1]["reid"] if len(candidates) > 1 else 0.0

            if (
                best.get("reid", 0.0) >= MATCH_THRESH
                and best.get("reid", 0.0) - second >= MATCH_MARGIN
            ):
                if best["id"] is None:
                    return self._accept_lock(best, frame, frame_idx)

                self.candidate_hits[best["id"]] = (
                    self.candidate_hits.get(best["id"], 0) + 1
                )
                # 다른 ID가 최고 후보가 되면 연속 확인을 다시 시작
                self.candidate_hits = {
                    best["id"]: self.candidate_hits[best["id"]]
                }
                if self.candidate_hits[best["id"]] >= CONFIRM_FRAMES:
                    return self._accept_lock(best, frame, frame_idx)
            else:
                self.candidate_hits.clear()
            return None

        # -------------------------------------------------------------
        # B. 락온 후: 기존 tracker ID가 검출되면 해당 박스로 보정
        # -------------------------------------------------------------
        same_id = [
            c for c in candidates
            if self.target_id is not None and c["id"] == self.target_id
        ]

        if same_id:
            c = same_id[0]
            # ID가 유지되어도 Re-ID가 지나치게 낮으면 무조건 따라가지 않음
            if c.get("reid", 0.0) >= max(0.30, REID_THRESH - 0.20):
                self._update_motion(c["center"])
                self.target_box = tuple(c["box"])
                self.lost_frames = 0
                self.state = "LOCKED"
                self.last_similarity = c.get("reid", 0.0)
                self.last_yolo_conf = c.get("conf", 0.0)
                self.last_update_frame = frame_idx
                self._init_visual_tracker(frame, self.target_box)
                self.trajectory.append(self.target_center)
                self.trajectory = self.trajectory[-60:]
                return c

        # -------------------------------------------------------------
        # C. 현재 ID가 없거나 신뢰하기 어려우면 Re-ID로 재연결 시도
        # -------------------------------------------------------------
        reconnect = self._find_reconnect_candidate(candidates)
        if reconnect is not None:
            self.target_id = reconnect["id"]
            self._update_motion(reconnect["center"])
            self.target_box = tuple(reconnect["box"])
            self.lost_frames = 0
            self.state = "LOCKED"
            self.last_similarity = reconnect.get("reid", 0.0)
            self.last_yolo_conf = reconnect.get("conf", 0.0)
            self.last_update_frame = frame_idx
            self._init_visual_tracker(frame, self.target_box)
            self.trajectory.append(self.target_center)
            self.trajectory = self.trajectory[-60:]
            return reconnect

        # -------------------------------------------------------------
        # D. M1이 목표를 검출하지 못함: visual tracker로 계속 추적
        # -------------------------------------------------------------
        self.lost_frames += 1
        if self.lost_frames > self.max_lost_frames:
            self.state = "LOST"
            self.locked = False
            self.target_id = None
            self.visual_tracker = None
            self.target_box = None
            self.target_center = None
            self.candidate_hits.clear()
            return None

        if self.visual_tracker is not None:
            ok, roi = self.visual_tracker.update(frame)
            if ok:
                x, y, w, h = roi
                box = (x, y, x + w, y + h)
                # ROI가 프레임 밖/비정상 크기인지 검사
                x1, y1, x2, y2 = clip_box(box, frame.shape)
                if x2 - x1 >= 2 and y2 - y1 >= 2:
                    center = center_of((x1, y1, x2, y2))
                    self._update_motion(center)
                    self.target_box = (x1, y1, x2, y2)
                    self.state = "VISUAL_TRACKING"
                    self.trajectory.append(self.target_center)
                    self.trajectory = self.trajectory[-60:]
                    return {
                        "box": self.target_box,
                        "center": self.target_center,
                        "id": self.target_id,
                        "conf": 0.0,
                        "reid": self.last_similarity,
                        "visual_only": True,
                    }

        # Visual tracker도 실패하면 위치 예측을 표시하되, 실제 검출이라고 주장하지 않음
        predicted = self._predicted_center()
        if predicted is not None and self.target_box is not None:
            x1, y1, x2, y2 = self.target_box
            bw, bh = x2 - x1, y2 - y1
            cx, cy = predicted
            self.target_box = (
                max(0, cx - bw / 2),
                max(0, cy - bh / 2),
                min(frame.shape[1] - 1, cx + bw / 2),
                min(frame.shape[0] - 1, cy + bh / 2),
            )
            self.target_center = center_of(self.target_box)
            self.state = "PREDICTED"
            return {
                "box": self.target_box,
                "center": self.target_center,
                "id": self.target_id,
                "conf": 0.0,
                "reid": self.last_similarity,
                "predicted_only": True,
            }

        self.state = "UNCERTAIN"
        return None

    def draw(self, image, target):
        # 궤적
        for i in range(1, len(self.trajectory)):
            p1 = tuple(map(int, self.trajectory[i - 1]))
            p2 = tuple(map(int, self.trajectory[i]))
            cv2.line(image, p1, p2, (0, 0, 255), 2)

        if DEBUG_SCORES and not self.locked:
            for c in self.debug_candidates:
                x1, y1, x2, y2 = map(int, c["box"])
                cv2.putText(
                    image,
                    f"ReID {c.get('reid', 0.0):.2f}",
                    (x1, max(12, y2 + 14)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 255),
                    1,
                )

        if target is not None and target.get("box") is not None:
            x1, y1, x2, y2 = map(int, target["box"])
            if target.get("predicted_only"):
                color = (0, 165, 255)  # 주황: 위치 예측만
                label = "PREDICTED"
            elif target.get("visual_only"):
                color = (255, 180, 0)  # 하늘색: visual tracker만
                label = "VISUAL"
            else:
                color = (0, 0, 255)  # 빨강: YOLO 검출/재연결
                label = "LOCK-ON"

            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cx, cy = map(int, target["center"])
            cv2.drawMarker(
                image, (cx, cy), color, cv2.MARKER_CROSS, 18, 2
            )
            tid = target.get("id")
            id_text = "" if tid is None else f" ID:{tid}"
            cv2.putText(
                image,
                f"{label}{id_text} ReID={self.last_similarity:.2f} "
                f"lost={self.lost_frames}/{self.max_lost_frames}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

        cv2.putText(
            image,
            f"STATE={self.state}",
            (10, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )


# ---------------------------------------------------------------------
# 4. 실행부
# ---------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not VIDEO.exists():
        raise FileNotFoundError(f"입력 영상 없음: {VIDEO}")
    if not REF_IMAGE.exists():
        raise FileNotFoundError(
            f"참조 이미지 없음: {REF_IMAGE}\n"
            "사용자가 지정한 TARGET.JPG를 이 경로에 저장하거나 REF_IMAGE 경로를 수정하세요."
        )
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"M1 가중치 없음: {WEIGHTS}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    print("Video:", VIDEO)
    print("Target image:", REF_IMAGE)
    print("M1 weights:", WEIGHTS)

    ref_bgr = cv2.imread(str(REF_IMAGE))
    if ref_bgr is None:
        raise RuntimeError(f"참조 이미지를 읽을 수 없습니다: {REF_IMAGE}")

    model = YOLO(str(WEIGHTS))
    print("M1 classes:", model.names)

    tracker_config = create_tracker_config()
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {VIDEO}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("영상 해상도를 읽을 수 없습니다.")

    panel_h = int(PANEL_W * height / width)
    writer = cv2.VideoWriter(
        str(OUT_VIDEO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (PANEL_W, panel_h),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"출력 영상을 만들 수 없습니다: {OUT_VIDEO}")

    embedder = Embedder(device=device)
    target_tracker = TargetTracker(embedder, ref_bgr, fps)

    frame_idx = 0
    yolo_seconds = 0.0
    det_total = 0
    zero_det_frames = 0
    locked_frames = 0
    visual_frames = 0
    predicted_frames = 0
    reconnects = 0
    previous_state = "SEARCHING"

    try:
        while True:
            ok, frame = cap.read()
            if not ok or (MAX_FRAMES and frame_idx >= MAX_FRAMES):
                break
            frame_idx += 1

            t0 = time.time()
            if USE_TRACKER:
                result = model.track(
                    frame,
                    persist=True,
                    tracker=tracker_config,
                    imgsz=IMGSZ,
                    conf=CONF,
                    device=0 if device == "cuda" else "cpu",
                    verbose=False,
                )[0]
            else:
                result = model.predict(
                    frame,
                    imgsz=IMGSZ,
                    conf=CONF,
                    device=0 if device == "cuda" else "cpu",
                    verbose=False,
                )[0]
            yolo_seconds += time.time() - t0

            n_det = len(result.boxes) if result.boxes is not None else 0
            det_total += n_det
            if n_det == 0:
                zero_det_frames += 1

            rendered = result.plot(conf=False, line_width=1)
            state_before = target_tracker.state
            target = target_tracker.update(result, frame, frame_idx)
            if state_before in ("VISUAL_TRACKING", "PREDICTED") and target_tracker.state == "LOCKED":
                reconnects += 1

            if target is not None:
                if target.get("visual_only"):
                    visual_frames += 1
                elif target.get("predicted_only"):
                    predicted_frames += 1
                elif target_tracker.locked:
                    locked_frames += 1

            target_tracker.draw(rendered, target)
            shown = cv2.resize(rendered, (PANEL_W, panel_h))
            cv2.putText(
                shown,
                f"M1 det={n_det} conf={CONF:.2f} imgsz={IMGSZ} "
                f"visual={VISUAL_TRACKER} tracker={'ON' if USE_TRACKER else 'OFF'}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )
            writer.write(shown)

            if SHOW:
                cv2.imshow(VIDEO.stem + " | M1 ReID + visual tracking", cv2.resize(shown, None, fx=0.7, fy=0.7))
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break
                elif key == ord("r"):
                    target_tracker.reset()
                    print(f"[{frame_idx}] 락온 초기화")
                elif key == ord("t"):
                    print("주의: 실행 중 tracker 설정 변경은 지원하지 않습니다. USE_TRACKER를 코드에서 수정하세요.")

            if target_tracker.state != previous_state:
                print(
                    f"[frame={frame_idx}] {previous_state} -> "
                    f"{target_tracker.state} "
                    f"(target_id={target_tracker.target_id}, "
                    f"reid={target_tracker.last_similarity:.3f}, "
                    f"lost={target_tracker.lost_frames})"
                )
                previous_state = target_tracker.state

    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    processed_fps = frame_idx / yolo_seconds if yolo_seconds > 0 else 0.0
    avg_det = det_total / max(frame_idx, 1)
    summary = {
        "video": VIDEO.name,
        "frames": frame_idx,
        "avg_detections_per_frame": round(avg_det, 3),
        "zero_detection_frames": zero_det_frames,
        "yolo_seconds": round(yolo_seconds, 3),
        "yolo_fps": round(processed_fps, 2),
        "locked_frames": locked_frames,
        "visual_tracking_frames": visual_frames,
        "predicted_only_frames": predicted_frames,
        "reconnect_events": reconnects,
        "final_state": target_tracker.state,
    }

    print("\n===== 결과 요약 =====")
    for key, value in summary.items():
        print(f"{key}: {value}")

    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow(["metric", "value"])
        writer_csv.writerows(summary.items())

    print(f"\n출력 영상: {OUT_VIDEO}")
    print(f"출력 CSV: {OUT_CSV}")


if __name__ == "__main__":
    main()
