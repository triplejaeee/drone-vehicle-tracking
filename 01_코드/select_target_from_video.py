#드래그하고 엔터

import cv2
from pathlib import Path

from project_paths import INPUT_DIR
VIDEO_DIR = INPUT_DIR / "DV"
VIDEO_NAME = "1 (3).mp4"                                 # 영상 파일 이름
REF_DIR = INPUT_DIR / "ref"                    # 참조 이미지 저장 폴더
FRAME_NO = 1                                                            # 타겟이 잘 보이는 프레임 번호


VIDEO = VIDEO_DIR / VIDEO_NAME
REF_DIR.mkdir(parents=True, exist_ok=True)
REF_IMAGE = REF_DIR / f"{VIDEO.stem}_target.jpg"

cap = cv2.VideoCapture(str(VIDEO))
assert cap.isOpened(), f"영상을 못 열었어요: {VIDEO}"
cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_NO)
ok, frame = cap.read()
assert ok, "프레임을 읽지 못했어요"

x, y, w, h = cv2.selectROI("타겟 차량을 드래그하고 ENTER", frame, False)
cv2.destroyAllWindows()
crop = frame[int(y):int(y + h), int(x):int(x + w)]
cv2.imwrite(str(REF_IMAGE), crop)
print("저장:", REF_IMAGE, crop.shape)