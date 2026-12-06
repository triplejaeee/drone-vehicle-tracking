# 실험 결과 안내

- `VisDrone_기본모델_검증결과`: 기본 VisDrone 모델의 학습·검증 그래프, 지표와 가중치
- `outputs`: 비교 실험 및 평가 산출물. 하위 폴더 이름은 실행 코드의 저장 경로와 연결되어 있어 유지했습니다.
  - `school_csrt_compare`: 학교 버스 CSRT 적용 전후 비교
  - `uavdt_compare_M1306`: UAVDT M1306 모델 비교 결과
  - `uavdt_gt_check`: UAVDT 이미지·정답 박스 정합 확인 이미지
  - `uavdt_smoke_M1306`: UAVDT 평가 스크립트 시험 실행 결과
- `runs`: YOLO 학습·검출 실행 기록. 반복 실행 이력을 보존하기 위해 `train-숫자`, `predict-숫자` 이름을 유지했습니다.
- `UAVDT_M1306_모델비교.csv`: UAVDT M1306 모델 비교 요약
- `학교버스_CSRT_GT_프레임별표본.csv` 및 `_복사본.csv`: 학교 버스 CSRT 프레임별 표본 결과 파일(둘 다 보존)
- `학교버스_CSRT_GT_요약.csv`: 학교 버스 CSRT 결과 요약
- `outputs\모델1_파인튜닝_비교영상.mp4` 및 같은 기본 이름의 `_프레임별결과.csv`, `_요약.csv`: 모델 1 파인튜닝 비교 영상과 관련 표

`outputs`의 실험 폴더와 `runs` 하위 폴더는 코드 경로가 참조하므로 원래 이름을 유지했습니다. 파일은 삭제하지 않았습니다.
