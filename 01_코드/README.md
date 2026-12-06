# 코드 파일 안내

## 영상에서 목표 차량 지정 및 추적

- `select_target_from_video.py`: 영상에서 추적할 차량을 선택하고 참조 이미지를 저장합니다.
- `target_lockon_single_model.py`: 단일 YOLO 모델로 차량을 검출하고 선택 차량을 락온해 추적합니다.
- `target_lockon_multimodel.py`: 여러 모델 결과를 나란히 비교합니다. 두 CSRT 비교 코드에서 이 파일의 추적 로직을 불러옵니다.
- `compare_lockon_csrt_ablation.py`: CSRT 시각 추적 사용 여부에 따른 락온 성능을 비교합니다.
- `compare_school_bus_csrt.py`: 학교 버스 영상에서 CSRT 적용 전후를 비교합니다.
- `export_yolo_tensorrt.py`: YOLO 모델을 TensorRT 엔진 형식으로 내보냅니다.

## 평가·분석

- `evaluate_visdrone_detection.py`: VisDrone 객체 검출 성능을 평가합니다.
- `evaluate_visdrone_tracking.py`: VisDrone 차량 검출·추적 성능을 평가하며, 다른 평가 코드의 공통 함수도 제공합니다.
- `benchmark_fps.py`: 모델의 검출 및 추적 속도(FPS)를 같은 조건으로 비교합니다.
- `evaluate_uavdt.py`: UAVDT 지정 시퀀스에서 진단용 검출 평가를 수행합니다. 공식 벤치마크 점수와는 구분해야 합니다.
- `evaluate_uavdt_trackeval.py`: UAVDT 결과에 TrackEval 추적 지표를 계산합니다.
- `check_uavdt_ground_truth.py`: UAVDT 이미지와 정답 박스의 프레임 정합을 확인합니다.
- `run_trackeval_metrics.py`: VisDrone 추적 결과에 TrackEval 지표를 계산합니다.

## 설정과 실행

- `project_paths.py`: 현재 파일의 위치에서 프로젝트 루트를 찾고, 코드·입력 자료·데이터셋·실험 결과 경로를 구성합니다. 실행할 때 PowerShell의 현재 폴더가 어디든 같은 경로를 사용합니다.
- `bytetrack_config.yaml`: ByteTrack 설정값입니다.
- 필요한 Python 패키지는 각 스크립트 상단의 설치·실행 안내를 참고하세요.
- 평가 코드가 요구하는 데이터셋과 가중치 경로는 `project_paths.py`에서 정한 기본 위치를 사용합니다. CSRT 비교 코드는 서로 관련된 파일을 같은 `01_코드` 폴더에 둬야 합니다.

## 프로젝트 경로와 별도 데이터

코드는 프로젝트가 이동하거나 Windows 사용자 계정 이름이 달라져도 프로젝트 내부 경로를 자동으로 찾습니다. 실행 결과는 `02_실험결과\outputs`, 학습 가중치는 `02_실험결과\runs`, 영상과 참조 이미지는 `03_입력자료`를 기본으로 사용합니다.

VisDrone 검증 이미지, UAVDT 이미지, TrackEval 체크아웃은 현재 프로젝트에서 찾지 못했습니다. 해당 자료가 다른 위치에 있으면 PowerShell에서 실제 위치를 지정하세요. 아래 예시 경로는 본인 PC의 위치로 바꾸면 됩니다.

```powershell
$env:VISDRONE_VAL_ROOT = 'D:\datasets\VisDrone2019-VID-val'
$env:UAVDT_IMAGES_DIR = 'D:\datasets\UAV-benchmark-M'
$env:UAVDT_GT_DIR = 'D:\datasets\UAV-benchmark-MOTD_v1.0\UAV-benchmark-MOTD_v1.0\GT'
$env:TRACKEVAL_HOME = 'D:\tools\TrackEval'
```

UAVDT 평가 및 정합 확인 스크립트는 `--images`, `--gt` 인수로도 경로를 직접 지정할 수 있습니다. `evaluate_uavdt_trackeval.py`는 `--trackeval` 인수를 지원합니다.
