from ultralytics import YOLO
from pathlib import Path
from project_paths import RUNS_DIR


RUNS = RUNS_DIR

model = YOLO(RUNS / "detect" / "m1_uav_combined" / "weights" / "best.pt")
model.export(format='engine', half=True, device=0, imgsz=640)