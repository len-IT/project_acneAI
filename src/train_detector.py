import argparse
import gc
import time

import torch

from ultralytics import YOLO

from config import PROCESSED, RUNS

EXPERIMENTS = {
    "A_full640": {"data": "det_full", "imgsz": 640, "batch": 16},
    "B_full1280": {"data": "det_full", "imgsz": 1280, "batch": 3},
    "C_tile640": {"data": "det_tiles", "imgsz": 640, "batch": 16},
    "A2_full640": {"data": "det_full_v2", "imgsz": 640, "batch": 16},
    "B2_full1280": {"data": "det_full_v2", "imgsz": 1280, "batch": 3},
    "C2_tile640": {"data": "det_tiles_v2", "imgsz": 640, "batch": 16},
    "M2_full1280": {"data": "det_full_v2", "imgsz": 1280, "batch": 2},
}


def train(name, weights, epochs):
    setup = EXPERIMENTS[name]
    model = YOLO(weights)
    model.train(
        data=str(PROCESSED / setup["data"] / "data.yaml"),
        imgsz=setup["imgsz"],
        batch=setup["batch"],
        epochs=epochs,
        patience=25,
        workers=0,
        cache="disk",
        cos_lr=True,
        close_mosaic=10,
        degrees=10,
        scale=0.4,
        fliplr=0.5,
        hsv_h=0.01,
        hsv_s=0.5,
        hsv_v=0.3,
        mixup=0.0,
        project=str(RUNS / "detect"),
        name=name,
        exist_ok=True,
        seed=42,
        plots=True,
        verbose=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", nargs="+", default=list(EXPERIMENTS))
    parser.add_argument("--weights", default="yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()
    for name in args.exp:
        run_dir = RUNS / "detect" / name
        for attempt in range(1):
            last = run_dir / "weights" / "last.pt"
            finished = last.exists() and torch.load(last, map_location="cpu", weights_only=False).get("optimizer") is None
            if finished:
                break
            try:
                if last.exists():
                    YOLO(str(last)).train(resume=True)
                else:
                    train(name, args.weights, args.epochs)
                break
            except Exception as error:
                print(f"[RETRY] {name} lan {attempt + 1}: {error}", flush=True)
                gc.collect()
                torch.cuda.empty_cache()
                raise SystemExit(3)
