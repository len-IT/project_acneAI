import argparse
import json

import numpy as np
from PIL import Image
from ultralytics import YOLO

from config import MODELS, PROCESSED, RUNS
from detector_infer import detect

TEST_DIR = PROCESSED / "det_full"


def box_iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def load_ground_truth(test_dir, stem, width, height):
    path = test_dir / "labels" / "test" / f"{stem}.txt"
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    boxes = []
    for _, cx, cy, w, h in rows:
        cx, cy, w, h = float(cx) * width, float(cy) * height, float(w) * width, float(h) * height
        boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return np.array(boxes).reshape(-1, 4)


def match(predictions, ground_truth, thresholds):
    order = np.argsort(-predictions[1])
    boxes = predictions[0][order]
    ious = box_iou(boxes, ground_truth)
    correct = np.zeros((len(boxes), len(thresholds)), dtype=bool)
    for t, threshold in enumerate(thresholds):
        used = np.zeros(len(ground_truth), dtype=bool)
        for i in range(len(boxes)):
            if ious.shape[1] == 0:
                break
            candidates = np.where((ious[i] >= threshold) & ~used)[0]
            if len(candidates):
                best = candidates[np.argmax(ious[i, candidates])]
                used[best] = True
                correct[i, t] = True
    return predictions[1][order], correct


def average_precision(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    points = np.linspace(0, 1, 101)
    return np.trapezoid(np.interp(points, mrec, mpre), points)


def evaluate(model_path, mode, imgsz, tag, test_dir=TEST_DIR):
    model = YOLO(model_path)
    thresholds = np.linspace(0.5, 0.95, 10)
    all_scores, all_correct, total_gt = [], [], 0
    for image_path in sorted((test_dir / "images" / "test").glob("*.jpg")):
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            boxes, scores, _, _ = detect(model, image, mode=mode, imgsz=imgsz, conf=0.01)
            ground_truth = load_ground_truth(test_dir, image_path.stem, image.width, image.height)
        total_gt += len(ground_truth)
        scores, correct = match((boxes, scores), ground_truth, thresholds)
        all_scores.append(scores)
        all_correct.append(correct)
    scores = np.concatenate(all_scores)
    correct = np.concatenate(all_correct)
    order = np.argsort(-scores)
    scores, correct = scores[order], correct[order]
    tp = np.cumsum(correct, axis=0)
    fp = np.cumsum(~correct, axis=0)
    recall = tp / max(total_gt, 1)
    precision = tp / (tp + fp)
    aps = [average_precision(recall[:, t], precision[:, t]) for t in range(len(thresholds))]
    f1 = 2 * precision[:, 0] * recall[:, 0] / (precision[:, 0] + recall[:, 0] + 1e-9)
    best = int(np.argmax(f1))
    result = {
        "tag": tag,
        "model": str(model_path),
        "mode": mode,
        "imgsz": imgsz,
        "precision": float(precision[best, 0]),
        "recall": float(recall[best, 0]),
        "f1": float(f1[best]),
        "best_conf": float(scores[best]),
        "map50": float(aps[0]),
        "map50_95": float(np.mean(aps)),
        "num_gt": int(total_gt),
        "labels": test_dir.name,
    }
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=["A_full640", "B_full1280", "C_tile640"])
    args = parser.parse_args()
    setups = {
        "A_full640": ("full", 640),
        "B_full1280": ("full", 1280),
        "C_tile640": ("sliced", 640),
        "A2_full640": ("full", 640),
        "B2_full1280": ("full", 1280),
        "C2_tile640": ("sliced", 640),
        "M2_full1280": ("full", 1280),
    }
    results = []
    for run in args.runs:
        weights = RUNS / "detect" / run / "weights" / "best.pt"
        if not weights.exists():
            continue
        mode, imgsz = setups.get(run, ("sliced", 640))
        test_dir = PROCESSED / ("det_full_v2" if run[1] == "2" else "det_full")
        results.append(evaluate(weights, mode, imgsz, run, test_dir))
    output = MODELS / "detector_test_metrics.json"
    previous = json.loads(output.read_text()) if output.exists() else {}
    previous.update({r["tag"]: r for r in results})
    output.write_text(json.dumps(previous, indent=2, ensure_ascii=False))
