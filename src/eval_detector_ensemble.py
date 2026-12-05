import itertools
import json

import numpy as np
from ensemble_boxes import weighted_boxes_fusion
from PIL import Image
from ultralytics import YOLO

from config import MODELS, PROCESSED, RUNS
from detector_infer import detect_sliced, merge
from eval_detector import average_precision, match

DATA_DIR = PROCESSED / "det_full_v2"
CACHE = PROCESSED / "detector_variant_cache.npz"
THRESHOLDS = np.linspace(0.5, 0.95, 10)
SELECTION_TOLERANCE = 0.001


def inference_cost(members):
    return len({name.split("_")[0] for name in members}), any("sliced" in name for name in members), len(members)


def full_predict(model, image, imgsz, augment):
    result = model.predict(
        np.array(image)[:, :, ::-1], imgsz=imgsz, conf=0.01, iou=0.5, verbose=False, max_det=1000, augment=augment
    )[0]
    return result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()


def variants():
    full_model = YOLO(RUNS / "detect" / "B2_full1280" / "weights" / "best.pt")
    tile_model = YOLO(RUNS / "detect" / "C2_tile640" / "weights" / "best.pt")
    return {
        "b2_1280": lambda image: full_predict(full_model, image, 1280, False),
        "b2_1280_tta": lambda image: full_predict(full_model, image, 1280, True),
        "b2_1536": lambda image: full_predict(full_model, image, 1536, False),
        "c2_sliced": lambda image: detect_sliced(tile_model, image),
        "c2_full1280": lambda image: full_predict(tile_model, image, 1280, False),
    }


def collect():
    data = dict(np.load(CACHE, allow_pickle=True))["data"].item() if CACHE.exists() else {}
    runners = variants()
    missing = [name for name in runners if not data or any(name not in entry for entry in data.values())]
    if not missing:
        return data
    for split in ("val", "test"):
        for path in sorted((DATA_DIR / "images" / split).glob("*.jpg")):
            with Image.open(path) as image:
                image = image.convert("RGB")
                entry = data.get((split, path.stem)) or {
                    "gt": load_ground_truth_split(split, path.stem, image.width, image.height), "size": image.size
                }
                for name in missing:
                    boxes, scores = runners[name](image)
                    entry[name] = (np.asarray(boxes, dtype=np.float32), np.asarray(scores, dtype=np.float32))
            data[(split, path.stem)] = entry
        print("collected", split, flush=True)
    np.savez(CACHE, data=np.array(data, dtype=object))
    return data


def load_ground_truth_split(split, stem, width, height):
    path = DATA_DIR / "labels" / split / f"{stem}.txt"
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    boxes = []
    for _, cx, cy, w, h in rows:
        cx, cy, w, h = float(cx) * width, float(cy) * height, float(w) * width, float(h) * height
        boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return np.array(boxes).reshape(-1, 4)


def fuse(entry, members, method, iou):
    if len(members) == 1:
        return entry[members[0]]
    width, height = entry["size"]
    scale = np.array([width, height, width, height], dtype=np.float32)
    boxes = [np.clip(entry[m][0] / scale, 0, 1) for m in members]
    scores = [entry[m][1] for m in members]
    if method == "nms":
        return merge(np.concatenate([b * scale for b in boxes]), np.concatenate(scores), iou)
    fused, fused_scores, _ = weighted_boxes_fusion(
        [b.tolist() for b in boxes], [s.tolist() for s in scores], [[0] * len(s) for s in scores],
        iou_thr=iou, skip_box_thr=0.01, conf_type="avg",
    )
    return np.array(fused).reshape(-1, 4) * scale, np.array(fused_scores)


def score(data, split, members, method, iou):
    all_scores, all_correct, total = [], [], 0
    for (entry_split, _), entry in data.items():
        if entry_split != split:
            continue
        boxes, scores = fuse(entry, members, method, iou)
        total += len(entry["gt"])
        s, c = match((boxes, scores), entry["gt"], THRESHOLDS)
        all_scores.append(s)
        all_correct.append(c)
    scores = np.concatenate(all_scores)
    correct = np.concatenate(all_correct)
    order = np.argsort(-scores)
    scores, correct = scores[order], correct[order]
    tp = np.cumsum(correct, axis=0)
    fp = np.cumsum(~correct, axis=0)
    recall = tp / max(total, 1)
    precision = tp / (tp + fp)
    aps = [average_precision(recall[:, t], precision[:, t]) for t in range(len(THRESHOLDS))]
    f1 = 2 * precision[:, 0] * recall[:, 0] / (precision[:, 0] + recall[:, 0] + 1e-9)
    best = int(np.argmax(f1))
    return {
        "precision": float(precision[best, 0]), "recall": float(recall[best, 0]), "f1": float(f1[best]),
        "best_conf": float(scores[best]), "map50": float(aps[0]), "map50_95": float(np.mean(aps)),
    }


def main():
    data = collect()
    names = ["b2_1280", "b2_1280_tta", "b2_1536", "c2_sliced", "c2_full1280"]
    configs = [((name,), "single", 0.0) for name in names]
    for size in (2, 3):
        for members in itertools.combinations(names, size):
            for method, iou in (("wbf", 0.5), ("wbf", 0.6), ("nms", 0.5)):
                configs.append((members, method, iou))
    results = []
    for members, method, iou in configs:
        val = score(data, "val", list(members), method, iou)
        results.append({"members": list(members), "method": method, "iou": iou, "val": val})
        print(f"{'+'.join(members):45s} {method} {iou} val map50 {val['map50']:.4f} f1 {val['f1']:.4f}", flush=True)
    top = max(r["val"]["map50"] for r in results)
    candidates = [r for r in results if r["val"]["map50"] >= top - SELECTION_TOLERANCE]
    best = min(candidates, key=lambda r: (inference_cost(r["members"]), -r["val"]["map50"]))
    for row in results:
        if len(row["members"]) == 1 or row is best:
            row["test"] = score(data, "test", row["members"], row["method"], row["iou"])
    best["test"] = score(data, "test", best["members"], best["method"], best["iou"])
    output = {"selected_by": "val_map50", "selection_tolerance": SELECTION_TOLERANCE, "val_top_map50": top, "best": best, "all": results}
    (MODELS / "detector_ensemble_metrics.json").write_text(json.dumps(output, indent=2))
    print("[BEST]", json.dumps(best), flush=True)


if __name__ == "__main__":
    main()
