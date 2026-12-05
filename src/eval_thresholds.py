import json

import numpy as np

from config import MODELS
from eval_detector import match
from eval_detector_ensemble import CACHE, fuse

IOUS = (0.5, 0.3, 0.1)
TARGETS = (0.80, 0.82, 0.85)


def collect(data, best, split):
    scores, correct, total, images = [], [], 0, 0
    for (entry_split, _), entry in data.items():
        if entry_split != split:
            continue
        images += 1
        boxes, s = fuse(entry, best["members"], best["method"], best["iou"])
        total += len(entry["gt"])
        s, c = match((boxes, s), entry["gt"], np.array(IOUS))
        scores.append(s)
        correct.append(c)
    return {"scores": np.concatenate(scores), "correct": np.concatenate(correct).astype(bool), "total": total, "images": images}


def measure(split, conf, column):
    keep = split["scores"] >= conf
    tp = int(split["correct"][keep, column].sum())
    return {
        "conf": float(conf),
        "recall": tp / split["total"],
        "precision": tp / max(int(keep.sum()), 1),
        "boxes_per_image": float(keep.sum() / split["images"]),
    }


def main():
    config = json.loads((MODELS / "pipeline_config.json").read_text())
    best = json.loads((MODELS / "detector_ensemble_metrics.json").read_text())["best"]
    data = dict(np.load(CACHE, allow_pickle=True))["data"].item()
    val, test = collect(data, best, "val"), collect(data, best, "test")
    rows = []
    for column, iou in enumerate(IOUS):
        rows.append({"iou": iou, "target": None, "val": measure(val, config["detector_conf"], column), "test": measure(test, config["detector_conf"], column)})
    for target in TARGETS:
        for column, iou in enumerate(IOUS):
            reached = None
            for conf in np.round(np.arange(0.3, 0.0, -0.001), 3):
                if measure(val, conf, column)["recall"] >= target:
                    reached = conf
                    break
            if reached is None:
                continue
            rows.append({"iou": iou, "target": target, "val": measure(val, reached, column), "test": measure(test, reached, column)})
    ceiling = {str(iou): measure(test, 0.0, column) for column, iou in enumerate(IOUS)}
    result = {
        "accurate_conf": config["detector_conf"],
        "screening_conf": config.get("screening_conf"),
        "test_images": test["images"],
        "test_lesions": test["total"],
        "rows": rows,
        "test_ceiling": ceiling,
    }
    (MODELS / "detector_threshold_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in rows:
        t = row["test"]
        print(row["iou"], row["target"], t["conf"], round(t["recall"], 3), round(t["precision"], 3), round(t["boxes_per_image"], 1))


if __name__ == "__main__":
    main()
