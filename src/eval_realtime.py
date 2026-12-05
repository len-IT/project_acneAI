import io
import json

import numpy as np
import torch
from PIL import Image

from config import LESION_CLASSES, MODELS, PROCESSED
from detector_infer import detect_full, to_work_size
from eval_detector import match
from eval_detector_ensemble import DATA_DIR, load_ground_truth_split
from pipeline import AcnePipeline

CLS_DATA = PROCESSED / "cls_c3_s320"
IOUS = np.array([0.5, 0.3])
WEBCAM_HEIGHTS = (1080, 720, 480)


def webcam_frame(image, height):
    scale = height / image.height
    small = image.resize((round(image.width * scale), height), Image.BILINEAR)
    buffer = io.BytesIO()
    small.save(buffer, "JPEG", quality=90)
    return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB"), scale


def detection(pipeline, split, height):
    correct, kept, total, images = np.zeros(len(IOUS)), 0, 0, 0
    for path in sorted((DATA_DIR / "images" / split).glob("*.jpg")):
        with Image.open(path) as source:
            image = source.convert("RGB")
        truth = load_ground_truth_split(split, path.stem, image.width, image.height)
        frame, scale = (image, 1.0) if height is None else webcam_frame(image, height)
        work_image, work_scale = to_work_size(frame)
        boxes, scores = detect_full(pipeline.realtime_detector, work_image, pipeline.realtime_imgsz, conf=pipeline.realtime_conf)
        boxes = boxes / work_scale / scale
        _, hits = match((boxes, scores), truth, IOUS)
        correct += hits.sum(0)
        kept += len(boxes)
        total += len(truth)
        images += 1
    return {
        "images": images,
        "lesions": total,
        "boxes_per_image": kept / images,
        **{f"recall_iou{int(iou * 100)}": float(correct[i] / total) for i, iou in enumerate(IOUS)},
        **{f"precision_iou{int(iou * 100)}": float(correct[i] / max(kept, 1)) for i, iou in enumerate(IOUS)},
    }


@torch.no_grad()
def classification(pipeline, split):
    model, transform, _, _, _ = pipeline.realtime_classifiers[0]
    index = {name: i for i, name in enumerate(pipeline.classes)}
    paths = [(path, index[name]) for name in LESION_CLASSES for path in sorted((CLS_DATA / split / name).glob("*.jpg"))]
    predictions, labels = [], []
    for start in range(0, len(paths), 64):
        chunk = paths[start : start + 64]
        batch = torch.stack([transform(Image.open(path).convert("RGB")) for path, _ in chunk]).to(pipeline.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=pipeline.device == "cuda"):
            predictions.append(model(batch).float().softmax(1).argmax(1).cpu().numpy())
        labels.extend(label for _, label in chunk)
    predictions, labels = np.concatenate(predictions), np.array(labels)
    high_res = np.array(["syed_" not in path.name for path, _ in paths])
    per_class = {pipeline.classes[i]: float((predictions[labels == i] == i).mean()) for i in range(len(pipeline.classes)) if (labels == i).any()}
    return {
        "samples": int(len(labels)),
        "accuracy": float((predictions == labels).mean()),
        "macro_recall": float(np.mean(list(per_class.values()))),
        "high_res_samples": int(high_res.sum()),
        "high_res_accuracy": float((predictions == labels)[high_res].mean()),
        "per_class_recall": per_class,
    }


def main():
    pipeline = AcnePipeline()
    result = {"realtime_conf": pipeline.realtime_conf, "detection": {}, "classification": {}}
    for split in ("val", "test"):
        result["detection"][split] = {"goc": detection(pipeline, split, None)}
        for height in WEBCAM_HEIGHTS:
            result["detection"][split][f"cao_{height}"] = detection(pipeline, split, height)
        result["classification"][split] = classification(pipeline, split)
        print(split, json.dumps(result["detection"][split]), json.dumps(result["classification"][split]), flush=True)
    (MODELS / "realtime_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
