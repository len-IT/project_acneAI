import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

from config import LESION_CLASSES, LESION_VI, MODELS, PROCESSED, RUNS
from eval_detector import average_precision, match

DATA_DIR = PROCESSED / "det_syed6"
THRESHOLDS = np.linspace(0.5, 0.95, 10)


def load_split(split):
    items = []
    for image_path in sorted((DATA_DIR / "images" / split).glob("*.jpg")):
        with Image.open(image_path) as image:
            width, height = image.size
        rows = [r.split() for r in (DATA_DIR / "labels" / split / f"{image_path.stem}.txt").read_text().splitlines() if r.strip()]
        gt_cls = np.array([int(r[0]) for r in rows], dtype=int)
        gt = np.array([[float(v) for v in r[1:]] for r in rows]).reshape(-1, 4)
        boxes = np.stack([(gt[:, 0] - gt[:, 2] / 2) * width, (gt[:, 1] - gt[:, 3] / 2) * height, (gt[:, 0] + gt[:, 2] / 2) * width, (gt[:, 1] + gt[:, 3] / 2) * height], 1)
        items.append({"path": image_path, "gt": boxes, "gt_cls": gt_cls})
    return items


def predict_one_stage(weights, imgsz, items):
    model = YOLO(str(weights))
    outputs = []
    for item in items:
        result = model.predict(str(item["path"]), imgsz=imgsz, conf=0.001, iou=0.6, max_det=300, verbose=False)[0]
        scores = result.boxes.conf.cpu().numpy()
        outputs.append({"boxes": result.boxes.xyxy.cpu().numpy(), "scores": scores, "rank": scores, "cls": result.boxes.cls.cpu().numpy().astype(int)})
    return outputs


def predict_two_stage(items):
    from pipeline import AcnePipeline

    pipeline = AcnePipeline()
    order = [pipeline.classes.index(c) for c in LESION_CLASSES]
    outputs = []
    for item in items:
        with Image.open(item["path"]) as image:
            boxes, scores, _, probs, _ = pipeline.analyze_lesions(image, low_conf=0.01)
        boxes = np.asarray(boxes).reshape(-1, 4)
        probs = np.asarray(probs).reshape(-1, len(pipeline.classes))[:, order]
        cls = probs.argmax(1)
        rank = np.asarray(scores) * probs.max(1) if len(cls) else np.zeros(0)
        outputs.append({"boxes": boxes, "scores": np.asarray(scores), "rank": rank, "cls": cls})
    return outputs, pipeline.conf


def evaluate(items, outputs, conf):
    report = {}
    for index, name in enumerate(LESION_CLASSES):
        ranks, corrects, kept_scores, total = [], [], [], 0
        for item, out in zip(items, outputs):
            gt = item["gt"][item["gt_cls"] == index]
            total += len(gt)
            mask = out["cls"] == index
            boxes, rank, score = out["boxes"][mask], out["rank"][mask], out["scores"][mask]
            order = np.argsort(-rank)
            boxes, rank, score = boxes[order], rank[order], score[order]
            if len(boxes) == 0:
                continue
            _, correct = match((boxes, rank), gt, THRESHOLDS)
            ranks.append(rank)
            corrects.append(correct)
            kept_scores.append(score)
        if ranks:
            rank = np.concatenate(ranks)
            correct = np.concatenate(corrects)
            score = np.concatenate(kept_scores)
        else:
            rank, correct, score = np.zeros(0), np.zeros((0, len(THRESHOLDS)), bool), np.zeros(0)
        order = np.argsort(-rank)
        aps = []
        for t in range(len(THRESHOLDS)):
            tp = np.cumsum(correct[order, t])
            recall = tp / max(total, 1)
            precision = tp / np.arange(1, len(tp) + 1)
            aps.append(average_precision(recall, precision) if len(tp) else 0.0)
        keep = score >= conf
        tp = int(correct[keep, 0].sum())
        report[name] = {
            "ten": LESION_VI[name],
            "so_not": total,
            "precision": tp / max(int(keep.sum()), 1),
            "recall": tp / max(total, 1),
            "map50": aps[0],
            "map50_95": float(np.mean(aps)),
        }
    for key, names in (("trung_binh_6_lop", LESION_CLASSES), ("trung_binh_5_lop_mun", [n for n in LESION_CLASSES if n != "dark_spot"])):
        report[key] = {m: float(np.mean([report[n][m] for n in names])) for m in ("precision", "recall", "map50", "map50_95")}
    return report


def best_conf(items, outputs):
    candidates = np.round(np.arange(0.05, 0.71, 0.01), 2)
    scores = []
    for conf in candidates:
        report = evaluate(items, outputs, conf)["trung_binh_6_lop"]
        scores.append(2 * report["precision"] * report["recall"] / max(report["precision"] + report["recall"], 1e-9))
    return float(candidates[int(np.argmax(scores))])


def print_report(title, report):
    print(f"\n== {title}")
    print(f"{'lớp':26s} {'số nốt':>7s} {'P':>6s} {'R':>6s} {'mAP50':>6s} {'50-95':>6s}")
    for key, row in report.items():
        label = row.get("ten", key)
        count = row.get("so_not", "")
        print(f"{label:26s} {count!s:>7s} {row['precision']:6.3f} {row['recall']:6.3f} {row['map50']:6.3f} {row['map50_95']:6.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="S6_syed1024")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--two-stage", action="store_true")
    args = parser.parse_args()
    weights = RUNS / "detect" / args.run / "weights" / "best.pt"
    val, test = load_split("val"), load_split("test")
    result = {}
    val_out = predict_one_stage(weights, args.imgsz, val)
    conf = best_conf(val, val_out)
    test_out = predict_one_stage(weights, args.imgsz, test)
    result["mot_giai_doan"] = {"run": args.run, "conf_chon_tren_val": conf, "val": evaluate(val, val_out, conf), "test": evaluate(test, test_out, conf)}
    print_report(f"Một giai đoạn {args.run} test (ngưỡng {conf} chọn trên val)", result["mot_giai_doan"]["test"])
    if args.two_stage:
        two_out, two_conf = predict_two_stage(test)
        result["hai_giai_doan"] = {"conf": two_conf, "test": evaluate(test, two_out, two_conf)}
        print_report(f"Hai giai đoạn (pipeline hiện tại) test (ngưỡng {two_conf})", result["hai_giai_doan"]["test"])
    out_path = MODELS / f"onestage_{args.run}_metrics.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nĐã lưu", out_path)


if __name__ == "__main__":
    main()
