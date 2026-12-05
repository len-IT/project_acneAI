import itertools
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import LESION_CLASSES, MODELS, PROCESSED
from eval_ensemble import load
from train_classifier import EVAL_TF, CropDataset, predict, summarize

V2_DATA = PROCESSED / "cls_c3_s320"
OLD_DATA = PROCESSED / "cls"
TARGET_ACCURACY = 0.85
OLD_ARCHS = ["efficientnet_b0", "resnet50", "convnext_tiny", "convnext_small"]


def keys(root, split):
    return [f"{name}/{path.name}" for name in LESION_CLASSES for path in sorted((root / split / name).glob("*.jpg"))]


def old_probs(device):
    loaders = {split: DataLoader(CropDataset(split, EVAL_TF), batch_size=128) for split in ("val", "test")}
    output = {}
    for arch in OLD_ARCHS:
        model = load(arch, device)
        for split, loader in loaders.items():
            probs, _ = predict(model, loader, device, tta=True)
            output[(f"v1_{arch}", split)] = dict(zip(keys(OLD_DATA, split), probs))
        del model
        torch.cuda.empty_cache()
    return output


def v2_probs():
    output = {}
    for path in sorted((MODELS / "cls_probs").glob("*.npz")):
        data = np.load(path)
        if any(len(data[split]) != len(keys(V2_DATA, split)) for split in ("val", "test")):
            print(f"skip {path.stem}: so mau khong khop tap day du", flush=True)
            continue
        for split in ("val", "test"):
            output[(path.stem, split)] = dict(zip(keys(V2_DATA, split), data[split]))
    return output


def main():
    probs = {**v2_probs(), **old_probs("cuda")}
    members = sorted({name for name, _ in probs})
    aligned, labels = {}, {}
    for split in ("val", "test"):
        common = sorted(set.intersection(*(set(probs[(m, split)]) for m in members)))
        labels[split] = np.array([LESION_CLASSES.index(k.split("/")[0]) for k in common])
        for m in members:
            aligned[(m, split)] = np.stack([probs[(m, split)][k] for k in common])
    rows = []
    for size in range(1, len(members) + 1):
        for combo in itertools.combinations(members, size):
            val = np.mean([aligned[(m, "val")] for m in combo], axis=0)
            rows.append({"members": list(combo), "val_accuracy": float((val.argmax(1) == labels["val"]).mean()),
                         "val_f1": summarize(val, labels["val"])["macro_f1"]})
    best = max(rows, key=lambda r: (r["val_f1"], r["val_accuracy"]))
    singles = {}
    for m in members:
        singles[m] = summarize(aligned[(m, "test")], labels["test"])
        print(f"{m:22s} test acc {singles[m]['accuracy']:.4f} F1 {singles[m]['macro_f1']:.4f}", flush=True)
    test_probs = np.mean([aligned[(m, "test")] for m in best["members"]], axis=0)
    val_probs = np.mean([aligned[(m, "val")] for m in best["members"]], axis=0)
    val_conf, val_ok = val_probs.max(1), val_probs.argmax(1) == labels["val"]
    candidates = [t for t in np.round(np.arange(0.3, 0.95, 0.01), 2) if val_ok[val_conf >= t].mean() >= TARGET_ACCURACY]
    threshold = float(min(candidates)) if candidates else 0.9
    test_conf, test_ok = test_probs.max(1), test_probs.argmax(1) == labels["test"]
    high_res = np.array(["/syed_" not in k for k in sorted(set.intersection(*(set(probs[(m, "test")]) for m in members)))])
    confident = {
        "threshold_from_val": threshold,
        "val_coverage": float((val_conf >= threshold).mean()),
        "val_accuracy": float(val_ok[val_conf >= threshold].mean()),
        "test_coverage": float((test_conf >= threshold).mean()),
        "test_accuracy": float(test_ok[test_conf >= threshold].mean()),
        "test_high_res_accuracy": float(test_ok[high_res].mean()),
        "test_high_res_coverage": float((test_conf[high_res] >= threshold).mean()),
        "test_high_res_confident_accuracy": float(test_ok[high_res & (test_conf >= threshold)].mean()),
    }
    test = summarize(test_probs, labels["test"])
    confidence = test_probs.max(1)
    order = np.argsort(-confidence)
    correct = test_probs.argmax(1) == labels["test"]
    coverage = {f"{c:.1f}": {"accuracy": float(correct[order[: int(len(order) * c)]].mean()),
                             "threshold": float(confidence[order[int(len(order) * c) - 1]])} for c in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)}
    groups = np.array([0, 0, 1, 1, 1, 2])
    group_probs = np.stack([test_probs[:, groups == g].sum(1) for g in range(3)], 1)
    test["three_group_accuracy"] = float((group_probs.argmax(1) == groups[labels["test"]]).mean())
    test["three_group_high_res_accuracy"] = float((group_probs.argmax(1) == groups[labels["test"]])[high_res].mean())
    result = {"arch": "ensemble_v2", "members": best["members"], "best_val_f1": best["val_f1"], "num_test": int(len(labels["test"])),
              "test": test, "coverage": coverage, "confident": confident, "singles": singles}
    (MODELS / "classifier_ensemble_v2_metrics.json").write_text(json.dumps(result, indent=2))
    np.save(MODELS / "cls_probs" / "ensemble_v2_test.npy", test_probs)
    print(f"[ENSEMBLE] {best['members']} acc {test['accuracy']:.4f} F1 {test['macro_f1']:.4f} top2 {test['top2']:.4f} "
          f"3group {test['three_group_accuracy']:.4f} confident {json.dumps(confident)}", flush=True)


if __name__ == "__main__":
    main()
