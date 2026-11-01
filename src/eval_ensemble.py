import itertools
import json

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader

from config import LESION_CLASSES, MODELS
from train_classifier import EVAL_TF, CropDataset, predict, summarize


def load(arch, device):
    checkpoint = torch.load(MODELS / f"classifier_{arch}.pt", map_location=device)
    model = timm.create_model(arch, pretrained=False, num_classes=len(LESION_CLASSES))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def main():
    device = "cuda"
    archs = sorted(p.stem.replace("classifier_", "").replace("_metrics", "") for p in MODELS.glob("classifier_*_metrics.json"))
    archs = [a for a in archs if a != "ensemble"]
    loaders = {split: DataLoader(CropDataset(split, EVAL_TF), batch_size=128) for split in ("val", "test")}
    probs = {}
    for arch in archs:
        model = load(arch, device)
        for split, loader in loaders.items():
            probs[(arch, split)], labels = predict(model, loader, device, tta=True)
            probs[("labels", split)] = labels
        del model
        torch.cuda.empty_cache()
    best_combo, best_f1 = None, -1.0
    for size in range(1, len(archs) + 1):
        for combo in itertools.combinations(archs, size):
            val = np.mean([probs[(a, "val")] for a in combo], axis=0)
            f1 = summarize(val, probs[("labels", "val")])["macro_f1"]
            print("val", combo, round(f1, 4))
            if f1 > best_f1:
                best_combo, best_f1 = combo, f1
    test = np.mean([probs[(a, "test")] for a in best_combo], axis=0)
    result = {"arch": "ensemble", "members": list(best_combo), "best_val_f1": best_f1, "history": [], "test": summarize(test, probs[("labels", "test")])}
    (MODELS / "classifier_ensemble_metrics.json").write_text(json.dumps(result, indent=2))
    t = result["test"]
    print(f"[ENSEMBLE] {best_combo} acc {t['accuracy']:.4f} macroF1 {t['macro_f1']:.4f} top2 {t['top2']:.4f} top3 {t['top3']:.4f}")


if __name__ == "__main__":
    main()
