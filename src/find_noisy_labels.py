import argparse
import json

import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Subset

from config import LESION_CLASSES, MODELS, PROCESSED, SEED
from train_classifier import seed_everything
from train_classifier_v2 import CropDataset, build_transforms, predict


def file_names(root):
    names = []
    for name in LESION_CLASSES:
        names += [f"{name}/{path.name}" for path in sorted((root / "train" / name).glob("*.jpg"))]
    return names


def main(args):
    seed_everything()
    device = "cuda"
    root = PROCESSED / args.data
    probe = timm.create_model(args.arch, pretrained=False)
    config = probe.pretrained_cfg
    train_tf, eval_tf = build_transforms(args.input, config.get("mean", (0.485, 0.456, 0.406)), config.get("std", (0.229, 0.224, 0.225)))
    train_view = CropDataset(root, ["train"], train_tf)
    eval_view = CropDataset(root, ["train"], eval_tf)
    names = file_names(root)
    labels = np.array([label for _, label in train_view.items])
    groups = np.array([name.split("/")[1].rsplit("_", 1)[0] for name in names])
    oof = np.zeros((len(labels), len(LESION_CLASSES)), dtype=np.float32)
    folds = StratifiedGroupKFold(args.folds, shuffle=True, random_state=SEED)
    for fold, (train_idx, hold_idx) in enumerate(folds.split(labels, labels, groups)):
        model = timm.create_model(args.arch, pretrained=True, num_classes=len(LESION_CLASSES), drop_rate=0.3).to(device)
        counts = np.bincount(labels[train_idx], minlength=len(LESION_CLASSES))
        weights = torch.tensor((counts.sum() / counts) ** 0.5, dtype=torch.float32)
        criterion = nn.CrossEntropyLoss(weight=(weights / weights.mean()).to(device), label_smoothing=0.1)
        loader = DataLoader(Subset(train_view, train_idx), batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.epochs * len(loader) + 1, pct_start=0.1)
        scaler = torch.amp.GradScaler()
        for epoch in range(args.epochs):
            model.train()
            for images, targets in loader:
                images, targets = images.to(device), targets.to(device)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = criterion(model(images), targets)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
        probs, _ = predict(model, DataLoader(Subset(eval_view, hold_idx), batch_size=64, num_workers=0), device)
        oof[hold_idx] = probs
        print(f"fold {fold + 1}/{args.folds} holdout acc {(probs.argmax(1) == labels[hold_idx]).mean():.4f}", flush=True)
        del model
        torch.cuda.empty_cache()

    given = oof[np.arange(len(labels)), labels]
    thresholds = np.array([oof[labels == k, k].mean() for k in range(len(LESION_CLASSES))])
    predicted = oof.argmax(1)
    confident_other = oof[np.arange(len(labels)), predicted] >= thresholds[predicted]
    suspect = (predicted != labels) & confident_other & (given < args.max_given)
    rows = [
        {"file": names[i], "label": LESION_CLASSES[labels[i]], "predicted": LESION_CLASSES[predicted[i]], "p_label": float(given[i])}
        for i in np.where(suspect)[0]
    ]
    summary = {
        "oof_accuracy": float((predicted == labels).mean()),
        "num_train": int(len(labels)),
        "num_suspect": len(rows),
        "per_class": {name: int(sum(r["label"] == name for r in rows)) for name in LESION_CLASSES},
        "suspects": rows,
    }
    (MODELS / "noisy_labels.json").write_text(json.dumps(summary, indent=2))
    np.save(MODELS / "cls_probs" / "train_oof.npy", oof)
    print(f"[NOISY] oof_acc {summary['oof_accuracy']:.4f} suspects {len(rows)} / {len(labels)} {summary['per_class']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="convnext_tiny.fb_in22k_ft_in1k")
    parser.add_argument("--data", default="cls_c3_s320")
    parser.add_argument("--input", type=int, default=224)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-given", type=float, default=0.25)
    main(parser.parse_args())
