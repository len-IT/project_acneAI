import argparse
import json

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from timm.utils import ModelEmaV3
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from config import MODELS, PROCESSED
from train_classifier import seed_everything

WORK_IMAGES = PROCESSED / "work_images"


class FaceDataset(Dataset):
    def __init__(self, records, side, transform):
        self.items = []
        for record in records:
            with Image.open(WORK_IMAGES / f"{record['stem']}.jpg") as image:
                image = image.convert("RGB")
                image.thumbnail((side, side), Image.LANCZOS)
                self.items.append((record["stem"], image.copy(), record["level"]))
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        _, image, label = self.items[index]
        return self.transform(image), label


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for images, targets in loader:
        images = images.to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            total = model(images).float().softmax(1) + model(images.flip(3)).float().softmax(1)
        probs.append((total / 2).cpu())
        labels.append(targets)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def metrics(probs, labels):
    preds = probs.argmax(1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
        "qwk": cohen_kappa_score(labels, preds, weights="quadratic"),
        "confusion": confusion_matrix(labels, preds, labels=[0, 1, 2, 3]).tolist(),
    }


def train(args):
    seed_everything()
    device = "cuda"
    records = json.loads((PROCESSED / "acne04_meta.json").read_text())
    model = timm.create_model(args.arch, pretrained=True, num_classes=4, drop_rate=0.3, drop_path_rate=0.2).to(device)
    config = model.pretrained_cfg
    mean, std = config.get("mean", (0.485, 0.456, 0.406)), config.get("std", (0.229, 0.224, 0.225))
    side = int(args.input * 1.15)
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(args.input, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(12),
            transforms.ColorJitter(0.15, 0.15, 0.1, 0.01),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    eval_tf = transforms.Compose(
        [transforms.Resize((args.input, args.input)), transforms.ToTensor(), transforms.Normalize(mean, std)]
    )
    train_set = FaceDataset([r for r in records if r["split"] == "train"], side, train_tf)
    val_set = FaceDataset([r for r in records if r["split"] == "val"], side, eval_tf)
    test_set = FaceDataset([r for r in records if r["split"] == "test"], side, eval_tf)
    counts = np.bincount([label for _, _, label in train_set.items], minlength=4)
    weights = torch.tensor((counts.sum() / counts) ** 0.5, dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=(weights / weights.mean()).to(device), label_smoothing=0.1)
    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=16, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=16, num_workers=0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_loader) + 1, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    ema = ModelEmaV3(model, decay=0.995)
    weight_path = MODELS / "severity_cnn.pt"
    best, history = (-1.0, -1.0), []
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = criterion(model(images), targets)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)
            running += loss.item()
        val = metrics(*predict(ema.module, val_loader, device))
        history.append({"epoch": epoch + 1, "loss": running / len(train_loader), **{k: val[k] for k in ("accuracy", "qwk")}})
        print(f"severity epoch {epoch + 1}/{args.epochs} loss {running / len(train_loader):.4f} val_acc {val['accuracy']:.4f} val_qwk {val['qwk']:.4f}", flush=True)
        score = (val["accuracy"], val["qwk"])
        if score > best:
            best = score
            torch.save({"arch": args.arch, "input": args.input, "state_dict": ema.module.state_dict()}, weight_path)

    model.load_state_dict(torch.load(weight_path, map_location=device)["state_dict"])
    val_probs, val_labels = predict(model, val_loader, device)
    test_probs, test_labels = predict(model, test_loader, device)
    np.savez(
        MODELS / "severity_cnn_probs.npz",
        val=val_probs, val_stems=[s for s, _, _ in val_set.items], test=test_probs, test_stems=[s for s, _, _ in test_set.items],
    )
    result = {"arch": args.arch, "input": args.input, "history": history, "val": metrics(val_probs, val_labels), "test": metrics(test_probs, test_labels)}
    (MODELS / "severity_cnn_metrics.json").write_text(json.dumps(result, indent=2))
    print(f"[TEST] severity_cnn acc {result['test']['accuracy']:.4f} F1 {result['test']['macro_f1']:.4f} QWK {result['test']['qwk']:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="convnext_small.fb_in22k_ft_in1k")
    parser.add_argument("--input", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    train(parser.parse_args())
