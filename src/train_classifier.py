import argparse
import json
import random

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from config import LESION_CLASSES, MODELS, PROCESSED, SEED

CLS_DIR = PROCESSED / "cls"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
INPUT = 224

TRAIN_TF = transforms.Compose(
    [
        transforms.RandomResizedCrop(INPUT, scale=(0.65, 1.0), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(0.25, 0.25, 0.2, 0.02),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)
EVAL_TF = transforms.Compose([transforms.Resize((INPUT, INPUT)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class CropDataset(Dataset):
    def __init__(self, split, transform):
        self.items = []
        for label, name in enumerate(LESION_CLASSES):
            for path in sorted((CLS_DIR / split / name).glob("*.jpg")):
                with Image.open(path) as image:
                    self.items.append((image.convert("RGB"), label))
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        image, label = self.items[index]
        return self.transform(image), label


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


@torch.no_grad()
def predict(model, loader, device, tta=False):
    model.eval()
    probs, labels = [], []
    for images, targets in loader:
        images = images.to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(images).float().softmax(1)
            if tta:
                logits = logits + model(images.flip(3)).float().softmax(1) + model(images.flip(2)).float().softmax(1)
        probs.append(logits.cpu())
        labels.append(targets)
    probs = torch.cat(probs)
    return (probs / probs.sum(1, keepdim=True)).numpy(), torch.cat(labels).numpy()


def topk_accuracy(probs, labels, k):
    top = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean([label in row for label, row in zip(labels, top)]))


def summarize(probs, labels):
    preds = probs.argmax(1)
    five = labels != LESION_CLASSES.index("dark_spot")
    five_probs = probs[five][:, :5]
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
        "top2": topk_accuracy(probs, labels, 2),
        "top3": topk_accuracy(probs, labels, 3),
        "five_class_accuracy": accuracy_score(labels[five], five_probs.argmax(1)),
        "five_class_macro_f1": f1_score(labels[five], five_probs.argmax(1), average="macro"),
        "confusion": confusion_matrix(labels, preds, labels=list(range(len(LESION_CLASSES)))).tolist(),
        "report": classification_report(labels, preds, target_names=LESION_CLASSES, output_dict=True, zero_division=0),
    }


def train(arch, epochs, batch_size, lr):
    seed_everything()
    device = "cuda"
    train_set = CropDataset("train", TRAIN_TF)
    val_set = CropDataset("val", EVAL_TF)
    test_set = CropDataset("test", EVAL_TF)
    counts = np.bincount([label for _, label in train_set.items], minlength=len(LESION_CLASSES))
    sample_weights = [1.0 / np.sqrt(counts[label]) for _, label in train_set.items]
    sampler = torch.utils.data.WeightedRandomSampler(sample_weights, num_samples=len(train_set), replacement=True)
    train_loader = DataLoader(train_set, batch_size=batch_size, sampler=sampler, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=128, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=128, num_workers=0)

    model = timm.create_model(arch, pretrained=True, num_classes=len(LESION_CLASSES), drop_rate=0.3).to(device)
    class_weight = torch.tensor((counts.sum() / counts) ** 0.5, dtype=torch.float32)
    class_weight = (class_weight / class_weight.mean()).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weight, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    steps = epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler()

    best_f1, history = -1.0, []
    weight_path = MODELS / f"classifier_{arch}.pt"
    for epoch in range(epochs):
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
            running += loss.item()
        probs, labels = predict(model, val_loader, device)
        val_f1 = f1_score(labels, probs.argmax(1), average="macro")
        val_acc = accuracy_score(labels, probs.argmax(1))
        history.append({"epoch": epoch + 1, "loss": running / len(train_loader), "val_acc": val_acc, "val_f1": val_f1})
        print(f"{arch} epoch {epoch + 1}/{epochs} loss {running / len(train_loader):.4f} val_acc {val_acc:.4f} val_f1 {val_f1:.4f}", flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({"arch": arch, "classes": LESION_CLASSES, "state_dict": model.state_dict()}, weight_path)

    checkpoint = torch.load(weight_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    probs, labels = predict(model, test_loader, device, tta=True)
    result = {"arch": arch, "best_val_f1": best_f1, "history": history, "test": summarize(probs, labels)}
    (MODELS / f"classifier_{arch}_metrics.json").write_text(json.dumps(result, indent=2))
    test = result["test"]
    print(
        f"[TEST] {arch} acc {test['accuracy']:.4f} macroF1 {test['macro_f1']:.4f} top2 {test['top2']:.4f} "
        f"top3 {test['top3']:.4f} | 5-class acc {test['five_class_accuracy']:.4f} F1 {test['five_class_macro_f1']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", nargs="+", default=["efficientnet_b0", "resnet50", "convnext_tiny"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()
    for arch in args.arch:
        train(arch, args.epochs, args.batch, args.lr)
