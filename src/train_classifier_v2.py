import argparse
import json

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy
from timm.utils import ModelEmaV3
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from config import LESION_CLASSES, MODELS, PROCESSED
from train_classifier import seed_everything, summarize

PROBS_DIR = MODELS / "cls_probs"


def build_transforms(input_size, mean, std):
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(input_size, scale=(0.55, 1.0), ratio=(0.8, 1.25)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(25),
            transforms.ColorJitter(0.2, 0.2, 0.15, 0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.12)),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize(int(input_size / 0.9)),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return train_tf, eval_tf


def low_resolution_stems(min_side):
    if not min_side:
        return frozenset()
    records = json.loads((PROCESSED / "syed_meta.json").read_text())
    return frozenset(r["stem"] for r in records if max(r["width"], r["height"]) < min_side)


def crop_stem(path):
    return path.stem.rsplit("_", 1)[0]


class CropDataset(Dataset):
    def __init__(self, root, splits, transform, exclude=frozenset(), skip_stems=frozenset()):
        self.items = []
        for split in splits:
            for label, name in enumerate(LESION_CLASSES):
                for path in sorted((root / split / name).glob("*.jpg")):
                    if split == "train" and f"{name}/{path.name}" in exclude:
                        continue
                    if crop_stem(path) in skip_stems:
                        continue
                    with Image.open(path) as image:
                        self.items.append((image.convert("RGB"), label))
        self.transform = transform

    def add_pseudo(self, threshold):
        probs = json.loads((PROCESSED / "cls_pseudo" / "probs.json").read_text())
        added = 0
        for name, prob in sorted(probs.items()):
            if max(prob) >= threshold:
                self.items.append((PROCESSED / "cls_pseudo" / name, int(np.argmax(prob))))
                added += 1
        return added

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        image, label = self.items[index]
        if not isinstance(image, Image.Image):
            with Image.open(image) as loaded:
                image = loaded.convert("RGB")
        return self.transform(image), label


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for images, targets in loader:
        images = images.to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            total = 0
            for view in (images, images.flip(3), images.flip(2), images.flip(2).flip(3)):
                total = total + model(view).float().softmax(1)
        probs.append((total / 4).cpu())
        labels.append(targets)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def layer_groups(model, lr, decay):
    names = [name for name, _ in model.named_parameters()]
    depth = len(names)
    groups = []
    for index, (name, param) in enumerate(model.named_parameters()):
        is_head = any(key in name for key in ("head", "classifier", "fc."))
        scale = 1.0 if is_head else decay ** ((depth - index) / depth * 10)
        no_decay = param.ndim == 1 or name.endswith(".bias")
        groups.append({"params": [param], "lr": lr * scale, "weight_decay": 0.0 if no_decay else 0.05})
    return groups


def train(args):
    seed_everything()
    device = "cuda"
    root = PROCESSED / args.data
    model = timm.create_model(
        args.arch, pretrained=True, num_classes=len(LESION_CLASSES), drop_rate=0.3, drop_path_rate=args.drop_path,
        **({"img_size": args.input} if "vit" in args.arch or "eva" in args.arch else {}),
    ).to(device)
    config = model.pretrained_cfg
    train_tf, eval_tf = build_transforms(args.input, config.get("mean", (0.485, 0.456, 0.406)), config.get("std", (0.229, 0.224, 0.225)))
    train_splits = ["train", "val"] if args.full else ["train"]
    exclude = frozenset(r["file"] for r in json.loads((MODELS / "noisy_labels.json").read_text())["suspects"]) if args.clean else frozenset()
    skip = low_resolution_stems(args.min_side)
    train_set = CropDataset(root, train_splits, train_tf, exclude, skip)
    pseudo = train_set.add_pseudo(args.pseudo_thr) if args.pseudo_thr else 0
    print(f"train crops {len(train_set)} excluded {len(exclude)} pseudo {pseudo} low-res stems {len(skip)}", flush=True)
    val_set = CropDataset(root, ["val"], eval_tf, skip_stems=skip)
    test_set = CropDataset(root, ["test"], eval_tf)
    test_names = [path for name in LESION_CLASSES for path in sorted((root / "test" / name).glob("*.jpg"))]
    test_high_res = np.array([crop_stem(path) not in low_resolution_stems(1000) for path in test_names])
    counts = np.bincount([label for _, label in train_set.items], minlength=len(LESION_CLASSES))
    sample_weights = [1.0 / counts[label] ** args.balance for _, label in train_set.items]
    sampler = torch.utils.data.WeightedRandomSampler(sample_weights, num_samples=len(train_set), replacement=True)
    train_loader = DataLoader(train_set, batch_size=args.batch, sampler=sampler, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=64, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=64, num_workers=0)

    mixup = Mixup(mixup_alpha=0.4, cutmix_alpha=1.0, prob=args.mix, label_smoothing=0.1, num_classes=len(LESION_CLASSES))
    criterion = SoftTargetCrossEntropy()
    optimizer = torch.optim.AdamW(layer_groups(model, args.lr, args.llrd), lr=args.lr)
    steps = args.epochs * (len(train_loader) // args.accum)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[group["lr"] for group in optimizer.param_groups], total_steps=steps + 1, pct_start=0.08
    )
    scaler = torch.amp.GradScaler()
    ema = ModelEmaV3(model, decay=args.ema)

    tag = args.tag or f"{args.arch.split('.')[0]}_{args.input}"
    weight_path = MODELS / f"classifier_v2_{tag}.pt"
    best_f1, history = -1.0, []
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for step, (images, targets) in enumerate(train_loader):
            images, targets = images.to(device), targets.to(device)
            images, soft = mixup(images, targets)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = criterion(model(images), soft) / args.accum
            scaler.scale(loss).backward()
            if (step + 1) % args.accum == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                ema.update(model)
            running += loss.item() * args.accum
        probs, labels = predict(ema.module, val_loader, device)
        val_acc = accuracy_score(labels, probs.argmax(1))
        val_f1 = f1_score(labels, probs.argmax(1), average="macro")
        history.append({"epoch": epoch + 1, "loss": running / len(train_loader), "val_acc": val_acc, "val_f1": val_f1})
        print(f"{tag} epoch {epoch + 1}/{args.epochs} loss {running / len(train_loader):.4f} val_acc {val_acc:.4f} val_f1 {val_f1:.4f}", flush=True)
        if args.full or val_f1 > best_f1:
            best_f1 = max(best_f1, val_f1)
            torch.save({"arch": args.arch, "input": args.input, "classes": LESION_CLASSES, "state_dict": ema.module.state_dict()}, weight_path)

    checkpoint = torch.load(weight_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    PROBS_DIR.mkdir(exist_ok=True)
    val_probs, val_labels = predict(model, val_loader, device)
    test_probs, test_labels = predict(model, test_loader, device)
    np.savez(PROBS_DIR / f"{tag}.npz", val=val_probs, val_labels=val_labels, test=test_probs, test_labels=test_labels)
    result = {
        "arch": args.arch, "tag": tag, "args": vars(args), "best_val_f1": best_f1, "history": history,
        "test": summarize(test_probs, test_labels),
        "test_high_res": summarize(test_probs[test_high_res], test_labels[test_high_res]),
    }
    (MODELS / f"classifier_v2_{tag}_metrics.json").write_text(json.dumps(result, indent=2))
    test = result["test"]
    high = result["test_high_res"]
    print(f"[TEST] {tag} acc {test['accuracy']:.4f} macroF1 {test['macro_f1']:.4f} top2 {test['top2']:.4f} | "
          f"high-res acc {high['accuracy']:.4f} F1 {high['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="convnext_small.fb_in22k_ft_in1k")
    parser.add_argument("--data", default="cls_c3_s320")
    parser.add_argument("--input", type=int, default=288)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--llrd", type=float, default=0.8)
    parser.add_argument("--drop-path", type=float, default=0.2)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--mix", type=float, default=0.5)
    parser.add_argument("--balance", type=float, default=0.5)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--min-side", type=int, default=0)
    parser.add_argument("--pseudo-thr", type=float, default=0.0)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    train(args)
