import json
from collections import Counter

import joblib
import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

from config import LESION_CLASSES, LESION_VI, MODELS, SEVERITY_VI
from detector_infer import detect, detect_full, parse_pass, to_work_size
from prepare_classifier import CONTEXT, CROP_SIZE, MIN_SIDE
from treatment_kb import FEATURES, build_advice, guideline_label

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
EVAL_TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
V2_CONTEXT, V2_CROP = 3.0, 320
LOW_RESOLUTION_SIDE = 1000


def crop_box(image, box, context, size):
    x1, y1, x2, y2 = box
    side = max(MIN_SIDE, max(x2 - x1, y2 - y1) * context)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    crop = image.crop((int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)))
    return crop.resize((size, size), Image.LANCZOS)


def build_model(checkpoint, num_classes):
    arch = checkpoint["arch"]
    extra = {"img_size": checkpoint["input"]} if "input" in checkpoint and ("vit" in arch or "eva" in arch) else {}
    model = timm.create_model(arch, pretrained=False, num_classes=num_classes, **extra)
    model.load_state_dict(checkpoint["state_dict"])
    return model


def member_spec(name):
    if name.startswith("v1_"):
        return MODELS / f"classifier_{name[3:]}.pt", False
    if (MODELS / f"classifier_v2_{name}.pt").exists():
        return MODELS / f"classifier_v2_{name}.pt", True
    return MODELS / f"classifier_{name}.pt", False


def views(batch, four):
    flips = [batch, batch.flip(3), batch.flip(2)]
    return flips + [batch.flip(2).flip(3)] if four else flips


def count_features(types, scores, conf):
    counts = Counter(t for t, s in zip(types, scores) if s >= conf)
    row = {name: int(counts.get(name, 0)) for name in LESION_CLASSES}
    row["comedonal"] = row["blackhead"] + row["whitehead"]
    row["inflammatory"] = row["papule"] + row["pustule"]
    row["total_lesions"] = row["comedonal"] + row["inflammatory"] + row["nodule"]
    return row


def severity_features(scores, boxes, image_area):
    scores = np.asarray(scores)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) if len(boxes) else np.zeros(0)
    feats = {f"count_conf_{int(c * 100)}": int((scores >= c).sum()) for c in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)}
    feats["score_sum"] = float(scores[scores >= 0.1].sum()) if len(scores) else 0.0
    feats["mean_area_ratio"] = float(areas[scores >= 0.3].mean() / image_area) if (scores >= 0.3).any() else 0.0
    return feats


class AcnePipeline:
    def __init__(self, detector_path=None, classifier_path=None, conf=None, device="cuda"):
        self.device = device if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"
        config_path = MODELS / "pipeline_config.json"
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        self.mode = config.get("detector_mode", "sliced")
        self.imgsz = config.get("detector_imgsz", 640)
        self.conf = conf if conf is not None else config.get("detector_conf", 0.3)
        self.type_threshold = float(config.get("classifier_conf_threshold", 0.0))
        self.screening_conf = float(config.get("screening_conf", 0.05))
        self.screening_input_conf = float(config.get("screening_input_conf", 0.01))
        weights = {"b2": detector_path or MODELS / "detector.pt", **{k: MODELS / v for k, v in config.get("detector_weights", {}).items()}}
        loaded = {}
        for key, path in weights.items():
            loaded[key] = YOLO(str(path))
            loaded[key].overrides["device"] = 0 if self.device == "cuda" else "cpu"
        self.detector = loaded["b2"]
        self.realtime_detector = loaded["b2"]
        self.realtime_imgsz = int(config.get("realtime_imgsz", 1280))
        self.realtime_conf = float(config.get("realtime_conf", self.conf))
        self.realtime_views = bool(config.get("realtime_flip_views", True))
        if self.mode == "wbf" and config.get("detector_passes"):
            self.detector = [(loaded[key], size, augment) for key, size, augment in map(parse_pass, config["detector_passes"])]
        members = config.get("classifier_members") or []
        specs = [(classifier_path, False)] if classifier_path else [member_spec(name) for name in members] or [(MODELS / "classifier.pt", False)]
        self.classifiers = []
        for path, is_v2 in specs:
            checkpoint = torch.load(path, map_location=self.device)
            self.classes = checkpoint["classes"]
            model = build_model(checkpoint, len(self.classes)).to(self.device).eval()
            if is_v2:
                cfg = model.pretrained_cfg
                size = checkpoint["input"]
                transform = transforms.Compose(
                    [
                        transforms.Resize(int(size / 0.9)),
                        transforms.CenterCrop(size),
                        transforms.ToTensor(),
                        transforms.Normalize(cfg.get("mean", MEAN), cfg.get("std", STD)),
                    ]
                )
                self.classifiers.append((model, transform, V2_CONTEXT, V2_CROP, True))
            else:
                self.classifiers.append((model, EVAL_TF, CONTEXT, CROP_SIZE, False))
        realtime_member = config.get("realtime_classifier")
        realtime_index = members.index(realtime_member) if realtime_member in members and not classifier_path else 0
        self.realtime_classifiers = [self.classifiers[realtime_index]]
        self.severity_cnn = None
        self.severity_cnn_weight = float(config.get("severity_cnn_weight", 0.0))
        cnn_path = MODELS / "severity_cnn.pt"
        if self.severity_cnn_weight > 0 and cnn_path.exists():
            checkpoint = torch.load(cnn_path, map_location=self.device)
            model = timm.create_model(checkpoint["arch"], pretrained=False, num_classes=4)
            model.load_state_dict(checkpoint["state_dict"])
            cfg = model.pretrained_cfg
            size = checkpoint["input"]
            self.severity_cnn = (
                model.to(self.device).eval(),
                transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(cfg.get("mean", MEAN), cfg.get("std", STD))]),
                int(size * 1.15),
            )
        self.severity_model = self._load("severity_model.joblib")
        self.treatment_model = self._load("treatment_model.joblib")

    @staticmethod
    def _load(name):
        path = MODELS / name
        return joblib.load(path) if path.exists() else None

    @torch.no_grad()
    def classify(self, image, boxes, classifiers=None, flip_views=True):
        if len(boxes) == 0:
            return [], np.zeros((0, len(self.classes)))
        classifiers = classifiers or self.classifiers
        total = 0
        for model, transform, context, crop_size, four in classifiers:
            crops = [transform(crop_box(image, box, context, crop_size)) for box in boxes]
            member = []
            for start in range(0, len(crops), 64):
                batch = torch.stack(crops[start : start + 64]).to(self.device)
                batch_views = views(batch, four) if flip_views else [batch]
                member.append((sum(model(v).float().softmax(1) for v in batch_views) / len(batch_views)).cpu())
            total = total + torch.cat(member)
        probs = (total / len(classifiers)).numpy()
        return [self.classes[i] for i in probs.argmax(1)], probs

    def classify_realtime(self, image, boxes):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            return self.classify(image, boxes, self.realtime_classifiers, self.realtime_views)[1]

    def run_realtime(self, image, session=None):
        image = image.convert("RGB")
        work_image, scale = to_work_size(image)
        boxes, scores = detect_full(self.realtime_detector, work_image, self.realtime_imgsz, conf=self.realtime_conf)
        boxes = boxes / scale
        classified = len(boxes)
        if session is None or len(boxes) == 0:
            probs = self.classify_realtime(image, boxes)
        else:
            probs, classified = session.resolve(boxes, image.size, lambda pending: self.classify_realtime(image, pending))
        types = [self.classes[i] for i in probs.argmax(1)] if len(boxes) else []
        counts = Counter(types)
        return {
            "lesions": [
                {
                    "box": [round(float(v), 1) for v in box],
                    "score": round(float(score), 3),
                    "type": kind,
                    "type_vi": LESION_VI[kind],
                    "type_conf": round(float(p.max()), 3),
                }
                for box, score, kind, p in zip(boxes, scores, types, probs)
            ],
            "counts": {name: int(counts.get(name, 0)) for name in LESION_CLASSES},
            "total_lesions": int(sum(counts.get(name, 0) for name in LESION_CLASSES if name != "dark_spot")),
            "image_size": list(image.size),
            "display_conf": self.realtime_conf,
            "classified": classified,
        }

    @torch.no_grad()
    def severity_cnn_probs(self, image):
        model, transform, side = self.severity_cnn
        work_image, _ = to_work_size(image)
        work_image = work_image.copy()
        work_image.thumbnail((side, side), Image.LANCZOS)
        batch = transform(work_image).unsqueeze(0).to(self.device)
        return ((model(batch).float().softmax(1) + model(batch.flip(3)).float().softmax(1)) / 2).cpu().numpy()[0]

    def analyze_lesions(self, image, low_conf=0.1):
        image = image.convert("RGB")
        boxes, scores, _, _ = detect(self.detector, image, mode=self.mode, imgsz=self.imgsz, conf=low_conf)
        types, probs = self.classify(image, boxes)
        return boxes, scores, types, probs, image.width * image.height

    def run(self, image, profile=None, screening=False):
        profile = profile or {}
        image = image.convert("RGB")
        boxes, scores, types, probs, image_area = self.analyze_lesions(image)
        keep = scores >= self.conf
        counts = count_features(types, scores, self.conf)
        sev_feats = severity_features(scores, boxes, image_area)
        sev_feats.update({f"n_{k}": counts[k] for k in LESION_CLASSES})
        if self.severity_model is not None:
            tabular = np.array([[sev_feats[k] for k in self.severity_model["features"]]])
            severity_probs = self.severity_model["model"].predict_proba(tabular)[0]
            if self.severity_cnn is not None:
                severity_probs = self.severity_cnn_weight * self.severity_cnn_probs(image) + (1 - self.severity_cnn_weight) * severity_probs
            severity = int(np.argmax(severity_probs))
        else:
            total = counts["total_lesions"]
            severity = 0 if total <= 5 else 1 if total <= 20 else 2 if total <= 50 else 3
        row = {
            **counts,
            "severity": severity,
            "age_group": int(profile.get("age_group", 2)),
            "is_female": int(profile.get("is_female", 0)),
            "pregnant": int(profile.get("pregnant", 0)),
            "sensitive_skin": int(profile.get("sensitive_skin", 0)),
            **sev_feats,
        }
        if self.treatment_model is not None:
            model = self.treatment_model
            features = np.array([[row[k] for k in model["features"]]])
            label = model["labels"][int(model["model"].predict(features)[0])]
            proba = model["model"].predict_proba(features)[0]
            confidence = float(proba.max())
        else:
            label, confidence = guideline_label(row), 1.0
        lesions = self.lesion_list(boxes, scores, types, probs, keep)
        mode_info = {"mode": "accurate", "display_conf": self.conf}
        if screening:
            s_boxes, s_scores, s_types, s_probs, _ = self.analyze_lesions(image, low_conf=self.screening_input_conf)
            lesions = self.lesion_list(s_boxes, s_scores, s_types, s_probs, s_scores >= self.screening_conf)
            mode_info = {
                "mode": "screening",
                "display_conf": self.screening_conf,
                "suspect_lesions": sum(lesion["suspect"] for lesion in lesions),
            }
        return {
            "lesions": lesions,
            "counts": {name: counts[name] for name in LESION_CLASSES},
            "counts_vi": {LESION_VI[name]: counts[name] for name in LESION_CLASSES},
            "total_lesions": counts["total_lesions"],
            "severity": severity,
            "severity_vi": SEVERITY_VI[severity],
            "treatment": {**build_advice(label, row), "confidence": round(confidence, 3)},
            "image_size": list(image.size),
            "uncertain_lesions": sum(not lesion["type_confident"] for lesion in lesions),
            "low_resolution": max(image.size) < LOW_RESOLUTION_SIDE,
            **mode_info,
        }

    def lesion_list(self, boxes, scores, types, probs, keep):
        return [
            {
                "box": [round(float(v), 1) for v in box],
                "score": round(float(score), 3),
                "type": kind,
                "type_vi": LESION_VI[kind],
                "type_conf": round(float(p.max()), 3),
                "type_confident": bool(p.max() >= self.type_threshold),
                "suspect": bool(score < self.conf),
            }
            for box, score, kind, p, k in zip(boxes, scores, types, probs, keep)
            if k
        ]
