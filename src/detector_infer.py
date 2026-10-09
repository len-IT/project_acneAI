import numpy as np
import torch
from ensemble_boxes import weighted_boxes_fusion
from PIL import Image
from torchvision.ops import nms

from config import TILE, TILE_STRIDE, WORK_SIDE


def tile_origins(length):
    if length <= TILE:
        return [0]
    origins = list(range(0, length - TILE + 1, TILE_STRIDE))
    if origins[-1] != length - TILE:
        origins.append(length - TILE)
    return origins


def to_work_size(image):
    image = image.convert("RGB")
    scale = min(1.0, WORK_SIDE / max(image.size))
    if scale < 1.0:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    return image, scale


def merge(boxes, scores, iou):
    if len(boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0)
    boxes_t = torch.tensor(np.array(boxes), dtype=torch.float32)
    scores_t = torch.tensor(np.array(scores), dtype=torch.float32)
    keep = nms(boxes_t, scores_t, iou).numpy()
    return boxes_t[keep].numpy(), scores_t[keep].numpy()


def detect_full(model, work_image, imgsz, conf=0.01, iou=0.5, augment=False):
    result = model.predict(
        np.array(work_image)[:, :, ::-1], imgsz=imgsz, conf=conf, iou=iou, verbose=False, max_det=1000, augment=augment
    )[0]
    return result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()


WBF_PASSES = ((1280, False), (1280, True), (1536, False))


def parse_pass(name):
    parts = name.split("_")
    return parts[0], int(parts[1]), "tta" in parts[2:]


def detect_wbf(passes, work_image, conf=0.01, iou=0.5, fusion_iou=0.6):
    scale = np.array([work_image.width, work_image.height] * 2, dtype=np.float32)
    boxes, scores = [], []
    for model, imgsz, augment in passes:
        pass_boxes, pass_scores = detect_full(model, work_image, imgsz, conf=conf, iou=iou, augment=augment)
        boxes.append(np.clip(pass_boxes / scale, 0, 1).tolist())
        scores.append(pass_scores.tolist())
    fused, fused_scores, _ = weighted_boxes_fusion(
        boxes, scores, [[0] * len(s) for s in scores], iou_thr=fusion_iou, skip_box_thr=conf, conf_type="avg"
    )
    return np.array(fused).reshape(-1, 4) * scale, np.array(fused_scores)


def detect_sliced(model, work_image, conf=0.01, iou=0.5, batch=8):
    array = np.array(work_image)[:, :, ::-1]
    height, width = array.shape[:2]
    origins = [(tx, ty) for ty in tile_origins(height) for tx in tile_origins(width)]
    boxes, scores = [], []
    for start in range(0, len(origins), batch):
        chunk = origins[start : start + batch]
        tiles = []
        for tx, ty in chunk:
            tile = array[ty : ty + TILE, tx : tx + TILE]
            if tile.shape[0] < TILE or tile.shape[1] < TILE:
                padded = np.full((TILE, TILE, 3), 114, dtype=np.uint8)
                padded[: tile.shape[0], : tile.shape[1]] = tile
                tile = padded
            tiles.append(np.ascontiguousarray(tile))
        results = model.predict(tiles, imgsz=TILE, conf=conf, iou=iou, verbose=False, max_det=500)
        for (tx, ty), result in zip(chunk, results):
            for box, score in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                x1, y1, x2, y2 = box
                boxes.append([min(x1 + tx, width), min(y1 + ty, height), min(x2 + tx, width), min(y2 + ty, height)])
                scores.append(float(score))
    return merge(boxes, scores, iou)


def detect(model, image, mode="sliced", imgsz=640, conf=0.01, iou=0.5):
    work_image, scale = to_work_size(image)
    if mode == "sliced":
        boxes, scores = detect_sliced(model, work_image, conf=conf, iou=iou)
    elif mode == "wbf":
        passes = model if isinstance(model, list) else [(model, size, augment) for size, augment in WBF_PASSES]
        boxes, scores = detect_wbf(passes, work_image, conf=conf, iou=iou)
    else:
        boxes, scores = detect_full(model, work_image, imgsz, conf=conf, iou=iou)
    return boxes / scale, scores, work_image, scale
