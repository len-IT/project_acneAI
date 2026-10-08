import io
import json
import random
import re
import shutil

import pyarrow.parquet as pq
from PIL import Image

from config import PROCESSED, RAW, SEED, SYED_CLASSES, TILE, TILE_STRIDE, WORK_SIDE

WORK_DIR = PROCESSED / "work_images"
FULL_DIR = PROCESSED / "det_full"
TILE_DIR = PROCESSED / "det_tiles"


def iter_rows(files, columns):
    for file in sorted(files):
        parquet = pq.ParquetFile(file)
        for batch in parquet.iter_batches(batch_size=4, columns=columns):
            yield from batch.to_pylist()


def resize_to_work(image):
    image = image.convert("RGB")
    width, height = image.size
    scale = min(1.0, WORK_SIDE / max(width, height))
    if scale < 1.0:
        image = image.resize((round(width * scale), round(height * scale)), Image.LANCZOS)
    return image, scale


def load_acne04():
    random.seed(SEED)
    records = []
    for row in iter_rows((RAW / "acne04").glob("*.parquet"), ["image", "file_name", "level", "lesion_boxes", "split"]):
        image, scale = resize_to_work(Image.open(io.BytesIO(row["image"]["bytes"])))
        stem = row["file_name"].rsplit(".", 1)[0]
        image.save(WORK_DIR / f"{stem}.jpg", quality=95)
        boxes = row["lesion_boxes"]
        lesions = [
            [x1 * scale, y1 * scale, x2 * scale, y2 * scale]
            for x1, y1, x2, y2 in zip(boxes["xmin"], boxes["ymin"], boxes["xmax"], boxes["ymax"])
        ]
        split = row["split"]
        if split == "train" and random.random() < 0.1:
            split = "val"
        records.append(
            {
                "stem": stem,
                "source": "acne04",
                "split": split,
                "level": row["level"],
                "width": image.width,
                "height": image.height,
                "boxes": lesions,
            }
        )
    return records


def load_syed(acne04_split):
    split_map = {"train": "train", "valid": "val", "test": "test"}
    records = []
    for split_name in ("train", "valid", "test"):
        for row in iter_rows((RAW / "syed").glob(f"{split_name}-*.parquet"), None):
            base = re.sub(r"\.rf\..*", "", row["image_path"].split("/")[-1])
            match = re.match(r"(levle\d_\d+)_jpg$", base)
            original = Image.open(io.BytesIO(row["image"]["bytes"]))
            if match and match.group(1) in acne04_split:
                stem = match.group(1)
                split = acne04_split[stem]
                with Image.open(WORK_DIR / f"{stem}.jpg") as work:
                    width, height = work.size
            else:
                stem = "syed_" + re.sub(r"[^A-Za-z0-9_]", "_", base)[:60]
                split = split_map[split_name]
                image, _ = resize_to_work(original)
                image.save(WORK_DIR / f"{stem}.jpg", quality=95)
                width, height = image.size
            typed = []
            for obj in json.loads(row["annotations"]):
                cx, cy = obj["center_x"] * width, obj["center_y"] * height
                bw, bh = obj["width"] * width, obj["height"] * height
                typed.append(
                    {
                        "cls": SYED_CLASSES[obj["class_id"]],
                        "box": [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2],
                    }
                )
            records.append(
                {
                    "stem": stem,
                    "source": "syed",
                    "split": split,
                    "width": width,
                    "height": height,
                    "typed": typed,
                }
            )
    return records


def yolo_line(box, width, height):
    x1, y1, x2, y2 = box
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"


def tile_origins(length):
    if length <= TILE:
        return [0]
    origins = list(range(0, length - TILE + 1, TILE_STRIDE))
    if origins[-1] != length - TILE:
        origins.append(length - TILE)
    return origins


def write_detection_sets(det_records, full_dir=FULL_DIR, tile_dir=TILE_DIR):
    for folder in (full_dir, tile_dir):
        if folder.exists():
            shutil.rmtree(folder)
    rng = random.Random(SEED)
    stats = {"full": {}, "tiles": {}}
    for record in det_records:
        split = record["split"]
        for kind in ("images", "labels"):
            (full_dir / kind / split).mkdir(parents=True, exist_ok=True)
            (tile_dir / kind / split).mkdir(parents=True, exist_ok=True)
        source = WORK_DIR / f"{record['stem']}.jpg"
        shutil.copy(source, full_dir / "images" / split / source.name)
        lines = [line for line in (yolo_line(b, record["width"], record["height"]) for b in record["boxes"]) if line]
        (full_dir / "labels" / split / f"{record['stem']}.txt").write_text("\n".join(lines))
        stats["full"][split] = stats["full"].get(split, 0) + 1
        if split == "test":
            continue
        with Image.open(source) as image:
            image = image.convert("RGB")
            for ty in tile_origins(record["height"]):
                for tx in tile_origins(record["width"]):
                    tile_lines = []
                    for x1, y1, x2, y2 in record["boxes"]:
                        cx1, cy1 = max(x1, tx), max(y1, ty)
                        cx2, cy2 = min(x2, tx + TILE), min(y2, ty + TILE)
                        if cx2 <= cx1 or cy2 <= cy1:
                            continue
                        visible = (cx2 - cx1) * (cy2 - cy1) / max(1e-6, (x2 - x1) * (y2 - y1))
                        if visible < 0.4:
                            continue
                        line = yolo_line([cx1 - tx, cy1 - ty, cx2 - tx, cy2 - ty], TILE, TILE)
                        if line:
                            tile_lines.append(line)
                    if not tile_lines and rng.random() > 0.15:
                        continue
                    crop = image.crop((tx, ty, tx + TILE, ty + TILE))
                    name = f"{record['stem']}_{tx}_{ty}"
                    crop.save(tile_dir / "images" / split / f"{name}.jpg", quality=95)
                    (tile_dir / "labels" / split / f"{name}.txt").write_text("\n".join(tile_lines))
                    stats["tiles"][split] = stats["tiles"].get(split, 0) + 1
    for folder, splits in ((full_dir, ("train", "val", "test")), (tile_dir, ("train", "val"))):
        yaml_lines = [f"path: {folder.as_posix()}"]
        for split in splits:
            yaml_lines.append(f"{split}: images/{split}")
        if folder == tile_dir:
            yaml_lines.append("test: images/val")
        yaml_lines += ["names:", "  0: acne"]
        (folder / "data.yaml").write_text("\n".join(yaml_lines) + "\n")
    return stats


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    acne04 = load_acne04()
    acne04_split = {r["stem"]: r["split"] for r in acne04}
    syed = load_syed(acne04_split)
    det_records = list(acne04)
    for record in syed:
        if record["stem"].startswith("syed_"):
            boxes = [t["box"] for t in record["typed"] if t["cls"] != "dark_spot"]
            det_records.append({**record, "boxes": boxes})
    (PROCESSED / "acne04_meta.json").write_text(json.dumps(acne04))
    (PROCESSED / "syed_meta.json").write_text(json.dumps(syed))
    stats = write_detection_sets(det_records)
    print(json.dumps(stats, indent=2))
    print("ACNE04:", len(acne04), "Syed:", len(syed))


if __name__ == "__main__":
    main()
