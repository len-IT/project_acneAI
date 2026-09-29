import argparse
import io
import json
import shutil
from collections import Counter

from PIL import Image

from config import LESION_CLASSES, PROCESSED, RAW

CLS_DIR = PROCESSED / "cls"
CONTEXT = 2.0
MIN_SIDE = 64
CROP_SIZE = 224


def crop_lesion(image, box, context=CONTEXT, size=CROP_SIZE):
    x1, y1, x2, y2 = box
    side = max(MIN_SIDE, max(x2 - x1, y2 - y1) * context)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    crop = image.crop((int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)))
    return crop.resize((size, size), Image.LANCZOS)


def main(out_dir=CLS_DIR, context=CONTEXT, size=CROP_SIZE):
    from prepare_data import iter_rows

    if out_dir.exists():
        shutil.rmtree(out_dir)
    records = json.loads((PROCESSED / "syed_meta.json").read_text())
    counts = Counter()
    files = sorted((RAW / "syed").glob("*.parquet"), key=lambda p: ["train", "valid", "test"].index(p.name.split("-")[0]))
    originals = (row for file in files for row in iter_rows([file], ["image", "image_path"]))
    for record, row in zip(records, originals):
        base = row["image_path"].split("/")[-1]
        expected = record["stem"] if record["stem"].startswith("syed_") else record["stem"] + "_jpg"
        assert base.startswith(expected) or record["stem"].startswith("syed_"), (base, record["stem"])
        with Image.open(io.BytesIO(row["image"]["bytes"])) as original:
            original = original.convert("RGB")
            sx, sy = original.width / record["width"], original.height / record["height"]
            for index, lesion in enumerate(record["typed"]):
                x1, y1, x2, y2 = lesion["box"]
                target = out_dir / record["split"] / lesion["cls"]
                target.mkdir(parents=True, exist_ok=True)
                crop_lesion(original, [x1 * sx, y1 * sy, x2 * sx, y2 * sy], context, size).save(
                    target / f"{record['stem']}_{index}.jpg", quality=95
                )
                counts[(record["split"], lesion["cls"])] += 1
    for split in ("train", "val", "test"):
        print(split, {name: counts[(split, name)] for name in LESION_CLASSES})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="cls")
    parser.add_argument("--context", type=float, default=CONTEXT)
    parser.add_argument("--size", type=int, default=CROP_SIZE)
    args = parser.parse_args()
    main(PROCESSED / args.out, args.context, args.size)
