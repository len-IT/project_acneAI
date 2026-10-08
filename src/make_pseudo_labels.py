import io
import json

from PIL import Image

from config import PROCESSED, RAW
from pipeline import V2_CONTEXT, V2_CROP, AcnePipeline, crop_box
from prepare_data import iter_rows

PSEUDO_DIR = PROCESSED / "cls_pseudo"


def main():
    PSEUDO_DIR.mkdir(exist_ok=True)
    records = {r["stem"]: r for r in json.loads((PROCESSED / "acne04v2_meta.json").read_text()) if r["split"] == "train"}
    pipe = AcnePipeline()
    output = {}
    for row in iter_rows((RAW / "acne04").glob("*.parquet"), ["image", "file_name"]):
        record = records.get(row["file_name"].rsplit(".", 1)[0])
        if record is None or not record["boxes"]:
            continue
        with Image.open(io.BytesIO(row["image"]["bytes"])) as original:
            original = original.convert("RGB")
            sx, sy = original.width / record["width"], original.height / record["height"]
            boxes = [[x1 * sx, y1 * sy, x2 * sx, y2 * sy] for x1, y1, x2, y2 in record["boxes"]]
            _, probs = pipe.classify(original, boxes)
            for index, (box, prob) in enumerate(zip(boxes, probs)):
                name = f"{record['stem']}_{index}.jpg"
                crop_box(original, box, V2_CONTEXT, V2_CROP).save(PSEUDO_DIR / name, quality=95)
                output[name] = [round(float(p), 4) for p in prob]
        if len(output) % 2000 < len(boxes):
            print("pseudo", len(output), flush=True)
    (PSEUDO_DIR / "probs.json").write_text(json.dumps(output))
    print("[PSEUDO] crops", len(output), flush=True)


if __name__ == "__main__":
    main()
