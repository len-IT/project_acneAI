import json

from config import PROCESSED, RAW
from prepare_data import write_detection_sets

V2_FILE = RAW / "acne04v2" / "acne04v2-main" / "Acne04-v2_annotations.json"


def main():
    acne04 = {r["stem"]: r for r in json.loads((PROCESSED / "acne04_meta.json").read_text())}
    data = json.loads(V2_FILE.read_text())
    lesions = {}
    for annotation in data["annotations"]:
        lesions.setdefault(annotation["image_id"], []).append(annotation)
    records = []
    for image in data["images"]:
        base = acne04[image["file_name"].rsplit(".", 1)[0]]
        scale = base["width"] / image["width"]
        boxes = []
        for lesion in lesions.get(image["id"], []):
            cx, cy = lesion["coordinates"]
            r = lesion["radius"]
            boxes.append([(cx - r) * scale, (cy - r) * scale, (cx + r) * scale, (cy + r) * scale])
        records.append({**base, "boxes": boxes, "source": "acne04v2"})
    (PROCESSED / "acne04v2_meta.json").write_text(json.dumps(records))
    stats = write_detection_sets(records, PROCESSED / "det_full_v2", PROCESSED / "det_tiles_v2")
    print(json.dumps(stats, indent=2))
    print("anh:", len(records), "not mun:", sum(len(r["boxes"]) for r in records))


if __name__ == "__main__":
    main()
