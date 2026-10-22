import json
import shutil

from config import LESION_CLASSES, PROCESSED
from prepare_data import WORK_DIR

OUT_DIR = PROCESSED / "det_syed6"


def yolo_line(cls, box, width, height):
    x1, y1, x2, y2 = box
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    index = LESION_CLASSES.index(cls)
    return f"{index} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"


def main():
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    records = json.loads((PROCESSED / "syed_meta.json").read_text())
    seen = set()
    stats = {}
    for record in records:
        if record["stem"] in seen:
            continue
        seen.add(record["stem"])
        split = record["split"]
        for kind in ("images", "labels"):
            (OUT_DIR / kind / split).mkdir(parents=True, exist_ok=True)
        source = WORK_DIR / f"{record['stem']}.jpg"
        shutil.copy(source, OUT_DIR / "images" / split / source.name)
        lines = [
            line
            for line in (yolo_line(t["cls"], t["box"], record["width"], record["height"]) for t in record["typed"])
            if line
        ]
        (OUT_DIR / "labels" / split / f"{record['stem']}.txt").write_text("\n".join(lines))
        stats[split] = stats.get(split, 0) + 1
    yaml_lines = [f"path: {OUT_DIR.as_posix()}", "train: images/train", "val: images/val", "test: images/test", "names:"]
    yaml_lines += [f"  {i}: {name}" for i, name in enumerate(LESION_CLASSES)]
    (OUT_DIR / "data.yaml").write_text("\n".join(yaml_lines) + "\n")
    print(stats)


if __name__ == "__main__":
    main()
