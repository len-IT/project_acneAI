import json
import shutil

from config import MODELS, RUNS


def main():
    detectors = json.loads((MODELS / "detector_test_metrics.json").read_text())
    v2 = [r for r in detectors.values() if r.get("labels") == "det_full_v2"]
    best_det = max(v2 or detectors.values(), key=lambda r: r["map50"])
    shutil.copy(RUNS / "detect" / best_det["tag"] / "weights" / "best.pt", MODELS / "detector.pt")

    classifiers = [json.loads(p.read_text()) for p in MODELS.glob("classifier_*_metrics.json")]
    best_cls = max(classifiers, key=lambda m: m["best_val_f1"])
    members = best_cls.get("members", [best_cls["arch"]])
    shutil.copy(MODELS / f"classifier_{members[0]}.pt", MODELS / "classifier.pt")

    config = {
        "detector": best_det["tag"],
        "detector_mode": best_det["mode"],
        "detector_imgsz": best_det["imgsz"],
        "detector_conf": round(best_det["best_conf"], 3),
        "classifier": best_cls["arch"],
        "classifier_members": members,
    }
    (MODELS / "pipeline_config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
