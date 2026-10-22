import json
import shutil

from config import MODELS, PROCESSED, RUNS


def main():
    detector = json.loads((MODELS / "detector_ensemble_metrics.json").read_text())["best"]
    classifier = json.loads((MODELS / "classifier_ensemble_v2_metrics.json").read_text())
    shutil.copy(RUNS / "detect" / "B2_full1280" / "weights" / "best.pt", MODELS / "detector.pt")
    config_path = MODELS / "pipeline_config.json"
    previous = json.loads(config_path.read_text()) if config_path.exists() else {}
    config = {
        "detector": "B2_full1280",
        "detector_mode": "wbf",
        "detector_imgsz": 1280,
        "detector_passes": detector["members"],
        "detector_conf": round(detector["val"]["best_conf"], 3),
        "classifier": "ensemble_v2",
        "classifier_members": classifier["members"],
        "classifier_conf_threshold": classifier["confident"]["threshold_from_val"],
        "severity_cnn_weight": previous.get("severity_cnn_weight", 0.5),
    }
    config_path.write_text(json.dumps(config, indent=2))
    (PROCESSED / "pipeline_predictions.json").unlink(missing_ok=True)
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
