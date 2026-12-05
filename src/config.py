from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"
RUNS = ROOT / "runs"

SYED_CLASSES = ["blackhead", "dark_spot", "nodule", "papule", "pustule", "whitehead"]
LESION_CLASSES = ["blackhead", "whitehead", "papule", "pustule", "nodule", "dark_spot"]
LESION_VI = {
    "blackhead": "Mụn đầu đen",
    "whitehead": "Mụn đầu trắng",
    "papule": "Mụn sẩn (viêm đỏ)",
    "pustule": "Mụn mủ",
    "nodule": "Mụn bọc / nang",
    "dark_spot": "Thâm sau mụn",
}
SEVERITY_VI = ["Nhẹ", "Trung bình", "Nặng", "Rất nặng"]

WORK_SIDE = 1728
TILE = 640
TILE_STRIDE = 512
SEED = 42

for folder in (PROCESSED, MODELS, FIGURES, RUNS):
    folder.mkdir(parents=True, exist_ok=True)
