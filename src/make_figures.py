import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import FIGURES, LESION_CLASSES, LESION_VI, MODELS, RUNS, SEVERITY_VI
from treatment_kb import LABELS

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

DETECTOR_NAMES = {
    "USER_baseline": "Kết quả cũ của bạn",
    "A_full640": "A: Toàn ảnh 640",
    "B_full1280": "B: Toàn ảnh 1280",
    "C_tile640": "C: Cắt tile 640 + suy luận cắt lát",
}


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", FIGURES / name)


def detector_comparison():
    path = MODELS / "detector_test_metrics.json"
    if not path.exists():
        return
    data = json.loads(path.read_text())
    rows = [{"Mô hình": DETECTOR_NAMES["USER_baseline"], "Precision": 0.373, "Recall": 0.3784, "F1": 0.3757, "mAP@50": 0.2982, "mAP@50-95": 0.091}]
    for key in ("A_full640", "B_full1280", "C_tile640"):
        if key in data:
            r = data[key]
            rows.append({"Mô hình": DETECTOR_NAMES[key], "Precision": r["precision"], "Recall": r["recall"], "F1": r["f1"], "mAP@50": r["map50"], "mAP@50-95": r["map50_95"]})
    frame = pd.DataFrame(rows).set_index("Mô hình")
    fig, ax = plt.subplots(figsize=(11, 5))
    frame.T.plot.bar(ax=ax, width=0.8, color=["#9aa5a8", "#7fb3c4", "#3d7f99", "#1f4e5f"][: len(frame)])
    ax.set_ylabel("Giá trị")
    ax.set_title("So sánh bộ phát hiện nốt mụn trên tập kiểm thử (ACNE04)")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=0)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7, padding=2)
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "01_so_sanh_detector.png")


def detector_curves():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for key, label in DETECTOR_NAMES.items():
        path = RUNS / "detect" / key / "results.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame.columns = [c.strip() for c in frame.columns]
        axes[0].plot(frame["epoch"], frame["train/box_loss"], label=label)
        axes[1].plot(frame["epoch"], frame["metrics/mAP50(B)"], label=label)
    axes[0].set_title("Hàm mất mát box khi huấn luyện")
    axes[0].set_xlabel("Epoch")
    axes[1].set_title("mAP@50 trên tập validation (theo đơn vị ảnh/tile)")
    axes[1].set_xlabel("Epoch")
    for ax in axes:
        ax.legend(fontsize=8)
    save(fig, "02_duong_cong_huan_luyen_detector.png")


def classifier_figures():
    metrics = {}
    for path in MODELS.glob("classifier_*_metrics.json"):
        data = json.loads(path.read_text())
        metrics[data["arch"]] = data
    if not metrics:
        return
    frame = pd.DataFrame(
        {
            arch: {
                "Accuracy": m["test"]["accuracy"],
                "Macro-F1": m["test"]["macro_f1"],
                "Top-2": m["test"]["top2"],
                "Top-3": m["test"]["top3"],
            }
            for arch, m in metrics.items()
        }
    )
    fig, ax = plt.subplots(figsize=(10, 4.5))
    frame.plot.bar(ax=ax, width=0.8, color=["#7fb3c4", "#3d7f99", "#1f4e5f"][: frame.shape[1]])
    ax.set_ylim(0, 1)
    ax.set_title("So sánh mô hình phân loại 6 loại tổn thương (tập kiểm thử)")
    ax.tick_params(axis="x", rotation=0)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7, padding=2)
    save(fig, "03_so_sanh_classifier.png")

    best = max(metrics.values(), key=lambda m: m["best_val_f1"])
    names = [LESION_VI[c] for c in LESION_CLASSES]
    cm = np.array(best["test"]["confusion"])
    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(norm, annot=cm, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names, ax=ax, cbar_kws={"label": "Tỉ lệ theo hàng"})
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title(f"Ma trận nhầm lẫn – {best['arch']}")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    save(fig, "04_ma_tran_nham_lan_classifier.png")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for arch, m in metrics.items():
        history = pd.DataFrame(m["history"])
        ax.plot(history.epoch, history.val_f1, label=f"{arch} (val macro-F1)")
    ax.set_xlabel("Epoch")
    ax.set_title("Macro-F1 trên tập validation theo epoch")
    ax.legend(fontsize=8)
    save(fig, "05_duong_cong_classifier.png")


def decision_figures():
    path = MODELS / "decision_metrics.json"
    if not path.exists():
        return
    data = json.loads(path.read_text())
    sev = data["severity"]
    frame = pd.DataFrame({k: {"Accuracy": v["test_accuracy"], "Macro-F1": v["test_macro_f1"], "QWK": v["test_qwk"]} for k, v in sev["models"].items()})
    fig, ax = plt.subplots(figsize=(9, 4.5))
    frame.plot.bar(ax=ax, width=0.8, color=["#7fb3c4", "#3d7f99", "#1f4e5f"])
    ax.set_ylim(0, 1)
    ax.set_title("Mô hình đánh giá mức độ mụn (thang Hayashi, nhãn bác sĩ ACNE04)")
    ax.tick_params(axis="x", rotation=0)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7, padding=2)
    save(fig, "06_so_sanh_muc_do.png")

    cm = np.array(sev["models"][sev["best"]]["confusion"])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=SEVERITY_VI, yticklabels=SEVERITY_VI, ax=ax)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Bác sĩ đánh giá")
    ax.set_title(f"Ma trận nhầm lẫn mức độ – {sev['best']}")
    save(fig, "07_ma_tran_muc_do.png")

    treat = data["treatment"]
    names = {"Rule_on_AI_counts": "Áp luật trực tiếp\nlên số đếm AI"}
    frame = pd.DataFrame({names.get(k, k): {"Accuracy": v["test_accuracy"], "Macro-F1": v["test_macro_f1"]} for k, v in treat["models"].items()})
    fig, ax = plt.subplots(figsize=(10, 4.5))
    frame.plot.bar(ax=ax, width=0.8, color=["#7fb3c4", "#1f4e5f"])
    ax.set_ylim(0, 1)
    ax.set_title("Mô hình gợi ý phác đồ điều trị (tập kiểm thử)")
    ax.tick_params(axis="x", rotation=0)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7, padding=2)
    save(fig, "08_so_sanh_goi_y_dieu_tri.png")

    cm = np.array(treat["models"][treat["best"]]["confusion"])
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS, ax=ax)
    ax.set_xlabel("Phác đồ dự đoán")
    ax.set_ylabel("Phác đồ đúng theo hướng dẫn")
    ax.set_title(f"Ma trận nhầm lẫn phác đồ – {treat['best']}")
    save(fig, "09_ma_tran_phac_do.png")

    dist = pd.Series(treat["label_distribution"]).reindex(LABELS).fillna(0)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(dist.index, dist.values, color="#3d7f99")
    ax.set_title("Phân bố nhãn phác đồ trong bộ dữ liệu điều trị")
    ax.set_ylabel("Số mẫu")
    save(fig, "10_phan_bo_phac_do.png")


def data_distribution():
    path = MODELS.parent / "data" / "processed" / "syed_meta.json"
    if not path.exists():
        return
    records = json.loads(path.read_text())
    counts = pd.Series([LESION_VI[l["cls"]] for r in records for l in r["typed"]]).value_counts()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(counts.index[::-1], counts.values[::-1], color="#3d7f99")
    ax.set_title("Phân bố số nốt theo loại tổn thương (dữ liệu phân loại)")
    ax.set_xlabel("Số nốt")
    save(fig, "11_phan_bo_loai_mun.png")


if __name__ == "__main__":
    detector_comparison()
    detector_curves()
    classifier_figures()
    decision_figures()
    data_distribution()
