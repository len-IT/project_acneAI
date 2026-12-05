import argparse
import io
import json
import random

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import LESION_CLASSES, MODELS, PROCESSED, RAW, SEED
from prepare_data import iter_rows
from pipeline import AcnePipeline, count_features, severity_features
from treatment_kb import FEATURES, LABELS, guideline_label

PRED_CACHE = PROCESSED / "pipeline_predictions.json"
EXTRA_FEATURES = ["count_conf_10", "count_conf_20", "count_conf_30", "count_conf_40", "count_conf_50", "count_conf_60", "score_sum", "mean_area_ratio"]
TREATMENT_FEATURES = FEATURES + EXTRA_FEATURES


def collect_predictions():
    if PRED_CACHE.exists():
        return json.loads(PRED_CACHE.read_text())
    pipe = AcnePipeline()
    acne04 = json.loads((PROCESSED / "acne04_meta.json").read_text())
    originals = (row for row in iter_rows((RAW / "acne04").glob("*.parquet"), ["image", "file_name"]))
    predictions = {}
    for index, (record, row) in enumerate(zip(acne04, originals)):
        assert row["file_name"].rsplit(".", 1)[0] == record["stem"]
        with Image.open(io.BytesIO(row["image"]["bytes"])) as image:
            boxes, scores, types, _, area = pipe.analyze_lesions(image.convert("RGB"))
        predictions[record["stem"]] = {
            "split": record["split"],
            "level": record["level"],
            "scores": [round(float(s), 4) for s in scores],
            "types": types,
            "boxes": [[round(float(v), 1) for v in b] for b in boxes],
            "area": float(area),
        }
        if index % 100 == 0:
            print("predicted", index, "/", len(acne04), flush=True)
    PRED_CACHE.write_text(json.dumps(predictions))
    return predictions


def severity_table(predictions, conf):
    rows = []
    for stem, p in predictions.items():
        feats = severity_features(p["scores"], np.array(p["boxes"]).reshape(-1, 4), p["area"])
        counts = count_features(p["types"], p["scores"], conf)
        feats.update({f"n_{k}": counts[k] for k in LESION_CLASSES})
        rows.append({"stem": stem, "split": p["split"], "level": p["level"], **feats})
    return pd.DataFrame(rows)


def candidate_models(num_classes):
    return {
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
        "RandomForest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2, random_state=SEED, n_jobs=4),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
            objective="multi:softprob", num_class=num_classes, random_state=SEED, n_jobs=4,
        ),
    }


def train_severity(table):
    features = [c for c in table.columns if c not in ("stem", "split", "level")]
    train = table[table.split != "test"]
    test = table[table.split == "test"]
    results, fitted = {}, {}
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for name, model in candidate_models(4).items():
        cv_pred = cross_val_predict(model, train[features], train.level, cv=folds)
        model.fit(train[features], train.level)
        pred = model.predict(test[features])
        results[name] = {
            "cv_accuracy": accuracy_score(train.level, cv_pred),
            "test_accuracy": accuracy_score(test.level, pred),
            "test_macro_f1": f1_score(test.level, pred, average="macro"),
            "test_qwk": cohen_kappa_score(test.level, pred, weights="quadratic"),
            "confusion": confusion_matrix(test.level, pred, labels=[0, 1, 2, 3]).tolist(),
        }
        fitted[name] = model
        print(f"[SEVERITY] {name}: cv_acc {results[name]['cv_accuracy']:.4f} test_acc {results[name]['test_accuracy']:.4f} "
              f"F1 {results[name]['test_macro_f1']:.4f} QWK {results[name]['test_qwk']:.4f}", flush=True)
    best = max(results, key=lambda n: results[n]["cv_accuracy"])
    joblib.dump({"model": fitted[best], "features": features, "name": best}, MODELS / "severity_model.joblib")
    oof = pd.Series(
        cross_val_predict(candidate_models(4)[best], train[features], train.level, cv=folds), index=train.stem
    )
    test_pred = pd.Series(fitted[best].predict(test[features]), index=test.stem)
    summary = {"best": best, "models": results}
    cnn_path = MODELS / "severity_cnn_probs.npz"
    if cnn_path.exists():
        fusion, fused_pred = fuse_severity(train, test, features, candidate_models(4)[best], fitted[best], folds, cnn_path)
        summary["fusion"] = fusion
        oof.update(pd.Series(fused_pred))
        test_pred.update(pd.Series(fused_pred))
    return summary, pd.concat([oof, test_pred]).to_dict()


def severity_scores(labels, pred):
    return {
        "accuracy": accuracy_score(labels, pred),
        "macro_f1": f1_score(labels, pred, average="macro"),
        "qwk": cohen_kappa_score(labels, pred, weights="quadratic"),
        "confusion": confusion_matrix(labels, pred, labels=[0, 1, 2, 3]).tolist(),
    }


def fuse_severity(train, test, features, template, fitted, folds, cnn_path):
    data = np.load(cnn_path)
    cnn = {**dict(zip(data["val_stems"], data["val"])), **dict(zip(data["test_stems"], data["test"]))}
    oof_probs = pd.DataFrame(cross_val_predict(template, train[features], train.level, cv=folds, method="predict_proba"), index=train.stem)
    val = train[train.split == "val"]
    val_tab = oof_probs.loc[val.stem].values
    val_cnn = np.stack([cnn[s] for s in val.stem])
    grid = np.round(np.linspace(0, 1, 21), 2)
    val_scores = {float(w): accuracy_score(val.level, (w * val_cnn + (1 - w) * val_tab).argmax(1)) for w in grid}
    weight = max(val_scores, key=lambda w: (val_scores[w], -abs(w - 0.5)))
    test_tab = fitted.predict_proba(test[features])
    test_cnn = np.stack([cnn[s] for s in test.stem])
    fused = (weight * test_cnn + (1 - weight) * test_tab).argmax(1)
    result = {
        "weight_cnn": weight,
        "val_accuracy_by_weight": val_scores,
        "cnn_only_test": severity_scores(test.level, test_cnn.argmax(1)),
        "fused_test": severity_scores(test.level, fused),
    }
    config_path = MODELS / "pipeline_config.json"
    config = json.loads(config_path.read_text())
    config["severity_cnn_weight"] = weight
    config_path.write_text(json.dumps(config, indent=2))
    print(f"[SEVERITY] fusion w_cnn {weight} test acc {result['fused_test']['accuracy']:.4f} "
          f"F1 {result['fused_test']['macro_f1']:.4f} QWK {result['fused_test']['qwk']:.4f}", flush=True)
    fused_val = (weight * val_cnn + (1 - weight) * val_tab).argmax(1)
    confusion = confusion_matrix(val.level, fused_val, labels=[0, 1, 2, 3]) + 1
    noise = confusion / confusion.sum(1, keepdims=True)
    rng = np.random.default_rng(SEED)
    train_only = train[train.split == "train"]
    simulated = {stem: int(rng.choice(4, p=noise[level])) for stem, level in zip(train_only.stem, train_only.level)}
    result["train_noise_from_val"] = noise.round(4).tolist()
    return result, {**simulated, **dict(zip(val.stem, fused_val)), **dict(zip(test.stem, fused))}


def sample_profiles(rng, count):
    profiles = []
    for _ in range(count):
        age_group = rng.choices([0, 1, 2, 3], weights=[0.04, 0.3, 0.46, 0.2])[0]
        is_female = int(rng.random() < 0.55)
        pregnant = int(is_female and age_group >= 2 and rng.random() < 0.12)
        sensitive = int(rng.random() < 0.3)
        profiles.append({"age_group": age_group, "is_female": is_female, "pregnant": pregnant, "sensitive_skin": sensitive})
    return profiles


def build_treatment_dataset(predictions, severity_pred, conf, profiles_per_image, sev_table):
    rng = random.Random(SEED)
    syed = json.loads((PROCESSED / "syed_meta.json").read_text())
    rows = []
    for record in syed:
        stem = record["stem"]
        if stem not in predictions:
            continue
        truth_counts = count_features([l["cls"] for l in record["typed"]], [1.0] * len(record["typed"]), 0.5)
        pred_counts = count_features(predictions[stem]["types"], predictions[stem]["scores"], conf)
        extra = sev_table.loc[stem, EXTRA_FEATURES].to_dict()
        for profile in sample_profiles(rng, profiles_per_image):
            label_row = {**truth_counts, "severity": predictions[stem]["level"], **profile}
            feature_row = {**pred_counts, "severity": int(severity_pred[stem]), **profile, **extra}
            rows.append(
                {
                    "stem": stem,
                    "split": predictions[stem]["split"],
                    **{k: feature_row[k] for k in TREATMENT_FEATURES},
                    **{f"true_{k}": label_row[k] for k in LESION_CLASSES + ["severity"]},
                    "label": guideline_label(label_row),
                    "rule_on_prediction": guideline_label(feature_row),
                }
            )
    return pd.DataFrame(rows)


def train_treatment(dataset):
    train = dataset[dataset.split != "test"]
    test = dataset[dataset.split == "test"]
    y_train = train.label.map(LABELS.index)
    y_test = test.label.map(LABELS.index)
    results, fitted = {}, {}
    baseline = test.rule_on_prediction.map(LABELS.index)
    results["Rule_on_AI_counts"] = {
        "test_accuracy": accuracy_score(y_test, baseline),
        "test_macro_f1": f1_score(y_test, baseline, average="macro", labels=sorted(y_test.unique())),
    }
    print(f"[TREATMENT] Rule_on_AI_counts: acc {results['Rule_on_AI_counts']['test_accuracy']:.4f} "
          f"F1 {results['Rule_on_AI_counts']['test_macro_f1']:.4f}", flush=True)
    models = {
        "DecisionTree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2, random_state=SEED, n_jobs=4),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
            objective="multi:softprob", num_class=len(LABELS), random_state=SEED, n_jobs=4,
        ),
    }
    present = sorted(set(y_train))
    remap = {old: new for new, old in enumerate(present)}
    for name, model in models.items():
        cv_scores = []
        for repeat in range(3):
            splitter = StratifiedGroupKFold(5, shuffle=True, random_state=SEED + repeat)
            cv_pred = cross_val_predict(clone(model), train[TREATMENT_FEATURES], y_train.map(remap), cv=splitter, groups=train.stem)
            cv_scores.append(f1_score(y_train.map(remap), cv_pred, average="macro"))
        cv_f1 = float(np.mean(cv_scores))
        model.fit(train[TREATMENT_FEATURES], y_train.map(remap))
        pred = pd.Series(model.predict(test[TREATMENT_FEATURES])).map({v: k for k, v in remap.items()}).values
        results[name] = {
            "cv_macro_f1": cv_f1,
            "test_accuracy": accuracy_score(y_test, pred),
            "test_macro_f1": f1_score(y_test, pred, average="macro", labels=sorted(y_test.unique())),
            "confusion": confusion_matrix(y_test, pred, labels=list(range(len(LABELS)))).tolist(),
        }
        fitted[name] = model
        print(f"[TREATMENT] {name}: cv_F1 {cv_f1:.4f} acc {results[name]['test_accuracy']:.4f} F1 {results[name]['test_macro_f1']:.4f}", flush=True)
    best = max(models, key=lambda n: results[n]["cv_macro_f1"])
    labels = [LABELS[i] for i in present]
    joblib.dump({"model": fitted[best], "features": TREATMENT_FEATURES, "labels": labels, "name": best}, MODELS / "treatment_model.joblib")
    return {"best": best, "models": results, "label_distribution": dataset.label.value_counts().to_dict()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profiles", type=int, default=6)
    args = parser.parse_args()
    for stale in ("severity_model.joblib", "treatment_model.joblib"):
        (MODELS / stale).unlink(missing_ok=True)
    conf = json.loads((MODELS / "pipeline_config.json").read_text())["detector_conf"]
    predictions = collect_predictions()
    table = severity_table(predictions, conf)
    table.to_csv(PROCESSED / "severity_dataset.csv", index=False)
    severity_result, severity_pred = train_severity(table)
    dataset = build_treatment_dataset(predictions, severity_pred, conf, args.profiles, table.set_index("stem"))
    dataset.to_csv(PROCESSED / "treatment_dataset.csv", index=False)
    treatment_result = train_treatment(dataset)
    (MODELS / "decision_metrics.json").write_text(
        json.dumps({"severity": severity_result, "treatment": treatment_result}, indent=2, ensure_ascii=False)
    )
