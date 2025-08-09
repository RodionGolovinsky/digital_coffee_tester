import os
import json
import argparse
from datetime import datetime

import joblib
import optuna
import pandas as pd
import matplotlib.pyplot as plt
import scikitplot as skplt
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, accuracy_score, classification_report
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler

from src.utils.paths import get_project_path


TARGET_COLUMNS = ["Интенсивность_горечи", "Интенсивность_сладости", "Интенсивность_кислотности"]
CLASS_LABELS = ["low", "middle", "high"]
TARGET_NAMES_EN = {
    "Интенсивность_горечи": "bitterness",
    "Интенсивность_сладости": "sweetness",
    "Интенсивность_кислотности": "acidity",
    "quality": "quality",
}


def parse_args():
    proj = get_project_path()
    parser = argparse.ArgumentParser(description="Optuna tuning for CatBoost across taste targets.")
    parser.add_argument("--device", choices=["CPU", "GPU"], default="GPU")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--use-scaler", action="store_true")
    parser.add_argument("--dataset-dir", default=os.path.join(proj, "data", "processed", "dataset_3_classes"))
    parser.add_argument("--models-dir", default=os.path.join(proj, "models"))
    parser.add_argument("--scaler-path", default=os.path.join(proj, "models", "scaler", "scaler_catboost_taste.pkl"))
    parser.add_argument("--reports-dir", default=os.path.join(proj, "reports"))
    return parser.parse_args()


def ensure_dirs(*paths: str) -> None:
    for p in paths:
        os.makedirs(p, exist_ok=True)


def load_or_fit_scaler(
    use_scaler: bool, scaler_path: str, dataset_dir: str
) -> StandardScaler | None:
    if not use_scaler:
        return None
    if os.path.exists(scaler_path):
        return joblib.load(scaler_path)

    frames = []
    for fname in os.listdir(dataset_dir):
        if not fname.endswith(".csv"):
            continue
        df = pd.read_csv(os.path.join(dataset_dir, fname))
        drop_cols = [c for c in TARGET_COLUMNS if c in df.columns]
        if "number_of_sample" in df.columns:
            drop_cols.append("number_of_sample")
        frames.append(df.drop(columns=drop_cols, errors="ignore"))
    if not frames:
        return None

    X_all = pd.concat(frames, ignore_index=True).values
    scaler = StandardScaler().fit(X_all)
    ensure_dirs(os.path.dirname(scaler_path))
    joblib.dump(scaler, scaler_path)
    return scaler


def make_objective(X, y, device: str, seed: int, cv_folds: int):
    def objective(trial):
        params = {
            "iterations": trial.suggest_int("iterations", 200, 4000),
            "depth": trial.suggest_int("depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-1, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 6.0),
            "random_strength": trial.suggest_float("random_strength", 0.0, 1.0),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            "border_count": trial.suggest_int("border_count", 32, 255),
            "task_type": device,
            "random_seed": seed,
            "verbose": False,
        }
        model = CatBoostClassifier(**params)
        return cross_val_score(model, X, y, cv=cv_folds, scoring="accuracy").mean()
    return objective


def main():
    args = parse_args()

    cm_dir = os.path.join(args.reports_dir, "confusion_matrix")
    roc_dir = os.path.join(args.reports_dir, "roc_auc")
    text_dir = os.path.join(args.reports_dir, "text_reports")
    ensure_dirs(args.dataset_dir, args.models_dir, cm_dir, roc_dir, text_dir, os.path.dirname(args.scaler_path))

    scaler = load_or_fit_scaler(args.use_scaler, args.scaler_path, args.dataset_dir)

    dataset_files = sorted([f for f in os.listdir(args.dataset_dir) if f.endswith(".csv")])
    if not dataset_files:
        raise FileNotFoundError(f"No CSV files found in {args.dataset_dir}")

    for dataset_file in dataset_files:
        df = pd.read_csv(os.path.join(args.dataset_dir, dataset_file))
        material = dataset_file.split("_")[0]

        for target_col in TARGET_COLUMNS:
            if target_col not in df.columns:
                continue

            drop_cols = [c for c in TARGET_COLUMNS if c != target_col]
            if "number_of_sample" in df.columns:
                drop_cols.append("number_of_sample")
            X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore").values
            y = df[target_col].values

            stratify_opt = y if pd.Series(y).value_counts().min() >= 2 else None
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=args.test_size, random_state=args.seed, shuffle=True, stratify=stratify_opt
            )

            if scaler is not None:
                local_scaler = scaler
                # fit-once-per-run is enough; if you prefer per-dataset fit, replace with StandardScaler().fit(X_train)
                X_train = local_scaler.transform(X_train)
                X_test = local_scaler.transform(X_test)

            study = optuna.create_study(direction="maximize")
            study.optimize(make_objective(X_train, y_train, args.device, args.seed, args.cv_folds), n_trials=args.trials)

            best_params = study.best_params | {"task_type": args.device, "random_seed": args.seed, "verbose": False}
            model = CatBoostClassifier(**best_params)

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)

            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average="weighted")
            print(f"{dataset_file} | {target_col} -> f1={f1:.3f} acc={acc:.3f}")

            target_en = TARGET_NAMES_EN.get(target_col, target_col)
            tag = f"{model.__class__.__name__}_{material}_{target_en}"

            skplt.metrics.plot_roc(y_test, y_proba, title="CatBoost", figsize=(8, 8))
            plt.tight_layout()
            plt.savefig(os.path.join(roc_dir, f"roc_auc_{tag}.svg"), format="svg")
            plt.close()

            skplt.metrics.plot_confusion_matrix(y_test, y_pred, labels=CLASS_LABELS, normalize=True, title="CatBoost", figsize=(8, 8))
            plt.tight_layout()
            plt.savefig(os.path.join(cm_dir, f"confusion_matrix_{tag}.svg"), format="svg")
            plt.close()

            with open(os.path.join(text_dir, f"report_{tag}.txt"), "w", encoding="utf-8") as f:
                f.write(f"Optuna for CatBoost {target_en}, material {material}, {datetime.now()}\n")
                f.write(classification_report(y_test, y_pred))
                f.write("\nbest_params:\n")
                f.write(json.dumps(best_params, ensure_ascii=False, indent=2))

            model.save_model(os.path.join(args.models_dir, f"catboost_{target_en}_{material}.bin"))


if __name__ == "__main__":
    main()
