import os
import warnings
import argparse
import joblib
import pandas as pd

from colorama import Fore
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn import svm

from src.utils.paths import get_project_path
from src.utils.secondary_functions.classification_grid_and_cross import classification

warnings.filterwarnings("ignore")


TARGET_COLUMNS = ["Интенсивность_горечи", "Интенсивность_сладости", "Интенсивность_кислотности"]


def build_models(seed: int):
    mlp = MLPClassifier(max_iter=1500, random_state=seed)
    mlp_grid = {
        "hidden_layer_sizes": [(50,), (100,), (50, 50), (100, 50), (200, 50, 25), (100, 80, 50, 25)],
        "activation": ["relu", "tanh"],
        "solver": ["adam", "sgd"],
        "alpha": [1e-4, 1e-3, 1e-2],
        "learning_rate": ["constant", "adaptive"],
    }

    tree = DecisionTreeClassifier(random_state=seed)
    tree_grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4, 6],
        "max_features": ["sqrt", "log2"],
    }

    logreg = LogisticRegression(random_state=seed)
    logreg_grid = {
        "penalty": ["l1", "l2"],
        "C": [0.01, 0.1, 1.0, 10.0],
        "max_iter": [100, 200, 300],
        "solver": ["liblinear", "newton-cg", "newton-cholesky", "sag", "saga"],
    }

    svc_model = svm.SVC()
    svc_grid = {
        "C": [0.01, 0.1, 1.0, 10.0],
        "gamma": [1, 0.1, 0.001, 0.0001],
        "kernel": ["linear", "rbf"],
    }

    return [
        (mlp, mlp_grid),
        (tree, tree_grid),
        (logreg, logreg_grid),
        (svc_model, svc_grid),
    ]


def load_or_fit_scaler(dataset_dir: str, scaler_path: str, target_columns: list[str]) -> StandardScaler | None:
    if scaler_path and os.path.exists(scaler_path):
        return joblib.load(scaler_path)

    if not scaler_path:
        return None

    frames = []
    for fname in os.listdir(dataset_dir):
        if not fname.endswith(".csv"):
            continue
        df = pd.read_csv(os.path.join(dataset_dir, fname))
        drop_cols = [c for c in target_columns if c in df.columns]
        if "number_of_sample" in df.columns:
            drop_cols.append("number_of_sample")
        frames.append(df.drop(columns=drop_cols, errors="ignore"))

    if not frames:
        return None

    X_all = pd.concat(frames, ignore_index=True).values
    scaler = StandardScaler().fit(X_all)
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    joblib.dump(scaler, scaler_path)
    return scaler


def parse_args():
    proj = get_project_path()
    parser = argparse.ArgumentParser(description="Run classic classifiers with grid search across taste targets.")
    parser.add_argument("--dataset-dir", default=os.path.join(proj, "data", "processed", "dataset_taste"))
    parser.add_argument("--results-dir", default=os.path.join(proj, "classification", "taste"))
    parser.add_argument("--scaler-path", default=os.path.join(proj, "classification", "taste", "scaler_catboost_taste.pkl"))
    parser.add_argument("--use-scaler", action="store_true", help="Use StandardScaler; if missing, fit and save it.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)

    scaler = load_or_fit_scaler(args.dataset_dir, args.scaler_path, TARGET_COLUMNS) if args.use_scaler else None
    for model, grid in build_models(seed=args.seed):
        print(Fore.MAGENTA + model.__class__.__name__)
        classification(TARGET_COLUMNS, args.dataset_dir, scaler, model, grid, args.results_dir)


if __name__ == "__main__":
    main()
