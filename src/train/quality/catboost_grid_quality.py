import os
import pickle
import sys
import time
from datetime import datetime

import joblib

import matplotlib.pyplot as plt
import pandas as pd
import scikitplot as skplt
from catboost import CatBoostClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

from src.utils.paths import get_project_path
from src.utils.secondary_functions.classification_grid_and_cross import names_in_english

root = os.path.join(get_project_path(), "src", "train", "quality")


def catboost_grid(target_col, catboost_model, dataset_path):
    dataset = pd.read_csv(dataset_path)
    X = dataset.drop([target_col, 'number_of_sample'], axis=1)
    y = dataset[target_col]
    X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                        test_size=0.2, shuffle=True,
                                                        stratify=y, random_state=42)
    start = time.time()
    scaler = joblib.load(
        os.path.join(get_project_path(), 'scaler', 'scaler_quality.pkl'))
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)
    catboost_model.grid_search(grid, X=X_train, y=y_train, cv=5, refit=True, stratified=True)
    end = time.time()
    material = dataset_path.split(os.sep)[-1].split("_")[0]
    y_pred = catboost_model.predict(X_test)
    labels = ['good', 'bad']
    skplt.metrics.plot_confusion_matrix(y_true=y_test, y_pred=y_pred, title=f'{catboost_model.__class__.__name__}',
                                        labels=labels, normalize=True, figsize=(10, 10))
    plt.savefig(os.path.join(root, 'confusion_matrix',
                             f'confusion_matrix_catboost_{names_in_english[target_col]}_{material}.svg'))
    plt.ioff()
    skplt.metrics.plot_roc(y_test, catboost_model.predict_proba(X_test), title=f'{catboost_model.__class__.__name__}',
                           figsize=(10, 10))
    plt.savefig(os.path.join(root, 'roc_auc', f'roc_auc_catboost_{names_in_english[target_col]}_{material}.svg'))
    plt.ioff()
    best_params = catboost_model.get_params()
    scores = cross_val_score(CatBoostClassifier(**best_params), X, y.values.ravel(), cv=5, scoring="accuracy",
                             verbose=False)
    catboost_model.save_model(os.path.join(get_project_path(), 'models', f'catboost_{names_in_english[target_col]}_{material}.bin'))

    with open(os.path.join(get_project_path(), 'reports', f'report_catboost_{material}_{names_in_english[target_col]}.txt'),
              'a') as f:
        f.write(f'Grid Search for catboost {names_in_english[target_col]}, {datetime.now()}\n')
        f.write(
            f'Accuracy for easy cross_validation for model {catboost_model.__class__.__name__}: %0.2f (+/- %0.2f)' % (
                scores.mean(), scores.std() * 2))
        f.write(f'\nProgram runtime: {(end - start):.2f}\n')
        f.write(
            f'Classification_report:\n{classification_report(y_test, y_pred)}')
        f.write(f'Best params:\n{best_params}\n')


target_col = 'quality'

grid = {
    'iterations': [100, 400, 500, 800, 1000, 2500],
    'learning_rate': [0.001, 0.025, 0.05, 0.1],
    'depth': [1, 2, 3, 4, 5, 6, 7, 10],
    'l2_leaf_reg': [1, 3, 5],
    'early_stopping_rounds': [500],
    'verbose': [500]
}
# grid = {
#     'iterations': [100],
#     'learning_rate': [0.05],
#     'depth': [1],
#     'l2_leaf_reg': [1],
#     'early_stopping_rounds': [500],
#     'verbose': [500]
# }

dataset_path = os.path.join(get_project_path(), 'data', 'datasets_classification', 'dataset_quality')
for file in tqdm(os.listdir(dataset_path)):
    catboost_grid(target_col,
                  CatBoostClassifier(task_type="GPU", bootstrap_type='Poisson', subsample=0.3, verbose=False),
                  os.path.join(dataset_path, file))
