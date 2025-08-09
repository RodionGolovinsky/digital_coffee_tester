import os.path
import sys

import joblib
from colorama import Fore
from sklearn import svm
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

sys.path.append('../..')
from src.utils.paths import get_project_path
from src.utils.secondary_functions.classification_grid_and_cross import classification

path_dataset = os.path.join(get_project_path(), 'data', 'datasets_classification', 'dataset_quality')
target_names = ['quality']
results_dir = os.path.join(get_project_path(), 'reports')
preprocessor = joblib.load(
    os.path.join(get_project_path(), 'scaler', 'scaler_quality.pkl'))

mlp = MLPClassifier(max_iter=2000, random_state=42)
parameters_mlp = {'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50), (200, 50, 25), (100, 80, 50, 25)],
                  'activation': ['relu', 'tanh'],
                  'solver': ['adam', 'sgd'],
                  'alpha': [0.0001, 0.001, 0.01],
                  'learning_rate': ['constant', 'adaptive']
                  }

decision_tree_model = DecisionTreeClassifier(random_state=42)
parameters_tree = {'criterion': ['gini', 'entropy'],
                   'max_depth': [None, 5, 10, 20, 30],
                   'min_samples_split': [2, 5, 10],
                   'min_samples_leaf': [1, 2, 4, 6],
                   'max_features': ['sqrt', 'log2'],
                   }

log_reg = LogisticRegression(random_state=42)
parameters_log = {'penalty': ['l1', 'l2'],
                  'C': [0.01, 0.1, 1.0, 10.0],
                  'max_iter': [100, 200, 300],
                  "solver": ['liblinear', 'newton-cg', 'newton-cholesky', 'sag', 'saga']}

svc = svm.SVC()
parameters_svc = {'C': [0.01, 0.1, 1.0, 10.0],
                  'gamma': [1, 0.1, 0.001, 0.0001],
                  'kernel': ['linear', 'rbf']}

xgb_model = XGBClassifier(tree_method='gpu_hist')
parameters_xgb = {
    'max_depth': range(2, 100, 2),
    'n_estimators': range(60, 2500, 500),
    'learning_rate': [0.1, 0.01, 0.05, 0.001]
}
models = [mlp, decision_tree_model, log_reg, svc, xgb_model]
params = [parameters_mlp, parameters_tree, parameters_log, parameters_svc, parameters_xgb]
for model, parm in zip(models, params):
    print(Fore.MAGENTA + f'{model.__class__.__name__}')
    classification(target_names, path_dataset, preprocessor, model, parm, results_dir)
