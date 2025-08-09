import os
import argparse
import numpy as np
from typing import Tuple, List

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score

from utils import build_dataset, save_model, load_model
from feature_extractor import read_image, extract_features

# PSO
import pyswarms as ps


def train_with_grid(X: np.ndarray, y: np.ndarray) -> Tuple[Pipeline, dict]:
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf"))
    ])

    param_grid = {
        "svm__C": [0.1, 1, 10, 100],
        "svm__gamma": [1e-3, 1e-2, 1e-1, 1]
    }

    gs = GridSearchCV(pipe, param_grid=param_grid, cv=5, n_jobs=-1, verbose=1)
    gs.fit(X, y)
    return gs.best_estimator_, gs.best_params_


def _pso_objective(params: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    params shape: (n_particles, 2) -> C, gamma in log10 space
    Return 1 - cv_accuracy for minimization
    """
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    losses = []
    for particle in params:
        logC, logGamma = particle
        C = 10 ** logC
        gamma = 10 ** logGamma

        fold_acc = []
        for train_idx, test_idx in skf.split(X, y):
            X_tr, X_te = X[train_idx], X[test_idx]
            y_tr, y_te = y[train_idx], y[test_idx]

            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("svm", SVC(kernel="rbf", C=C, gamma=gamma))
            ])
            pipe.fit(X_tr, y_tr)
            preds = pipe.predict(X_te)
            acc = accuracy_score(y_te, preds)
            fold_acc.append(acc)

        losses.append(1 - np.mean(fold_acc))
    return np.array(losses)


def train_with_pso(X: np.ndarray, y: np.ndarray, bounds: Tuple[List[float], List[float]] = ([-2, -4], [3, 0])) -> Tuple[Pipeline, dict]:
    """
    Optimize log10(C) in [-2, 3] and log10(gamma) in [-4, 0].
    """
    lower_bounds = np.array(bounds[0])
    upper_bounds = np.array(bounds[1])
    optimizer = ps.single.GlobalBestPSO(n_particles=20, dimensions=2, options={"c1": 1.5, "c2": 1.5, "w": 0.7}, bounds=(lower_bounds, upper_bounds))
    cost, pos = optimizer.optimize(_pso_objective, iters=30, X=X, y=y, verbose=False)
    logC, logGamma = pos
    C = 10 ** logC
    gamma = 10 ** logGamma

    best_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=C, gamma=gamma))
    ])
    best_pipe.fit(X, y)
    return best_pipe, {"C": C, "gamma": gamma}


def predict_single(model_path: str, image_path: str):
    model, classes = load_model(model_path)
    img = read_image(image_path)
    feats = extract_features(img)
    feats = feats.reshape(1, -1)
    pred = model.predict(feats)[0]
    print(f"Predicted: {classes[int(pred)]}")


def main():
    parser = argparse.ArgumentParser(description="Lettuce Disease Classification (GLCM + HSV + SVM)")
    parser.add_argument("--data", type=str, help="Path to dataset root (folders per class)")
    parser.add_argument("--mode", type=str, choices=["grid", "pso"], default="grid",
                        help="Optimization mode for SVM hyperparameters")
    parser.add_argument("--out", type=str, default="/workspace/lettuce_disease_cls/models", help="Output model directory")
    parser.add_argument("--predict", type=str, default=None, help="Predict a single image using --model")
    parser.add_argument("--model", type=str, default=None, help="Path to saved model for prediction")

    args = parser.parse_args()

    if args.predict is not None:
        if not args.model:
            raise SystemExit("--model is required for prediction")
        predict_single(args.model, args.predict)
        return

    if not args.data:
        raise SystemExit("--data is required for training")

    X, y, class_names = build_dataset(args.data)

    if args.mode == "grid":
        model, best = train_with_grid(X, y)
        out_path = os.path.join(args.out, "best_svm_grid.joblib")
    else:
        model, best = train_with_pso(X, y)
        out_path = os.path.join(args.out, "best_svm_pso.joblib")

    print("Best params:", best)
    save_model(model, out_path, class_names)
    print(f"Saved model to {out_path}")


if __name__ == "__main__":
    main()