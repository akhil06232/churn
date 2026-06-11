"""Train XGBoost + RandomForest churn models with CV + hyperparam tuning.

Saves best pipeline to `models/best_model.joblib` and metrics to
`models/metrics.json`. Run: `python train.py`.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from data import CATEGORICAL_COLS, NUMERIC_COLS, TARGET_COL, load_data

MODELS_DIR = "models"
RANDOM_STATE = 42


@dataclass
class Result:
    name: str
    estimator: Pipeline
    best_params: dict
    cv_f1: float
    test_f1: float
    test_precision: float
    test_recall: float
    test_roc_auc: float
    confusion: list


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
    ])


def make_pipeline(model) -> Pipeline:
    return Pipeline([("pre", build_preprocessor()), ("clf", model)])


def search_space(name: str):
    if name == "xgboost":
        return {
            "clf__n_estimators": [200, 400, 600, 800],
            "clf__max_depth": [3, 4, 5, 6, 8],
            "clf__learning_rate": [0.03, 0.05, 0.07, 0.1],
            "clf__subsample": [0.7, 0.8, 0.9, 1.0],
            "clf__colsample_bytree": [0.6, 0.8, 1.0],
            "clf__min_child_weight": [1, 3, 5],
            "clf__gamma": [0, 0.1, 0.3],
        }
    return {
        "clf__n_estimators": [200, 400, 600, 800],
        "clf__max_depth": [None, 6, 10, 16, 24],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__max_features": ["sqrt", "log2", 0.5],
        "clf__class_weight": [None, "balanced"],
    }


def train_one(name: str, X_train, y_train, X_test, y_test,
              n_iter: int = 25) -> Result:
    if name == "xgboost":
        pos = (y_train == 1).sum()
        neg = (y_train == 0).sum()
        model = XGBClassifier(
            objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", random_state=RANDOM_STATE,
            scale_pos_weight=neg / max(pos, 1), n_jobs=-1,
        )
    else:
        model = RandomForestClassifier(
            random_state=RANDOM_STATE, n_jobs=-1,
        )
    pipe = make_pipeline(model)

    search = RandomizedSearchCV(
        pipe, search_space(name), n_iter=n_iter, cv=5,
        scoring="f1", n_jobs=-1, random_state=RANDOM_STATE, verbose=1,
    )
    t0 = time.time()
    search.fit(X_train, y_train)
    dur = time.time() - t0
    print(f"[{name}] tuned in {dur:.1f}s | best CV F1={search.best_score_:.4f}")

    best = search.best_estimator_
    pred = best.predict(X_test)
    proba = best.predict_proba(X_test)[:, 1]
    print(f"[{name}] test report:\n{classification_report(y_test, pred)}")

    return Result(
        name=name, estimator=best, best_params=search.best_params_,
        cv_f1=float(search.best_score_),
        test_f1=float(f1_score(y_test, pred)),
        test_precision=float(precision_score(y_test, pred)),
        test_recall=float(recall_score(y_test, pred)),
        test_roc_auc=float(roc_auc_score(y_test, proba)),
        confusion=confusion_matrix(y_test, pred).tolist(),
    )


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    df = load_data()
    print(f"Loaded {len(df)} rows. Churn rate: "
          f"{(df[TARGET_COL] == 'Yes').mean():.3f}")

    y = (df[TARGET_COL] == "Yes").astype(int).values
    X = df[NUMERIC_COLS + CATEGORICAL_COLS]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y,
    )

    results = [
        train_one("xgboost", X_train, y_train, X_test, y_test),
        train_one("random_forest", X_train, y_train, X_test, y_test),
    ]
    results.sort(key=lambda r: r.test_f1, reverse=True)
    best = results[0]
    print(f"\n>>> Best model: {best.name} | test F1={best.test_f1:.4f}")

    joblib.dump(
        {"pipeline": best.estimator, "name": best.name,
         "feature_order": NUMERIC_COLS + CATEGORICAL_COLS},
        os.path.join(MODELS_DIR, "best_model.joblib"),
    )

    metrics = {
        "best_model": best.name,
        "models": [
            {"name": r.name, "cv_f1": r.cv_f1, "test_f1": r.test_f1,
             "precision": r.test_precision, "recall": r.test_recall,
             "roc_auc": r.test_roc_auc, "confusion": r.confusion,
             "best_params": r.best_params}
            for r in results
        ],
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "churn_rate_train": float(y_train.mean()),
    }
    with open(os.path.join(MODELS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved model + metrics to {MODELS_DIR}/")


if __name__ == "__main__":
    main()
