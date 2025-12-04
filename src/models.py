from dataclasses import dataclass

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

from .config import TRAIN_FRACTION, RANDOM_STATE


@dataclass
class ModelResult:
    pipeline: Pipeline
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    y_proba_test: np.ndarray
    acc_test: float
    auc_test: float


def train_time_split_classifier(X, y) -> ModelResult:
    """
    Time-series style split: first TRAIN_FRACTION for training,
    remaining for testing (no shuffling).
    """
    n = len(X)
    split_idx = int(n * TRAIN_FRACTION)

    X_train = X.iloc[:split_idx]
    X_test = X.iloc[split_idx:]
    y_train = y.iloc[:split_idx]
    y_test = y.iloc[split_idx:]

    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )

    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    if hasattr(pipe, "predict_proba"):
        y_proba = pipe.predict_proba(X_test)[:, 1]
    else:
        # fall back to decision function if needed
        y_scores = pipe.decision_function(X_test)
        from sklearn.preprocessing import MinMaxScaler

        y_proba = MinMaxScaler().fit_transform(y_scores.reshape(-1, 1)).ravel()

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print("Test classification report:")
    print(classification_report(y_test, y_pred, digits=3))
    print(f"Test Accuracy: {acc:.4f}, ROC AUC: {auc:.4f}")

    return ModelResult(
        pipeline=pipe,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        y_proba_test=y_proba,
        acc_test=acc,
        auc_test=auc,
    )

