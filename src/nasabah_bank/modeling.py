from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from nasabah_bank.data import DEFAULT_RANDOM_STATE, TARGET_COLUMN
from nasabah_bank.preprocessing import build_preprocessor

EARLY_STOPPING_ROUNDS = 20


@dataclass(frozen=True)
class Prediction:
    probability: float
    predicted_class: int


def evaluate_predictions(
    y_true: pd.Series | Sequence[int],
    y_probability: pd.Series | Sequence[float],
    *,
    threshold: float = 0.5,
) -> dict[str, float | list[list[int]]]:
    """Compute classification metrics from Deposit probabilities."""
    truth = pd.Series(y_true).astype(int)
    probability = pd.Series(y_probability).astype(float)
    predicted = (probability >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, probability)),
        "confusion_matrix": confusion_matrix(truth, predicted).tolist(),
    }


def train_model(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    include_duration: bool = False,
) -> Pipeline:
    """Train an XGBoost pipeline with early stopping on validation data."""
    preprocessor = build_preprocessor(include_duration=include_duration)
    transformed_train = preprocessor.fit_transform(train.drop(columns=TARGET_COLUMN))
    transformed_validation = preprocessor.transform(
        validation.drop(columns=TARGET_COLUMN)
    )
    model = XGBClassifier(
        random_state=DEFAULT_RANDOM_STATE,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        eval_metric="auc",
        importance_type="gain",
    )
    model.fit(
        transformed_train,
        train[TARGET_COLUMN],
        eval_set=[(transformed_validation, validation[TARGET_COLUMN])],
        verbose=False,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def evaluate_model(
    pipeline: Pipeline,
    data: pd.DataFrame,
    *,
    threshold: float = 0.5,
) -> dict[str, float | list[list[int]]]:
    """Evaluate a fitted pipeline on a labeled dataset."""
    features = data.drop(columns=TARGET_COLUMN)
    probabilities = pipeline.predict_proba(features)[:, 1]
    return evaluate_predictions(
        data[TARGET_COLUMN],
        probabilities,
        threshold=threshold,
    )


def get_feature_importance(pipeline: Pipeline) -> pd.Series:
    """Return gain feature importance indexed by transformed feature name."""
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    return pd.Series(
        model.feature_importances_,
        index=preprocessor.get_feature_names_out(),
        name="gain",
    ).sort_values(ascending=False)


def save_pipeline(pipeline: Pipeline, path: str | Path) -> None:
    """Save a fitted pipeline with joblib."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, destination)


def load_pipeline(path: str | Path) -> Pipeline:
    """Load a pipeline saved with joblib."""
    return joblib.load(path)


def predict_nasabah(
    pipeline: Pipeline,
    nasabah: Mapping[str, object] | pd.Series,
    *,
    threshold: float = 0.5,
) -> Prediction:
    """Predict Deposit probability and class for one raw Nasabah row."""
    if isinstance(nasabah, pd.Series):
        frame = nasabah.to_frame().T
    else:
        frame = pd.DataFrame([nasabah])
    probability = float(pipeline.predict_proba(frame)[0, 1])
    return Prediction(
        probability=probability,
        predicted_class=int(probability >= threshold),
    )
