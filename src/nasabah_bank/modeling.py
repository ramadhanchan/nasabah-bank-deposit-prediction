from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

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
DEFAULT_THRESHOLD = 0.5
PREPROCESSOR_STEP = "preprocessor"
MODEL_STEP = "model"


@dataclass(frozen=True)
class Prediction:
    probability: float
    predicted_class: int


class Metrics(TypedDict):
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    confusion_matrix: list[list[int]]


def _features_and_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return data.drop(columns=TARGET_COLUMN), data[TARGET_COLUMN]


def evaluate_predictions(
    y_true: pd.Series | Sequence[int],
    y_probability: pd.Series | Sequence[float],
    *,
    threshold: float = DEFAULT_THRESHOLD,
) -> Metrics:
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
    train_features, train_target = _features_and_target(train)
    validation_features, validation_target = _features_and_target(validation)
    preprocessor = build_preprocessor(include_duration=include_duration)
    transformed_train = preprocessor.fit_transform(train_features)
    transformed_validation = preprocessor.transform(validation_features)
    model = XGBClassifier(
        random_state=DEFAULT_RANDOM_STATE,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        eval_metric="auc",
        importance_type="gain",
    )
    model.fit(
        transformed_train,
        train_target,
        eval_set=[(transformed_validation, validation_target)],
        verbose=False,
    )
    return Pipeline([(PREPROCESSOR_STEP, preprocessor), (MODEL_STEP, model)])


def evaluate_model(
    pipeline: Pipeline,
    data: pd.DataFrame,
    *,
    threshold: float = DEFAULT_THRESHOLD,
) -> Metrics:
    """Evaluate a fitted pipeline on a labeled dataset."""
    features, target = _features_and_target(data)
    probabilities = pipeline.predict_proba(features)[:, 1]
    return evaluate_predictions(target, probabilities, threshold=threshold)


def get_feature_importance(pipeline: Pipeline) -> pd.Series:
    """Return gain feature importance indexed by transformed feature name."""
    preprocessor = pipeline.named_steps[PREPROCESSOR_STEP]
    model = pipeline.named_steps[MODEL_STEP]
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
    threshold: float = DEFAULT_THRESHOLD,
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
