import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from nasabah_bank.data import split_data
from nasabah_bank.modeling import (
    MODEL_STEP,
    evaluate_model,
    evaluate_predictions,
    get_feature_importance,
    load_pipeline,
    predict_nasabah,
    save_pipeline,
    train_model,
)

SCALAR_METRIC_KEYS = ("accuracy", "precision", "recall", "f1", "roc_auc")
METRIC_KEYS = {*SCALAR_METRIC_KEYS, "confusion_matrix"}


def synthetic_clean_data(rows: int = 100) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [30 + i % 20 for i in range(rows)],
            "job": ["admin." if i % 2 == 0 else "unknown" for i in range(rows)],
            "marital": ["married"] * rows,
            "education": ["secondary"] * rows,
            "default": ["no"] * rows,
            "balance": [1000 + 50 * (i % 5) for i in range(rows)],
            "housing": ["yes" if i % 2 == 0 else "no" for i in range(rows)],
            "loan": ["no"] * rows,
            "contact": ["cellular" if i % 2 == 0 else "unknown" for i in range(rows)],
            "day": [10 + i % 10 for i in range(rows)],
            "month": ["may" if i % 2 == 0 else "jun" for i in range(rows)],
            "duration": [200 + i * 3 for i in range(rows)],
            "campaign": [1 + i % 3 for i in range(rows)],
            "pdays": [-1 if i % 3 else 5 for i in range(rows)],
            "previous": [0] * rows,
            "poutcome": ["unknown"] * rows,
            "deposit": [i % 2 for i in range(rows)],
        }
    )


def test_evaluate_predictions_matches_known_small_case():
    metrics = evaluate_predictions(
        y_true=[0, 0, 1, 1],
        y_probability=[0.1, 0.6, 0.4, 0.9],
    )

    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)
    assert metrics["roc_auc"] == pytest.approx(0.75)
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]


def test_train_model_supports_duration_variant_and_reports_gain_importance():
    data = synthetic_clean_data()
    train, validation, test = split_data(data)

    main_pipeline = train_model(train, validation)
    comparison_pipeline = train_model(train, validation, include_duration=True)

    assert isinstance(main_pipeline, Pipeline)
    assert main_pipeline.named_steps[MODEL_STEP].best_iteration is not None
    main_importance = get_feature_importance(main_pipeline)
    comparison_importance = get_feature_importance(comparison_pipeline)
    assert main_importance.is_monotonic_decreasing
    assert not any("duration" in feature for feature in main_importance.index)
    assert "numeric__duration" in comparison_importance.index
    assert (main_importance >= 0).all()
    assert (comparison_importance >= 0).all()

    main_again = train_model(train, validation)
    metrics = evaluate_model(main_pipeline, test)
    metrics_again = evaluate_model(main_again, test)
    for key in SCALAR_METRIC_KEYS:
        assert metrics[key] == pytest.approx(metrics_again[key])
    assert metrics["confusion_matrix"] == metrics_again["confusion_matrix"]


def test_evaluate_model_reports_train_and_test_metrics():
    data = synthetic_clean_data()
    train, validation, test = split_data(data)
    pipeline = train_model(train, validation)

    train_metrics = evaluate_model(pipeline, train)
    test_metrics = evaluate_model(pipeline, test)

    assert set(train_metrics) == METRIC_KEYS
    assert set(test_metrics) == METRIC_KEYS
    for metrics in (train_metrics, test_metrics):
        for key in SCALAR_METRIC_KEYS:
            assert 0.0 <= metrics[key] <= 1.0
        assert len(metrics["confusion_matrix"]) == 2
        assert all(len(row) == 2 for row in metrics["confusion_matrix"])


def test_saved_pipeline_round_trips_and_predicts_one_raw_nasabah(tmp_path):
    data = synthetic_clean_data()
    train, validation, _ = split_data(data)
    pipeline = train_model(train, validation)

    path = tmp_path / "models" / "model_tanpa_duration.joblib"
    save_pipeline(pipeline, path)
    loaded = load_pipeline(path)

    nasabah = data.drop(columns=["deposit"]).iloc[0].to_dict()
    original = predict_nasabah(pipeline, nasabah)
    prediction = predict_nasabah(loaded, nasabah)
    series_prediction = predict_nasabah(loaded, pd.Series(nasabah))

    assert 0.0 <= prediction.probability <= 1.0
    assert prediction.probability == pytest.approx(original.probability)
    assert prediction.predicted_class == original.predicted_class
    assert series_prediction.probability == pytest.approx(prediction.probability)
    assert series_prediction.predicted_class == prediction.predicted_class


class FixedProbabilityPipeline:
    def __init__(self, probability: float) -> None:
        self.probability = probability

    def predict_proba(self, features):
        return np.array([[1 - self.probability, self.probability]])


def test_predict_nasabah_uses_threshold_05_by_default():
    below = predict_nasabah(FixedProbabilityPipeline(0.49), {"age": 40})
    above = predict_nasabah(FixedProbabilityPipeline(0.51), {"age": 40})
    overridden = predict_nasabah(
        FixedProbabilityPipeline(0.49), {"age": 40}, threshold=0.4
    )

    assert below.probability == pytest.approx(0.49)
    assert below.predicted_class == 0
    assert above.predicted_class == 1
    assert overridden.predicted_class == 1
