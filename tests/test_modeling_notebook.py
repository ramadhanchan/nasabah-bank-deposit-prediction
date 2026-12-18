import time
from pathlib import Path

import nbformat

from nasabah_bank.data import load_data
from nasabah_bank.modeling import (
    PREPROCESSOR_STEP,
    load_pipeline,
    predict_nasabah,
)

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "02_modeling.ipynb"
MODEL_PATH = ROOT / "models" / "model_tanpa_duration.joblib"
FIGURES_DIR = ROOT / "figures"
EXPECTED_FIGURES = (
    "08_perbandingan_metrik_model.png",
    "09_confusion_matrix_model.png",
    "10_feature_importance_gain.png",
)
REQUIRED_OUTPUT_TOKENS = (
    "tanpa duration",
    "dengan duration",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "confusion matrix",
)


def _stream_text(cell):
    return "".join(
        output.get("text", "")
        for output in cell.get("outputs", [])
        if output.get("output_type") == "stream"
    )


def test_modeling_notebook_executes_and_produces_model_artifacts(run_notebook):
    started_at = time.time_ns()

    executed = run_notebook(NOTEBOOK_PATH)

    code_cells = [cell for cell in executed.cells if cell.cell_type == "code"]
    assert not any(
        output.get("output_type") == "error"
        for cell in code_cells
        for output in cell.get("outputs", [])
    )
    assert any(
        "image/png" in output.get("data", {})
        for cell in code_cells
        for output in cell.get("outputs", [])
    )
    text = "\n".join(_stream_text(cell) for cell in code_cells).lower()
    for token in REQUIRED_OUTPUT_TOKENS:
        assert token in text, f"Output notebook tidak memuat: {token}"

    for name in EXPECTED_FIGURES:
        figure_path = FIGURES_DIR / name
        assert figure_path.is_file(), f"Grafik hilang: {figure_path}"
        stat = figure_path.stat()
        assert stat.st_size > 0
        assert stat.st_mtime_ns >= started_at

    assert MODEL_PATH.is_file()
    model_stat = MODEL_PATH.stat()
    assert model_stat.st_size > 0
    assert model_stat.st_mtime_ns >= started_at

    pipeline = load_pipeline(MODEL_PATH)
    feature_names = pipeline.named_steps[PREPROCESSOR_STEP].get_feature_names_out()
    assert not any("duration" in feature for feature in feature_names)

    raw = load_data()
    nasabah = raw.drop(columns=["deposit"]).iloc[0].to_dict()
    prediction = predict_nasabah(pipeline, nasabah)
    assert 0.0 <= prediction.probability <= 1.0
    assert prediction.predicted_class in {0, 1}
    assert prediction.predicted_class == int(prediction.probability >= 0.5)


def test_modeling_notebook_on_disk_keeps_executed_outputs():
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)

    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert code_cells
    assert all(cell.get("outputs") for cell in code_cells)
    assert all(cell.get("execution_count") is not None for cell in code_cells)
    assert not any(
        output.get("output_type") == "error"
        for cell in code_cells
        for output in cell.get("outputs", [])
    )
    assert any(
        "image/png" in output.get("data", {})
        for cell in code_cells
        for output in cell.get("outputs", [])
    )
