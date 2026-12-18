import time
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "01_eda.ipynb"
FIGURES_DIR = ROOT / "figures"
EXPECTED_FIGURES = (
    "01_distribusi_deposit.png",
    "02_segmen_kategorikal.png",
    "03_segmen_umur_saldo.png",
    "04_efektivitas_bulan.png",
    "05_efektivitas_kanal_kontak.png",
    "06_efektivitas_jumlah_kontak.png",
    "07_efektivitas_poutcome.png",
)


def test_eda_notebook_executes_and_saves_figures(run_notebook):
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
    for name in EXPECTED_FIGURES:
        figure_path = FIGURES_DIR / name
        assert figure_path.is_file(), f"Grafik hilang: {figure_path}"
        stat = figure_path.stat()
        assert stat.st_size > 0
        assert stat.st_mtime_ns >= started_at


def test_eda_notebook_on_disk_keeps_executed_outputs():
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
