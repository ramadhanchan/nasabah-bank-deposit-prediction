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
    "05_efektivitas_jumlah_kontak.png",
    "06_efektivitas_poutcome.png",
)


def test_eda_notebook_executes_and_saves_figures(run_notebook):
    started_at = time.time_ns()

    executed = run_notebook(NOTEBOOK_PATH)

    assert any(
        output.get("output_type") in {"stream", "display_data", "execute_result"}
        for cell in executed.cells
        for output in cell.get("outputs", [])
    )
    for name in EXPECTED_FIGURES:
        figure_path = FIGURES_DIR / name
        assert figure_path.is_file(), f"Grafik hilang: {figure_path}"
        assert figure_path.stat().st_size > 0
        assert figure_path.stat().st_mtime_ns >= started_at


def test_eda_notebook_on_disk_keeps_executed_outputs():
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)

    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert code_cells
    assert any(cell.get("outputs") for cell in code_cells)
