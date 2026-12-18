from pathlib import Path
import sys

import nbformat


def _stream_text(cell):
    return "".join(
        output.get("text", "")
        for output in cell.get("outputs", [])
        if output.get("output_type") == "stream"
    )


def test_run_notebook_executes_in_project_venv(tmp_path, run_notebook):
    notebook = nbformat.v4.new_notebook()
    notebook.cells.append(
        nbformat.v4.new_code_cell(
            "import sys\n"
            "from pathlib import Path\n"
            "import nasabah_bank\n"
            "print('MARKER_OK')\n"
            "print(f'EXE={Path(sys.executable).resolve()}')\n"
            "print(f'CWD={Path.cwd().resolve()}')\n"
            "print(f'PKG={Path(nasabah_bank.__file__).resolve()}')\n"
        )
    )
    notebook_path = tmp_path / "probe.ipynb"
    nbformat.write(notebook, notebook_path)

    executed = run_notebook(notebook_path)

    output = _stream_text(executed.cells[0])
    import nasabah_bank

    assert "MARKER_OK" in output
    assert f"EXE={Path(sys.executable).resolve()}" in output
    assert f"CWD={tmp_path.resolve()}" in output
    assert f"PKG={Path(nasabah_bank.__file__).resolve()}" in output
