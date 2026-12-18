import json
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
    import nasabah_bank

    notebook = nbformat.v4.new_notebook()
    notebook.cells.append(
        nbformat.v4.new_code_cell(
            "import json, sys\n"
            "from pathlib import Path\n"
            "import nasabah_bank\n"
            "print('MARKER_OK')\n"
            "print(json.dumps({\n"
            "    'exe': str(Path(sys.executable).resolve()),\n"
            "    'cwd': str(Path.cwd().resolve()),\n"
            "    'pkg': str(Path(nasabah_bank.__file__).resolve()),\n"
            "}))\n"
        )
    )
    notebook_path = tmp_path / "probe.ipynb"
    nbformat.write(notebook, notebook_path)

    executed = run_notebook(notebook_path)

    lines = _stream_text(executed.cells[0]).strip().splitlines()
    assert lines[0] == "MARKER_OK"
    assert json.loads(lines[1]) == {
        "exe": str(Path(sys.executable).resolve()),
        "cwd": str(tmp_path.resolve()),
        "pkg": str(Path(nasabah_bank.__file__).resolve()),
    }
