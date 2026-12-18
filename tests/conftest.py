import json
import os
import sys
import tempfile
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

KERNEL_NAME = "nasabah-bank-venv"


def _install_venv_kernelspec() -> Path:
    root = Path(tempfile.gettempdir()) / f"nasabah-bank-jupyter-{os.getuid()}"
    kernel_dir = root / "kernels" / KERNEL_NAME
    kernel_dir.mkdir(parents=True, exist_ok=True)
    kernel_spec = {
        "argv": [
            str(Path(sys.executable)),
            "-m",
            "ipykernel_launcher",
            "-f",
            "{connection_file}",
        ],
        "display_name": "Nasabah Bank (.venv)",
        "language": "python",
    }
    (kernel_dir / "kernel.json").write_text(
        json.dumps(kernel_spec), encoding="utf-8"
    )
    existing = os.environ.get("JUPYTER_PATH")
    os.environ["JUPYTER_PATH"] = (
        str(root) if not existing else os.pathsep.join([str(root), existing])
    )
    return root


@pytest.fixture(scope="session", autouse=True)
def project_venv_kernelspec():
    return _install_venv_kernelspec()


@pytest.fixture
def run_notebook():
    def _run(notebook_path: Path, *, timeout: int = 600):
        path = Path(notebook_path).resolve()
        notebook = nbformat.read(path, as_version=4)
        client = NotebookClient(
            notebook,
            timeout=timeout,
            kernel_name=KERNEL_NAME,
            resources={"metadata": {"path": str(path.parent)}},
        )
        client.execute()
        return notebook

    return _run
