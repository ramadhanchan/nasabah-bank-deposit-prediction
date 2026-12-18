import importlib.metadata as metadata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_project_package_is_importable():
    import nasabah_bank

    assert Path(nasabah_bank.__file__).resolve().is_relative_to(ROOT / "src")


def test_dataset_copy_is_readable_with_expected_shape():
    data = pd.read_csv(ROOT / "data" / "bank.csv")

    assert data.shape == (11162, 17)
    assert "deposit" in data.columns


def test_pinned_dependencies_match_installed_versions():
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()

    for line in requirements:
        if not line.strip():
            continue
        name, _, version = line.partition("==")
        assert version, f"{name} belum di-pin"
        assert metadata.version(name) == version
