import pandas as pd
import pytest

from nasabah_bank.data import EXPECTED_COLUMNS, clean_data, load_data, split_data


def raw_row(**overrides):
    row = {
        "age": 41,
        "job": "admin.",
        "marital": "married",
        "education": "secondary",
        "default": "no",
        "balance": 1200,
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "day": 15,
        "month": "may",
        "duration": 240,
        "campaign": 2,
        "pdays": -1,
        "previous": 0,
        "poutcome": "unknown",
        "deposit": "yes",
    }
    row.update(overrides)
    return row


def dirty_raw_data():
    return pd.DataFrame(
        [
            raw_row(),
            raw_row(),
            raw_row(job="technician", deposit=" YES "),
            raw_row(
                job="unknown",
                contact="unknown",
                poutcome="unknown",
                deposit="no",
                pdays=-1,
            ),
            raw_row(balance=None),
        ]
    )


def test_clean_data_normalizes_dirty_rows_and_preserves_valid_categories():
    cleaned = clean_data(dirty_raw_data())

    assert list(cleaned.columns) == list(EXPECTED_COLUMNS)
    assert len(cleaned) == 3
    assert cleaned.isna().sum().sum() == 0
    assert set(cleaned["deposit"]) == {0, 1}
    assert cleaned["deposit"].sum() == 2
    assert "unknown" in set(cleaned["job"])
    assert "unknown" in set(cleaned["contact"])
    assert "unknown" in set(cleaned["poutcome"])
    assert (cleaned["pdays"] == -1).any()


def test_clean_data_rejects_missing_columns():
    raw = dirty_raw_data().drop(columns=["deposit"])

    with pytest.raises(ValueError, match="deposit"):
        clean_data(raw)


def test_clean_data_rejects_unexpected_columns():
    raw = dirty_raw_data().assign(extra="x")

    with pytest.raises(ValueError, match="extra"):
        clean_data(raw)


def test_clean_data_rejects_unknown_deposit_values():
    raw = pd.DataFrame([raw_row(deposit="maybe")])

    with pytest.raises(ValueError, match="deposit"):
        clean_data(raw)


def test_load_data_reads_csv_from_path(tmp_path):
    path = tmp_path / "sample.csv"
    dirty_raw_data().to_csv(path, index=False)

    loaded = load_data(path)

    assert list(loaded.columns) == list(EXPECTED_COLUMNS)
    assert len(loaded) == 5


def test_load_data_reads_default_project_dataset():
    loaded = load_data()

    assert loaded.shape == (11162, 17)


def test_split_data_is_stratified_disjoint_and_deterministic():
    data = pd.DataFrame({"nasabah_id": range(100), "deposit": [0, 1] * 50})

    train, validation, test = split_data(data)

    assert len(train) == 64
    assert len(validation) == 16
    assert len(test) == 20
    assert set(train.index).isdisjoint(validation.index)
    assert set(train.index).isdisjoint(test.index)
    assert set(validation.index).isdisjoint(test.index)
    assert (
        set(train.index) | set(validation.index) | set(test.index) == set(data.index)
    )
    for part in (train, validation, test):
        assert part["deposit"].mean() == pytest.approx(0.5)
        assert list(part.columns) == ["nasabah_id", "deposit"]

    train_again, validation_again, test_again = split_data(data)
    assert train_again.equals(train)
    assert validation_again.equals(validation)
    assert test_again.equals(test)
