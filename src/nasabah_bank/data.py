from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "bank.csv"
TARGET_COLUMN = "deposit"
DURATION_COLUMN = "duration"
EXPECTED_COLUMNS = (
    "age",
    "job",
    "marital",
    "education",
    "default",
    "balance",
    "housing",
    "loan",
    "contact",
    "day",
    "month",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    "deposit",
)
CATEGORICAL_COLUMNS = (
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
)
NUMERIC_COLUMNS = (
    "age",
    "balance",
    "day",
    "duration",
    "campaign",
    "pdays",
    "previous",
)
DEFAULT_RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_FRACTION_OF_TRAIN = 0.2
DEPOSIT_LABELS = {"yes": 1, "no": 0}


def load_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw campaign dataset from CSV."""
    return pd.read_csv(path)


def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate, normalize, and clean the raw campaign dataset."""
    missing = [column for column in EXPECTED_COLUMNS if column not in raw.columns]
    unexpected = [column for column in raw.columns if column not in EXPECTED_COLUMNS]
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"kolom tidak ditemukan: {', '.join(missing)}")
        if unexpected:
            details.append(f"kolom tidak dikenal: {', '.join(unexpected)}")
        raise ValueError("Skema data tidak sesuai — " + "; ".join(details))

    data = raw.loc[:, EXPECTED_COLUMNS].copy()
    for column in (*CATEGORICAL_COLUMNS, TARGET_COLUMN):
        data[column] = data[column].astype("string").str.strip().str.lower()
    data = data.drop_duplicates().dropna()

    invalid_deposit = sorted(set(data[TARGET_COLUMN]) - set(DEPOSIT_LABELS))
    if invalid_deposit:
        raise ValueError(f"Nilai deposit tidak dikenal: {', '.join(invalid_deposit)}")

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column])
    data[TARGET_COLUMN] = data[TARGET_COLUMN].map(DEPOSIT_LABELS).astype(int)
    return data.reset_index(drop=True)


def split_data(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split cleaned data into stratified train, validation, and test sets."""
    train, test = train_test_split(
        data,
        test_size=TEST_SIZE,
        stratify=data[TARGET_COLUMN],
        random_state=DEFAULT_RANDOM_STATE,
    )
    train, validation = train_test_split(
        train,
        test_size=VALIDATION_FRACTION_OF_TRAIN,
        stratify=train[TARGET_COLUMN],
        random_state=DEFAULT_RANDOM_STATE,
    )
    return train, validation, test
