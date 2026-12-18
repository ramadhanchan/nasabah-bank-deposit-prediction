from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from nasabah_bank.data import CATEGORICAL_COLUMNS, DURATION_COLUMN, NUMERIC_COLUMNS


def build_preprocessor(*, include_duration: bool = False) -> ColumnTransformer:
    """Build the preprocessing pipeline for model features."""
    numeric_features = [
        column
        for column in NUMERIC_COLUMNS
        if include_duration or column != DURATION_COLUMN
    ]
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_COLUMNS),
            ),
            ("numeric", "passthrough", numeric_features),
        ],
        remainder="drop",
    )
