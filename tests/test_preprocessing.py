import pandas as pd

from nasabah_bank.preprocessing import build_preprocessor


def toy_features():
    return pd.DataFrame(
        {
            "job": ["admin.", "unknown"],
            "marital": ["married", "single"],
            "education": ["secondary", "unknown"],
            "default": ["no", "no"],
            "housing": ["yes", "no"],
            "loan": ["no", "yes"],
            "contact": ["cellular", "unknown"],
            "month": ["may", "jun"],
            "poutcome": ["unknown", "success"],
            "age": [41, 30],
            "balance": [1200, 500],
            "day": [15, 20],
            "duration": [240, 90],
            "campaign": [2, 1],
            "pdays": [-1, 5],
            "previous": [0, 2],
        }
    )


def test_build_preprocessor_one_hots_categories_and_keeps_numerics():
    data = toy_features()
    preprocessor = build_preprocessor()

    transformed = preprocessor.fit_transform(data)
    names = list(preprocessor.get_feature_names_out())

    assert not any("duration" in name for name in names)
    assert "categorical__job_admin." in names
    assert "categorical__job_unknown" in names
    assert "categorical__contact_unknown" in names
    assert "numeric__age" in names
    assert "numeric__pdays" in names
    assert transformed[:, names.index("numeric__age")].tolist() == data["age"].tolist()
    assert (
        transformed[:, names.index("numeric__pdays")].tolist()
        == data["pdays"].tolist()
    )
    assert transformed[1, names.index("categorical__job_unknown")] == 1.0


def test_build_preprocessor_can_include_duration():
    data = toy_features()
    preprocessor = build_preprocessor(include_duration=True)

    transformed = preprocessor.fit_transform(data)
    names = list(preprocessor.get_feature_names_out())

    assert "numeric__duration" in names
    assert (
        transformed[:, names.index("numeric__duration")].tolist()
        == data["duration"].tolist()
    )
