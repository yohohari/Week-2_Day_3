from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler


RANDOM_STATE = 42


def make_data():
    """Create a small mixed numeric/categorical dataset."""
    x_array, y = make_classification(
        n_samples=600,
        n_features=8,
        n_informative=6,
        n_redundant=1,
        n_classes=2,
        class_sep=1.1,
        random_state=RANDOM_STATE,
    )

    x = pd.DataFrame(
        x_array,
        columns=[
            "num_1",
            "num_2",
            "num_3",
            "num_4",
            "num_5",
            "num_6",
            "cat_1",
            "cat_2",
        ],
    )

    # Turn two numeric columns into readable categories.
    x["cat_1"] = pd.cut(
        x["cat_1"], bins=[-np.inf, -0.5, 0.5, np.inf], labels=["low", "mid", "high"]
    ).astype(object)
    x["cat_2"] = pd.cut(
        x["cat_2"], bins=[-np.inf, 0, np.inf], labels=["left", "right"]
    ).astype(object)

    # Add a few missing values to show that imputing happens inside the pipeline.
    x.iloc[::50, 0] = np.nan
    x.iloc[1::60, 6] = None
    return x, y


def make_pipeline(include_polynomial=False):
    numeric_columns = ["num_1", "num_2", "num_3", "num_4", "num_5", "num_6"]
    categorical_columns = ["cat_1", "cat_2"]

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if include_polynomial:
        numeric_steps.append(("polynomial", PolynomialFeatures(degree=2, include_bias=False)))
    numeric_steps.append(("scaler", StandardScaler()))

    preprocessing = ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), numeric_columns),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            ),
        ]
    )

    return Pipeline(
        [
            ("preprocessing", preprocessing),
            ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )


def main():
    x, y = make_data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    pipeline = make_pipeline()
    scores = cross_val_score(pipeline, x, y, cv=cv, scoring="accuracy")
    print(f"Pipeline CV accuracy: {scores.mean():.2f} +/- {scores.std():.2f}")
    print("Each fold fitted preprocessing only on that fold's training data.")

    pipeline.fit(x, y)

    # Find raw rows that produce 0, 1, and 0 predictions.
    all_predictions = pipeline.predict(x)
    first_zero = np.flatnonzero(all_predictions == 0)[0]
    first_one = np.flatnonzero(all_predictions == 1)[0]
    remaining_zero = np.flatnonzero(all_predictions == 0)
    remaining_zero = remaining_zero[remaining_zero != first_zero][0]

    new_rows = x.iloc[[first_zero, first_one, remaining_zero]].copy()
    print("Predictions for new rows:", pipeline.predict(new_rows).tolist())

    model_path = Path(__file__).with_name("pipeline.joblib")
    joblib.dump(pipeline, model_path)
    loaded_pipeline = joblib.load(model_path)
    print("Loaded pipeline predictions:", loaded_pipeline.predict(new_rows).tolist())

    polynomial_pipeline = make_pipeline(include_polynomial=True)
    polynomial_scores = cross_val_score(
        polynomial_pipeline, x, y, cv=cv, scoring="accuracy"
    )
    print(
        "Polynomial Pipeline CV accuracy:"
        f" {polynomial_scores.mean():.2f} +/- {polynomial_scores.std():.2f}"
    )


if __name__ == "__main__":
    main()
