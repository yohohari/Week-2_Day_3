# Task 4: Pipeline and ColumnTransformer

This task builds preprocessing and logistic regression as a single sklearn pipeline,
evaluates it with cross-validation, predicts raw rows, persists the model, and tests
an optional polynomial numeric branch.

## Files

| File | Description |
| --- | --- |
| [pipeline.py](./pipeline.py) | Standalone implementation. |
| [pipeline.ipynb](./pipeline.ipynb) | Notebook version. |
| [pipeline.joblib](./pipeline.joblib) | Saved fitted pipeline produced by the script/notebook. |
| [output.txt](./output.txt) and [Output.png](./Output.png) | Example run output/artifact. |

## Run

From this folder:

```bash
python -m pip install pandas numpy scikit-learn joblib jupyter
python pipeline.py
```

Or open [pipeline.ipynb](./pipeline.ipynb) and run all cells.

## Pipeline design

- Numeric columns use median imputation and `StandardScaler`.
- Categorical columns use most-frequent imputation and
  `OneHotEncoder(handle_unknown="ignore")`.
- `ColumnTransformer` routes each column group to the correct preprocessing branch.
- `Pipeline` applies preprocessing and `LogisticRegression` as one estimator.
- An optional numeric branch adds `PolynomialFeatures(degree=2,
  include_bias=False)` before scaling.

## Leakage prevention

`cross_val_score` clones/fits the complete pipeline independently for each fold.
Imputation, encoding, and scaling therefore learn only from that fold's training
portion and never from its validation portion:

```python
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(pipeline, x, y, cv=cv, scoring="accuracy")
```

After fitting, the pipeline accepts raw rows directly; the caller does not need to
manually impute or scale them.

## Persistence

The script saves the fitted pipeline with `joblib.dump` and reloads it with
`joblib.load`, then compares predictions from the saved pipeline.

```text
Pipeline CV accuracy: varies with the data/version
Predictions for new rows: [0 1 0]  # example; see actual script output
```
