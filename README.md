# Week 2 - Day 3: Machine Learning

This folder contains four hands-on tasks covering preprocessing, scaling, feature
engineering, and reusable modeling pipelines.

## Tasks

| Task | Topic | Folder | Main files |
| --- | --- | --- | --- |
| 1 | Imputing and encoding | [Task_1](./Task_1) | [imputing_and_encoding.py](./Task_1/imputing_and_encoding.py), [imputing_and_encoding.ipynb](./Task_1/imputing_and_encoding.ipynb) |
| 2 | Scaling and model comparison | [Task_2](./Task_2) | [scaling.py](./Task_2/scaling.py), [scaling.ipynb](./Task_2/scaling.ipynb) |
| 3 | Customer feature engineering | [Task_3](./Task_3) | [customer_features.py](./Task_3/customer_features.py), [customer_features.ipynb](./Task_3/customer_features.ipynb) |
| 4 | Pipeline and ColumnTransformer | [Task_4](./Task_4) | [pipeline.py](./Task_4/pipeline.py), [pipeline.ipynb](./Task_4/pipeline.ipynb) |

## Setup

Run this from the repository/workspace folder:

```bash
python -m pip install pandas numpy matplotlib scikit-learn joblib jupyter
```

The notebooks can be opened in Jupyter or VS Code and run cell by cell. The scripts
can also be run directly from their task folders:

```bash
cd Task_1
python imputing_and_encoding.py

cd ../Task_2
python scaling.py

cd ../Task_3
python customer_features.py

cd ../Task_4
python pipeline.py
```

## What each task covers

- **Task 1:** `SimpleImputer`, `KNNImputer`, `OneHotEncoder`, `OrdinalEncoder`,
  and `LabelEncoder`, including why `LabelEncoder` is intended for targets rather
  than nominal input features.
- **Task 2:** `StandardScaler`, `MinMaxScaler`, train-only fitting, KNN and decision
  tree scaling behavior, and the optional `RobustScaler` comparison.
- **Task 3:** Signup-date decomposition, days since last purchase, spend-per-visit,
  `log1p` transformation, histograms, and feature/churn correlation.
- **Task 4:** `ColumnTransformer`, preprocessing pipelines, nested preprocessing
  during cross-validation, raw-row prediction, model persistence with `joblib`, and
  an optional polynomial numeric branch.

Individual task instructions and outputs are documented in each task's README.
