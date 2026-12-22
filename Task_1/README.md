# Task 1: Imputing and Encoding

Beginner-friendly implementation of **missing value imputation** and **categorical encoding** using `pandas` and `scikit-learn`, printing the DataFrame after every step.

## Files Included

| File | Description |
| --- | --- |
| [imputing_and_encoding.ipynb](./imputing_and_encoding.ipynb) | Executed Jupyter Notebook with step-by-step markdown notes, easy Python code, and saved DataFrame outputs after every step. |
| [imputing_and_encoding.py](./imputing_and_encoding.py) | Standalone Python script containing the same step-by-step pipeline for quick terminal execution. |
| [README.md](./README.md) | Documentation of concepts, comparisons, file usage, and outputs. |

## Prerequisites & How to Run

Install the required packages if not already installed:

```bash
pip install pandas scikit-learn jupyter
```

Run the Python script:

```bash
python imputing_and_encoding.py
```

Or open and run the notebook in Jupyter / VS Code:

```bash
jupyter notebook imputing_and_encoding.ipynb
```

---

## Concepts Covered

1. **`SimpleImputer`**
   - Fills missing numeric values (`age` and `income`) using `strategy='median'`.
   - Fills missing categorical values (`city`) using `strategy='most_frequent'` (`'Chennai'`).
2. **`KNNImputer`**
   - Fills missing values in numeric columns (`age`, `income`) using the mean of the nearest neighbors (`n_neighbors=2`) based on the other numeric feature.
3. **`OneHotEncoder`**
   - Encodes nominal categories (`city`: Chennai, Delhi, Mumbai) into separate binary columns (`city_Chennai`, `city_Delhi`, `city_Mumbai`) without implying any order.
4. **`OrdinalEncoder`**
   - Encodes ordered categories (`size`) using `categories=[['S', 'M', 'L']]` so the mapping preserves the true size order: `S -> 0.0`, `M -> 1.0`, `L -> 2.0` (avoiding default alphabetical order `L < M < S`).
5. **`LabelEncoder`**
   - Encodes the 1D target column (`target`: `'No' -> 0`, `'Yes' -> 1`).

---

## Comparison: `SimpleImputer(strategy='median')` vs `KNNImputer`

| Row | `age` (Original) | `age` (`SimpleImputer`) | `age` (`KNNImputer`) | `income` (Original) | `income` (`SimpleImputer`) | `income` (`KNNImputer`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 25.0 | 25.0 | 25.0 | 30000.0 | 30000.0 | 30000.0 |
| 1 | NaN | **35.0** | **30.0** | 45000.0 | 45000.0 | 45000.0 |
| 2 | 40.0 | 40.0 | 40.0 | NaN | **48500.0** | **55000.0** |
| 3 | 35.0 | 35.0 | 35.0 | 80000.0 | 80000.0 | 80000.0 |
| 4 | NaN | **35.0** | **30.0** | 52000.0 | 52000.0 | 52000.0 |

- **`SimpleImputer(strategy='median')`** uses a single column-wide median (`35.0` for `age`, `48500.0` for `income`), ignoring values in other columns.
- **`KNNImputer(n_neighbors=2)`** uses the nearest rows in the other numeric column (`30.0` for missing `age`, `55000.0` for missing `income`), which better captures relationships between numeric features.

---

## Why `LabelEncoder` Should NOT Be Used for Input Features

1. **Creates a false numeric order:** `LabelEncoder` assigns integers (`0, 1, 2, ...`) alphabetically. For nominal input features like `city` (`Chennai=0, Delhi=1, Mumbai=2`), models can mistakenly interpret `Mumbai > Delhi > Chennai` or perform arithmetic on category codes.
2. **Built only for 1D target labels (`y`):** `LabelEncoder` expects a 1D target array, whereas `OneHotEncoder` and `OrdinalEncoder` work on 2D input feature matrices (`X`) and support nominal encoding or explicit category order.

---

## Final Encoded DataFrame Output

```text
    age   income  size  city_Chennai  city_Delhi  city_Mumbai  target
0  25.0  30000.0   0.0           1.0         0.0          0.0       0
1  35.0  45000.0   2.0           0.0         0.0          1.0       1
2  40.0  48500.0   1.0           1.0         0.0          0.0       0
3  35.0  80000.0   0.0           1.0         0.0          0.0       1
4  35.0  52000.0   2.0           0.0         1.0          0.0       1
```
