# Task 2: Feature Scaling

Beginner-friendly implementation of **feature scaling** using `pandas`, `matplotlib`, and `scikit-learn`, covering `StandardScaler`, `MinMaxScaler`, train-only fitting (no data leakage), model sensitivity (**KNN vs Decision Tree**), and **`RobustScaler` on outliers**.

## Files Included

| File | Description |
| --- | --- |
| [scaling.ipynb](./scaling.ipynb) | Executed Jupyter Notebook with step-by-step markdown notes, easy Python code, outputs, and inline visualizations. |
| [scaling.py](./scaling.py) | Standalone Python script containing the same beginner-friendly pipeline and saving the visualization PNGs. |
| [scaler_comparison.png](./scaler_comparison.png) | Visual comparison of `age` and `income` before scaling vs `StandardScaler` vs `MinMaxScaler`. |
| [model_accuracy_comparison.png](./model_accuracy_comparison.png) | Bar chart comparing `KNeighborsClassifier` and `DecisionTreeClassifier` accuracy with and without scaling. |
| [robust_scaler_outliers.png](./robust_scaler_outliers.png) | Visual comparison showing how `RobustScaler` preserves normal data spread despite an extreme outlier. |
| [README.md](./README.md) | Documentation of concepts, rules, model explanations, comparisons, and outputs. |

---

## Prerequisites & How to Run

Install the required packages if not already installed:

```bash
pip install pandas matplotlib scikit-learn jupyter
```

Run the Python script (saves all 3 visualization PNGs in this folder):

```bash
python scaling.py
```

Or open and run the notebook in Jupyter / VS Code:

```bash
python -m jupyter notebook scaling.ipynb
```

---

## Concepts Covered

### 1. `StandardScaler` (`mean ≈ 0`, `std ≈ 1`)
- Centers each feature around `0` by subtracting the mean and scales to unit variance (`(x - mean) / std`).
- Verified on `age` (`[22, 28, 35, 40, 50]`) and `income` (`[25000, 50000, 40000, 80000, 55000]`):
  - **Mean:** `age = 0.0`, `income = 0.0`
  - **Std Dev (`ddof=0`):** `age = 1.0`, `income = 1.0` *(Note: `scikit-learn` uses population std `ddof=0`; `pandas` default `.std()` uses `ddof=1`.)*

### 2. `MinMaxScaler` (Range `0` to `1`)
- Rescales every feature linearly into the exact `[0, 1]` range using `(x - min) / (max - min)`.
- Verified on `age` and `income`:
  - **Min:** `age = 0.0`, `income = 0.0`
  - **Max:** `age = 1.0`, `income = 1.0`

![Original vs StandardScaler vs MinMaxScaler](./scaler_comparison.png)

---

### 3. Golden Rule: Always Fit Scalers on Training Data Only

Never fit a scaler on the test set or on the full dataset before splitting — doing so causes **data leakage** (information from `X_test` leaks into training).

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # Fit + transform ONLY on training data
X_test_scaled = scaler.transform(X_test)        # Transform ONLY on test data
```

---

### 4. When Scaling Matters: KNN vs Decision Tree (Breast Cancer Dataset)

Using `load_breast_cancer()` (`X_train: (426, 30)`, `X_test: (143, 30)` with `test_size=0.25, random_state=1, stratify=y`):

| Model | Without Scaling | With `StandardScaler` | Effect of Scaling |
| --- | :---: | :---: | --- |
| `KNeighborsClassifier` | `0.9301` (`0.93`) | **`0.9650` (`0.97`)** | Improves accuracy significantly |
| `DecisionTreeClassifier` | `0.9301` (`0.93`) | **`0.9301` (`0.93`)** | Identical (no change) |

```text
KNN without scaling: 0.93 | with scaling: 0.97 | Decision tree: 0.93 (same in both cases)
```

![KNN vs Decision Tree Accuracy Comparison](./model_accuracy_comparison.png)

#### Why Does Decision Tree Accuracy NOT Change?
1. **Threshold-based splits:** A decision tree inspects one feature at a time using threshold rules (e.g., `feature <= value`).
2. **Order preservation:** Scaling is a monotonic transformation — if `a < b` before scaling, then `a_scaled < b_scaled` after scaling. So the tree finds the exact same splits and makes the exact same predictions.
3. **Why KNN improves:** KNN computes Euclidean distances across all features simultaneously. Without scaling, features with large numeric values (like tumor `area` in thousands) completely overpower features with tiny ranges (like `smoothness` around `0.1`). Scaling gives every feature equal weight.

---

## Bonus Challenge: `RobustScaler` on Data with Outliers

Tested on `income = [30000, 35000, 40000, 45000, 50000, 500000]` (where `500,000` is an extreme outlier):

| Row | `income` | `StandardScaler` | `MinMaxScaler` | `RobustScaler` |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 30000 | -0.505 | 0.000 | **-1.0** |
| 1 | 35000 | -0.476 | 0.011 | **-0.6** |
| 2 | 40000 | -0.447 | 0.021 | **-0.2** |
| 3 | 45000 | -0.418 | 0.032 | **0.2** |
| 4 | 50000 | -0.389 | 0.043 | **0.6** |
| 5 *(outlier)* | 500000 | 2.234 | 1.000 | 36.6 |

- **`StandardScaler`** uses mean and standard deviation, both heavily pulled up by `500,000`, squashing all normal incomes into `[-0.505, -0.389]`.
- **`MinMaxScaler`** uses min and max, so the single outlier claims `1.000` and compresses all normal incomes into `[0.000, 0.043]`.
- **`RobustScaler`** uses **median** and **IQR (`Q3 - Q1`)**, ignoring the outlier so normal incomes remain cleanly spread (`[-1.0, +0.6]`) centered around `0`.

![RobustScaler vs StandardScaler vs MinMaxScaler on Outliers](./robust_scaler_outliers.png)
