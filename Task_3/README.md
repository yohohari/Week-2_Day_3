# Task 3: Creating New Features

This task generates 200 synthetic customers and engineers features from signup and
purchase dates.

## Files

| File | Description |
| --- | --- |
| [customer_features.py](./customer_features.py) | Standalone implementation. |
| [customer_features.ipynb](./customer_features.ipynb) | Notebook version with step-by-step outputs. |
| [customers.csv](./customers.csv) | Generated customer dataset. |
| [feature_correlations.csv](./feature_correlations.csv) | Correlation table for engineered features. |
| [correlation_table.txt](./correlation_table.txt) | Correlation table as text. |
| [spend_histograms.png](./spend_histograms.png) | Spend distribution before and after `log1p`. |
| [step5_feature_usefulness_conclusion.txt](./step5_feature_usefulness_conclusion.txt) | Three-line feature usefulness conclusion. |

## Run

From this folder:

```bash
python -m pip install pandas numpy matplotlib jupyter
python customer_features.py
```

Or open [customer_features.ipynb](./customer_features.ipynb) in Jupyter or VS Code
and run all cells.

## Steps

1. Generate 200 customers with `signup_date`, `last_purchase_date`, `total_spend`,
   `visits`, and a synthetic `churned` target.
2. Derive `signup_year`, `signup_month`, and `signup_weekday`.
3. Calculate `days_since_last_purchase` using a fixed reference date and create
   `spend_per_visit = total_spend / visits`.
4. Apply `np.log1p` to skewed `total_spend` and compare histograms before and after
   the transform.
5. Print a correlation table for engineered features versus `churned`.

## Feature usefulness conclusion

The conclusion is stored in
[step5_feature_usefulness_conclusion.txt](./step5_feature_usefulness_conclusion.txt).
In this synthetic dataset, `days_since_last_purchase` is generally the strongest
candidate because it directly measures purchase inactivity. Correlations should be
treated as exploratory: a strong correlation may be synthetic or cohort-related,
and correlation alone does not establish causation.
