import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


RANDOM_SEED = 42
CUSTOMER_COUNT = 200
REFERENCE_DATE = pd.Timestamp("2025-12-31")


def make_customers():
    rng = np.random.default_rng(RANDOM_SEED)

    signup_start = pd.Timestamp("2022-01-01")
    signup_end = REFERENCE_DATE
    signup_days = (signup_end - signup_start).days
    signup_offsets = rng.integers(0, signup_days + 1, size=CUSTOMER_COUNT)
    signup_dates = signup_start + pd.to_timedelta(signup_offsets, unit="D")

    # Give some customers a recent purchase and some a purchase long ago.
    last_purchase_dates = []
    for signup in signup_dates:
        possible_days = (REFERENCE_DATE - signup).days
        if possible_days == 0:
            last_purchase_dates.append(signup)
        else:
            purchase_offset = rng.integers(0, possible_days + 1)
            last_purchase_dates.append(signup + pd.to_timedelta(purchase_offset, unit="D"))

    total_spend = rng.lognormal(mean=7.2, sigma=0.9, size=CUSTOMER_COUNT).round(2)
    visits = rng.integers(1, 31, size=CUSTOMER_COUNT)

    customers = pd.DataFrame({
        "customer_id": np.arange(1, CUSTOMER_COUNT + 1),
        "signup_date": signup_dates,
        "last_purchase_date": pd.to_datetime(last_purchase_dates),
        "total_spend": total_spend,
        "visits": visits,
    })

    customers["days_since_last_purchase"] = (
        REFERENCE_DATE - customers["last_purchase_date"]
    ).dt.days

    # Churn is more likely when the latest purchase was a long time ago.
    churn_probability = 1 / (
        1 + np.exp(-(customers["days_since_last_purchase"] - 180) / 70)
    )
    customers["churned"] = (
        rng.random(CUSTOMER_COUNT) < churn_probability
    ).astype(int)
    return customers


def create_features(customers):
    customers = customers.copy()
    customers["signup_year"] = customers["signup_date"].dt.year
    customers["signup_month"] = customers["signup_date"].dt.month
    customers["signup_weekday"] = customers["signup_date"].dt.day_of_week
    customers["spend_per_visit"] = customers["total_spend"] / customers["visits"]
    customers["log_total_spend"] = np.log1p(customers["total_spend"])
    return customers


def plot_spend_histograms(customers):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].hist(customers["total_spend"], bins=20, edgecolor="black")
    axes[0].set_title("Total spend (before log1p)")
    axes[0].set_xlabel("total_spend")

    axes[1].hist(customers["log_total_spend"], bins=20, edgecolor="black")
    axes[1].set_title("Total spend (after log1p)")
    axes[1].set_xlabel("log1p(total_spend)")

    for ax in axes:
        ax.set_ylabel("Number of customers")
    plt.tight_layout()
    plt.savefig("spend_histograms.png", dpi=150)
    plt.show()


def main():
    customers = make_customers()
    customers = create_features(customers)

    feature_columns = [
        "signup_year",
        "signup_month",
        "signup_weekday",
        "days_since_last_purchase",
        "spend_per_visit",
        "log_total_spend",
    ]
    correlation_table = (
        customers[feature_columns + ["churned"]]
        .corr()["churned"]
        .drop("churned")
        .rename("correlation_with_churned")
        .reset_index()
        .rename(columns={"index": "feature"})
        .sort_values("correlation_with_churned", key=abs, ascending=False)
    )

    customers.to_csv("customers.csv", index=False)
    correlation_table.to_csv("feature_correlations.csv", index=False)
    print(customers.head())
    print("\nCorrelation table:")
    print(correlation_table.to_string(index=False))
    plot_spend_histograms(customers)


if __name__ == "__main__":
    main()
