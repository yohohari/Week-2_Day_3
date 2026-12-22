"""
Task 2: Feature Scaling
Demonstrates StandardScaler, MinMaxScaler, train-only fitting (no data leakage),
KNN vs Decision Tree on the Breast Cancer dataset, and RobustScaler on outliers.
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# ------------------------------------------------------------------
# Step 1: Apply StandardScaler to age and income
# Confirm mean is about 0 and standard deviation is about 1
# ------------------------------------------------------------------
df = pd.DataFrame({
    'age': [22, 28, 35, 40, 50],
    'income': [25000, 50000, 40000, 80000, 55000]
})

print("Step 1 - Original DataFrame:")
print(df)

std_scaler = StandardScaler()
df_std = pd.DataFrame(std_scaler.fit_transform(df), columns=df.columns)

print("\nAfter StandardScaler:")
print(df_std.round(4))
print("\nStandardScaler Mean (about 0):")
print(df_std.mean().round(4))
print("\nStandardScaler Std Dev with ddof=0 (about 1):")
print(df_std.std(ddof=0).round(4))

# ------------------------------------------------------------------
# Step 2: Apply MinMaxScaler to age and income
# Confirm range is 0 to 1
# ------------------------------------------------------------------
minmax_scaler = MinMaxScaler()
df_minmax = pd.DataFrame(minmax_scaler.fit_transform(df), columns=df.columns)

print("\nStep 2 - After MinMaxScaler:")
print(df_minmax.round(4))
print("\nMinMaxScaler Min (0.0):")
print(df_minmax.min().round(4))
print("\nMinMaxScaler Max (1.0):")
print(df_minmax.max().round(4))

# Visualization 1: Original vs StandardScaler vs MinMaxScaler
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))

axes[0].scatter(df['age'], df['income'], color='steelblue', s=70)
axes[0].set_title('Original Data')
axes[0].set_xlabel('age')
axes[0].set_ylabel('income')
axes[0].grid(True, alpha=0.3)

axes[1].scatter(df_std['age'], df_std['income'], color='darkorange', s=70)
axes[1].axhline(0, color='gray', linestyle='--', linewidth=0.8)
axes[1].axvline(0, color='gray', linestyle='--', linewidth=0.8)
axes[1].set_title('StandardScaler (mean=0, std=1)')
axes[1].set_xlabel('age (scaled)')
axes[1].set_ylabel('income (scaled)')
axes[1].grid(True, alpha=0.3)

axes[2].scatter(df_minmax['age'], df_minmax['income'], color='seagreen', s=70)
axes[2].set_title('MinMaxScaler (range 0 to 1)')
axes[2].set_xlabel('age (scaled)')
axes[2].set_ylabel('income (scaled)')
axes[2].set_xlim(-0.1, 1.1)
axes[2].set_ylim(-0.1, 1.1)
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('scaler_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

# ------------------------------------------------------------------
# Step 3: Always fit scalers on training data only (avoid data leakage)
# Correct code pattern:
#   scaler = StandardScaler()
#   X_train_scaled = scaler.fit_transform(X_train)   # fit + transform on train
#   X_test_scaled  = scaler.transform(X_test)        # ONLY transform on test
# ------------------------------------------------------------------
data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=1, stratify=y
)

# Correct: fit ONLY on X_train, then transform X_test using train mean & std
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nStep 3 - Breast Cancer Dataset Split & Train-Only Scaling:")
print(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
print("Fitted scaler on X_train only, then transformed X_test.")

# ------------------------------------------------------------------
# Step 4: Train KNeighborsClassifier with and without scaling
# ------------------------------------------------------------------
knn_raw = KNeighborsClassifier()
knn_raw.fit(X_train, y_train)
knn_acc_raw = accuracy_score(y_test, knn_raw.predict(X_test))

knn_scaled = KNeighborsClassifier()
knn_scaled.fit(X_train_scaled, y_train)
knn_acc_scaled = accuracy_score(y_test, knn_scaled.predict(X_test_scaled))

print(f"\nStep 4 - KNN without scaling: {knn_acc_raw:.4f} ({knn_acc_raw:.2f})")
print(f"Step 4 - KNN with scaling:    {knn_acc_scaled:.4f} ({knn_acc_scaled:.2f})")

# ------------------------------------------------------------------
# Step 5: Train DecisionTreeClassifier with and without scaling
# ------------------------------------------------------------------
dt_raw = DecisionTreeClassifier(random_state=42)
dt_raw.fit(X_train, y_train)
dt_acc_raw = accuracy_score(y_test, dt_raw.predict(X_test))

dt_scaled = DecisionTreeClassifier(random_state=42)
dt_scaled.fit(X_train_scaled, y_train)
dt_acc_scaled = accuracy_score(y_test, dt_scaled.predict(X_test_scaled))

print(f"\nStep 5 - Decision Tree without scaling: {dt_acc_raw:.4f} ({dt_acc_raw:.2f})")
print(f"Step 5 - Decision Tree with scaling:    {dt_acc_scaled:.4f} ({dt_acc_scaled:.2f})")

print(
    f"\nSummary -> KNN without scaling: {knn_acc_raw:.2f} | "
    f"with scaling: {knn_acc_scaled:.2f} | "
    f"Decision tree: {dt_acc_raw:.2f} (same in both cases)"
)
print(
    "\nWhy Decision Tree does NOT change with scaling:\n"
    "- Decision trees split one feature at a time using thresholds (e.g., feature <= value).\n"
    "- Scaling preserves the rank order of values (if a < b before, then a_scaled < b_scaled after),\n"
    "  so the tree finds the exact same splits and predictions.\n"
    "- KNN relies on Euclidean distances across all features, so unscaled features with huge ranges\n"
    "  dominate the distance calculation until scaled."
)

# Visualization 2: KNN vs Decision Tree Accuracy Comparison
models = ['KNN', 'Decision Tree']
without_scaling = [knn_acc_raw, dt_acc_raw]
with_scaling = [knn_acc_scaled, dt_acc_scaled]

x_pos = [0, 1]
width = 0.35

fig, ax = plt.subplots(figsize=(7, 4.5))
bars1 = ax.bar([p - width / 2 for p in x_pos], without_scaling, width, label='Without Scaling', color='lightcoral')
bars2 = ax.bar([p + width / 2 for p in x_pos], with_scaling, width, label='With Scaling', color='seagreen')

ax.set_ylabel('Accuracy')
ax.set_title('Breast Cancer Accuracy: With vs Without Scaling')
ax.set_xticks(x_pos)
ax.set_xticklabels(models)
ax.set_ylim(0.85, 1.01)
ax.legend()
ax.grid(axis='y', alpha=0.3)

for bar in bars1 + bars2:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f'{h:.2f}', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('model_accuracy_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

# ------------------------------------------------------------------
# Step 6 (Bonus Challenge): RobustScaler on data with outliers
# ------------------------------------------------------------------
df_outliers = pd.DataFrame({
    'income': [30000, 35000, 40000, 45000, 50000, 500000]
})

df_outliers['StandardScaler'] = StandardScaler().fit_transform(df_outliers[['income']])
df_outliers['MinMaxScaler'] = MinMaxScaler().fit_transform(df_outliers[['income']])
df_outliers['RobustScaler'] = RobustScaler().fit_transform(df_outliers[['income']])

print("\nStep 6 (Bonus) - Comparison on Data with Outlier (500,000):")
print(df_outliers.round(3))
print(
    "\nOutlier Comparison Note:\n"
    "- StandardScaler uses mean & std, so the 500k outlier squashes normal incomes into [-0.505, -0.389].\n"
    "- MinMaxScaler uses min & max, so the 500k outlier squashes normal incomes into [0.000, 0.043].\n"
    "- RobustScaler uses median & IQR, ignoring the outlier so normal incomes stay cleanly spread [-1.0, +0.6]."
)

# Visualization 3: Outlier effect on normal incomes across scalers
normal_rows = df_outliers.iloc[:5]  # First 5 normal incomes (30k to 50k)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

# Left: Raw income showing the extreme outlier
colors = ['steelblue'] * 5 + ['crimson']
axes[0].bar(range(len(df_outliers)), df_outliers['income'], color=colors)
axes[0].set_title('Raw Income (With 500k Outlier)')
axes[0].set_xlabel('Sample Index')
axes[0].set_ylabel('Income')
axes[0].set_xticks(range(len(df_outliers)))
axes[0].grid(axis='y', alpha=0.3)

# Right: Scaled values of the 5 normal incomes (30k to 50k)
x_norm = range(len(normal_rows))
axes[1].plot(x_norm, normal_rows['StandardScaler'], marker='o', label='StandardScaler', color='darkorange')
axes[1].plot(x_norm, normal_rows['MinMaxScaler'], marker='s', label='MinMaxScaler', color='royalblue')
axes[1].plot(x_norm, normal_rows['RobustScaler'], marker='^', label='RobustScaler', color='seagreen', linewidth=2)
axes[1].axhline(0, color='gray', linestyle='--', linewidth=0.8)
axes[1].set_title('Normal Incomes (30k-50k) After Scaling')
axes[1].set_xlabel('Normal Sample Index (30k to 50k)')
axes[1].set_ylabel('Scaled Value')
axes[1].set_xticks(list(x_norm))
axes[1].set_xticklabels(['30k', '35k', '40k', '45k', '50k'])
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('robust_scaler_outliers.png', dpi=150, bbox_inches='tight')
plt.close()

print("\nSaved visualizations: scaler_comparison.png, model_accuracy_comparison.png, robust_scaler_outliers.png")
