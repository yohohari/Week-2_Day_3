"""
Task 1: Imputing and Encoding
Demonstrates SimpleImputer, KNNImputer, OneHotEncoder, OrdinalEncoder, and LabelEncoder
using pandas and scikit-learn, printing the DataFrame after every step.
"""

import pandas as pd
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, LabelEncoder

# ------------------------------------------------------------------
# Step 1: Create the DataFrame with missing values
# ------------------------------------------------------------------
df = pd.DataFrame({
    'age': [25, None, 40, 35, None],
    'income': [30000, 45000, None, 80000, 52000],
    'city': ['Chennai', 'Mumbai', None, 'Chennai', 'Delhi'],
    'size': ['S', 'L', 'M', 'S', 'L']
})

print("Step 1 - Original DataFrame with missing values:")
print(df)

# Keep an untouched copy of the original DataFrame for KNNImputer comparison
df_original = df.copy()

# ------------------------------------------------------------------
# Step 2a: Fill missing values using SimpleImputer
# - age (and income) with strategy='median'
# - city with strategy='most_frequent'
# ------------------------------------------------------------------
age_imputer = SimpleImputer(strategy='median')
df[['age']] = age_imputer.fit_transform(df[['age']])

print("\nStep 2a - After filling 'age' with SimpleImputer(strategy='median'):")
print(df)

income_imputer = SimpleImputer(strategy='median')
df[['income']] = income_imputer.fit_transform(df[['income']])

print("\nStep 2b - After filling 'income' with SimpleImputer(strategy='median'):")
print(df)

city_imputer = SimpleImputer(strategy='most_frequent')
df[['city']] = city_imputer.fit_transform(df[['city']])

print("\nStep 2c - After filling 'city' with SimpleImputer(strategy='most_frequent'):")
print(df)

# ------------------------------------------------------------------
# Step 2d: Try KNNImputer on numeric columns and compare with SimpleImputer
# ------------------------------------------------------------------
knn_imputer = KNNImputer(n_neighbors=2)
df_knn = df_original.copy()
df_knn[['age', 'income']] = knn_imputer.fit_transform(df_knn[['age', 'income']])

print("\nStep 2d - Numeric columns filled with KNNImputer(n_neighbors=2):")
print(df_knn)

comparison = pd.DataFrame({
    'age_orig': df_original['age'],
    'age_median': df['age'],
    'age_knn': df_knn['age'],
    'inc_orig': df_original['income'],
    'inc_median': df['income'],
    'inc_knn': df_knn['income']
})

print("\nComparison - SimpleImputer (median) vs KNNImputer:")
print(comparison)
print(
    "\nComparison Note:\n"
    "- SimpleImputer(strategy='median') fills every missing value in a column with "
    "the same column median (age -> 35.0, income -> 48500.0).\n"
    "- KNNImputer looks at the nearest neighbor rows in the other numeric column "
    "(age -> 30.0 for rows 1 & 4, income -> 55000.0 for row 2), preserving relationships across columns."
)

# ------------------------------------------------------------------
# Step 3a: Encode 'city' with OneHotEncoder
# ------------------------------------------------------------------
ohe = OneHotEncoder(sparse_output=False)
city_encoded = ohe.fit_transform(df[['city']])
city_df = pd.DataFrame(city_encoded, columns=ohe.get_feature_names_out(['city']))

df = pd.concat([df.drop(columns=['city']), city_df], axis=1)

print("\nStep 3a - After OneHotEncoder on 'city':")
print(df)

# ------------------------------------------------------------------
# Step 3b: Encode 'size' (S, M, L) with OrdinalEncoder using the right order
# ------------------------------------------------------------------
ordinal_encoder = OrdinalEncoder(categories=[['S', 'M', 'L']])
df[['size']] = ordinal_encoder.fit_transform(df[['size']])

print("\nStep 3b - After OrdinalEncoder on 'size' (S=0, M=1, L=2):")
print(df)

# ------------------------------------------------------------------
# Step 4: Use LabelEncoder on the target column
# (Add a sample target column since the raw table only has input features)
# ------------------------------------------------------------------
df['target'] = ['No', 'Yes', 'No', 'Yes', 'Yes']

print("\nStep 4a - Added sample 'target' column before LabelEncoder:")
print(df)

label_encoder = LabelEncoder()
df['target'] = label_encoder.fit_transform(df['target'])

print("\nStep 4b - After LabelEncoder on 'target':")
print(df)
print("Target label mapping:", dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_).tolist())))

print(
    "\nWhy LabelEncoder should NOT be used for input features:\n"
    "1. It assigns arbitrary numbers (0, 1, 2, ...) in alphabetical order, which tricks "
    "ML models into assuming a fake numeric order or ranking (e.g., Mumbai > Delhi > Chennai).\n"
    "2. It only works on 1D target arrays (y), whereas OneHotEncoder and OrdinalEncoder "
    "are built for 2D feature matrices (X) and let you handle nominal categories or custom orderings properly."
)

# ------------------------------------------------------------------
# Step 5: Print the final encoded DataFrame
# ------------------------------------------------------------------
print("\nStep 5 - Final Encoded DataFrame:")
print(df)
