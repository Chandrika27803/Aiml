"""
Automatic AI/ML demo for analyzing a CSV file.

 

What it does:
1. Asks only for CSV file path.
2. Automatically:
   - Cleans missing values (drops rows with NaNs).
   - Picks the LAST column as target (y).
   - Uses all numeric columns (except target) as features (X).
   - Chooses:
       * DecisionTreeClassifier if target looks categorical
       * DecisionTreeRegressor if target looks numeric/continuous
   - Trains, tests, and prints performance.
"""

 

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import accuracy_score, mean_squared_error

 

# 1. Ask user for CSV path (only input needed)
csv_path = input("Enter the path to your CSV file: ").strip()

 

# 2. Load CSV
try:
    df = pd.read_csv(csv_path)
except Exception as e:
    print("Error reading CSV:", e)
    raise SystemExit

 

print("\n CSV loaded successfully!")
print(f"Shape of data: {df.shape[0]} rows, {df.shape[1]} columns")

 

print("\nFirst 5 rows:\n")
print(df.head())

 

print("\nColumns:\n")
print(list(df.columns))

 

# 3. Basic cleaning: drop rows with ANY missing values
df = df.dropna()
print(f"\nAfter dropping rows with missing values: {df.shape[0]} rows remain")

 

if df.shape[0] == 0:
    print(" No data left after removing missing values. Please clean your CSV.")
    raise SystemExit

 

# 4. Auto-select target: use LAST column
target_col = df.columns[-1]
print(f"\n Auto-selected TARGET column: '{target_col}'")

 

y = df[target_col]
X = df.drop(columns=[target_col])

 

# 5. Keep only numeric feature columns
X = X.select_dtypes(include=["int64", "float64"])

 

if X.empty:
    print("\n No numeric feature columns found to train on.")
    print("Hint: Add some numeric columns (e.g., counts, amounts, measurements).")
    raise SystemExit

 

print("\nUsing these feature columns:\n", list(X.columns))

 

# 6. Decide: classification or regression?
#    Simple rule:
#    - If target is non-numeric OR has few unique values -> classification
#    - Else -> regression
is_classification = (y.dtype == "O") or (y.nunique() <= 20)

 

problem_type = "classification" if is_classification else "regression"
print(f"\nProblem type detected: {problem_type}")

 

# 7. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

 

# 8. Create, train, and evaluate model
if is_classification:
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

 

    acc = accuracy_score(y_test, y_pred)
    print("\n🔍 Sample predictions vs actual (first 10):")
    print("Predictions:", list(y_pred[:10]))
    print("Actual     :", list(y_test[:10].values))
    print(f"\nAccuracy: {acc * 100:.2f}%")

 

else:
    model = DecisionTreeRegressor(random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

 

    mse = mean_squared_error(y_test, y_pred)
    print("\n🔍 Sample predictions vs actual (first 10):")
    print("Predictions:", [round(v, 2) for v in y_pred[:10]])
    print("Actual     :", list(y_test[:10].values))
    print(f"\n Mean Squared Error: {mse:.2f}")
 

