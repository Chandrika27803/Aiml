import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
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

print("\nCSV loaded successfully!")
print(f"Shape of data: {df.shape[0]} rows, {df.shape[1]} columns")

print("\nFirst 5 rows:\n")
print(df.head())

print("\nColumns:\n")
print(list(df.columns))

# 3. Basic cleaning: drop rows with ANY missing values
df = df.dropna()
print(f"\nAfter dropping rows with missing values: {df.shape[0]} rows remain")

if df.shape[0] == 0:
    print("No data left after removing missing values. Please clean your CSV.")
    raise SystemExit

def analyze_columns(df: pd.DataFrame):
    """
    Classify columns into numeric, categorical, and datetime.
    """
    numeric_cols = []
    categorical_cols = []
    datetime_cols = []
    for col in df.columns:
        series = df[col]
        # Try to detect datetime
        if pd.api.types.is_datetime64_any_dtype(series):
            datetime_cols.append(col)
        else:
            # Try to parse as datetime if object-like
            if series.dtype == "object":
                try:
                    parsed = pd.to_datetime(series, errors="raise")
                    datetime_cols.append(col)
                    df[col] = parsed
                    continue
                except Exception:
                    pass
        # Now detect numeric vs categorical
        if pd.api.types.is_numeric_dtype(series):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)
    return numeric_cols, categorical_cols, datetime_cols


# 4. Auto-select target: use LAST column
target_col = df.columns[-1]
print(f"\nAuto-selected TARGET column: '{target_col}'")

y = df[target_col]
X = df.drop(columns=[target_col])

# 5. Keep only numeric feature columns
X = X.select_dtypes(include=["int64", "float64"])

if X.empty:
    print("\nNo numeric feature columns found to train on.")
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
    print(f"\nMean Squared Error: {mse:.2f}")


def plot_2d_suggestions(numeric_cols, categorical_cols, datetime_cols):
    if not numeric_cols:
        print("No numeric columns found → very limited plotting options.")
        return

    # 1. Single numeric vs index / time
    for col in numeric_cols:
        # Line plot: Numeric vs index
        plt.figure(figsize=(8, 6))
        plt.plot(df.index, df[col], label=f"{col} vs index")
        plt.title(f"Line plot: {col} vs Index")
        plt.xlabel("Index")
        plt.ylabel(col)
        plt.legend()
        plt.show()

        # Histogram: Distribution of numeric column
        plt.figure(figsize=(8, 6))
        sns.histplot(df[col], kde=True)
        plt.title(f"Histogram: Distribution of {col}")
        plt.xlabel(col)
        plt.ylabel("Frequency")
        plt.show()

        # Box plot: Distribution of numeric column
        plt.figure(figsize=(8, 6))
        sns.boxplot(x=df[col])
        plt.title(f"Box plot: Distribution of {col}")
        plt.show()

    # 2. Numeric vs numeric (scatter, line)
    if len(numeric_cols) >= 2:
        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                x = numeric_cols[i]
                y = numeric_cols[j]
                
                # Scatter plot: Numeric vs numeric
                plt.figure(figsize=(8, 6))
                sns.scatterplot(data=df, x=x, y=y)
                plt.title(f"Scatter plot: {x} vs {y}")
                plt.xlabel(x)
                plt.ylabel(y)
                plt.show()

                # Line plot: Numeric vs numeric
                plt.figure(figsize=(8, 6))
                plt.plot(df[y], df[x])
                plt.title(f"Line plot: {y} vs {x}")
                plt.xlabel(y)
                plt.ylabel(x)
                plt.show()

    # 3. Categorical vs numeric (bar, box)
    if categorical_cols:
        for cat in categorical_cols:
            for num in numeric_cols:
                # Bar plot: Categorical vs numeric (mean)
                plt.figure(figsize=(8, 6))
                sns.barplot(x=cat, y=num, data=df)
                plt.title(f"Bar plot: {num} vs {cat}")
                plt.xlabel(cat)
                plt.ylabel(num)
                plt.show()

                # Box plot: Categorical vs numeric
                plt.figure(figsize=(8, 6))
                sns.boxplot(x=cat, y=num, data=df)
                plt.title(f"Box plot: {num} vs {cat}")
                plt.show()

    # 4. Time series (datetime vs numeric)
    if datetime_cols:
        for dt in datetime_cols:
            for num in numeric_cols:
                # Line plot: Datetime vs numeric
                plt.figure(figsize=(8, 6))
                sns.lineplot(data=df, x=dt, y=num)
                plt.title(f"Line plot: {num} vs {dt}")
                plt.xlabel(dt)
                plt.ylabel(num)
                plt.show()
                
                # Scatter plot: Datetime vs numeric
                plt.figure(figsize=(8, 6))
                sns.scatterplot(data=df, x=dt, y=num)
                plt.title(f"Scatter plot: {num} vs {dt}")
                plt.xlabel(dt)
                plt.ylabel(num)
                plt.show()

def plot_3d_suggestions(numeric_cols, categorical_cols, datetime_cols):
    if len(numeric_cols) < 3:
        print("Fewer than 3 numeric columns → limited 3D options.")
        return

    # 1. 3D scatter plots (triplets of numeric columns)
    for i in range(len(numeric_cols)):
        for j in range(i + 1, len(numeric_cols)):
            for k in range(j + 1, len(numeric_cols)):
                x = numeric_cols[i]
                y = numeric_cols[j]
                z = numeric_cols[k]

                # 3D scatter plot
                fig = plt.figure(figsize=(8, 6))
                ax = fig.add_subplot(111, projection='3d')
                ax.scatter(df[x], df[y], df[z])
                ax.set_xlabel(x)
                ax.set_ylabel(y)
                ax.set_zlabel(z)
                ax.set_title(f"3D Scatter plot: {x} vs {y} vs {z}")
                plt.show()

    # 2. 3D plots with time as one axis (datetime + 2 numeric)
    if datetime_cols:
        for dt in datetime_cols:
            for i in range(len(numeric_cols)):
                for j in range(i + 1, len(numeric_cols)):
                    x = dt
                    y = numeric_cols[i]
                    z = numeric_cols[j]

                    # 3D line plot
                    fig = plt.figure(figsize=(8, 6))
                    ax = fig.add_subplot(111, projection='3d')
                    ax.plot(df[x], df[y], df[z])
                    ax.set_xlabel(x)
                    ax.set_ylabel(y)
                    ax.set_zlabel(z)
                    ax.set_title(f"3D plot with time: {x} (time) vs {y} vs {z}")
                    plt.show()


def main():
    print(f"\nColumns: {list(df.columns)}")
    numeric_cols, categorical_cols, datetime_cols = analyze_columns(df)
    print("\nDetected column types:")
    print(f"  Numeric     : {numeric_cols}")
    print(f"  Categorical : {categorical_cols}")
    print(f"  Datetime    : {datetime_cols}")
    
    # Call the functions that plot graph suggestions
    plot_2d_suggestions(numeric_cols, categorical_cols, datetime_cols)
    plot_3d_suggestions(numeric_cols, categorical_cols, datetime_cols)


if __name__ == "__main__":
    main()

