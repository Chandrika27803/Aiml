'''
Try and get this info out of the given data set

possible  correlations, 

and basic stats
'''
#import libraries
#load the dataset
#print first rows
#get all the columns
#find columns with missing values
#drop rows with missing values
#automatically-select target column
#correlate the columns that are targeted
#r = col1.corr(col2)
#print the numeric columns 
#mean, min, max, std,median


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import accuracy_score, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns

file_path = input("enter your csv file:")
#file_path="Bird_strikes.csv"

try:
    df = pd.read_csv(file_path)
except Exception as e:
    print("Error reading CSV:", e)
    raise SystemExit

print(f"rows: {df.shape[0]} columns: {df.shape[1]}")

print(df.head())

print(list(df.columns))


df = df.dropna()
print(f"\n After dropping rows with missing values: {df.shape[0]} rows remaining")

if df.shape[0] == 0:
    print(" \nNo data left after removing missing values. Please clean your CSV.")
    raise SystemExit
    
target_col = df.columns[-1]
print(f"\n Auto-selected TARGET column: '{target_col}'")
 

y = df[target_col]
X = df.drop(columns=[target_col])
 

# 5. Keep only numeric feature columns
X = df.select_dtypes(include=["int64","float64"])

if X.empty:
    print("no numeric values")
else:
    print("Basic statistics:")
    #print(X.describe())
    
    print(f"\nMean: {X.mean()}")
    print(f"\nMedian: {X.median()}")
    print(f"\nStd Deviation: {X.std()}")
    print(f"\nMin: {X.min()}")
    print(f"\nMax: {X.max()}")
    
    
    print("\nNumeric correlation:")
    print(X.corr())
    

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
    
#plots
#histogram for numeric columns(2d)
#boxplot for  numeric columns(2d)
#scatterplot for numeric columns(2d)
#bar graph for categorical col
#line plot -numerical

#scatter plot - numeric(3d)
#line plot - numeric(3d)
#take graph in list and print it in loop

def analyze_columns(df):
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
    

def print_2d_suggestions(numeric_cols, categorical_cols, datetime_cols):
    print("\n=== Possible 2D Graphs ===")


    if not numeric_cols:
        print("No numeric columns found → very limited plotting options.")
        return 

    # 1. Single numeric vs index / time
    print("\n1) Single numeric column plots:")
    for col in numeric_cols:
        print(f"   - Line plot: {col} vs row index")
        print(f"   - Histogram: distribution of {col}")
        print(f"   - Box plot: distribution of {col}") 

    # 2. Numeric vs numeric (scatter, line)
    if len(numeric_cols) >= 2:
        print("\n2) Numeric vs numeric plots (pairs of numeric columns):")
        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                x = numeric_cols[i]
                y = numeric_cols[j]
                print(f"   - Scatter plot: {x} vs {y}")
                print(f"   - Line plot: {y} vs {x}")

    # 3. Categorical vs numeric (bar, box)
    if categorical_cols:
        print("\n3) Categorical vs numeric plots:")
        for cat in categorical_cols:
            for num in numeric_cols:
                print(f"   - Bar plot: average {num} per {cat}")
                print(f"   - Box plot: {num} grouped by {cat}")


    # 4. Time series (datetime vs numeric)
    if datetime_cols:
        print("\n4) Time series plots (datetime vs numeric):")
        for dt in datetime_cols:
            for num in numeric_cols:
                print(f"   - Line plot: {num} vs {dt}")
                print(f"   - Scatter plot: {num} vs {dt}")
                
                
def print_3d_suggestions(numeric_cols, categorical_cols, datetime_cols):
    print("\n=== Possible 3D Graphs ===")

    if len(numeric_cols) < 3:
        print("Fewer than 3 numeric columns → limited 3D options.")
    else:
        print("\n1) 3D scatter plots (triplets of numeric columns):")
        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                for k in range(j + 1, len(numeric_cols)):
                    x = numeric_cols[i]
                    y = numeric_cols[j]
                    z = numeric_cols[k]
                    print(f"   - 3D scatter: {x} vs {y} vs {z}")

 

    # Optional: 3D with time as one axis, if datetime present
    if datetime_cols and len(numeric_cols) >= 2:
        print("\n2) 3D plots with time axis (datetime + 2 numeric):")
        for dt in datetime_cols:
            for i in range(len(numeric_cols)):
                for j in range(i + 1, len(numeric_cols)):
                    x = dt
                    y = numeric_cols[i]
                    z = numeric_cols[j]
                    print(f"   - 3D line/scatter: {x} (time) vs {y} vs {z}")
                    

def plot_2d(numeric_cols, categorical_cols, datetime_cols):
    #specs
    print("2D Graphs-->")
    
    if not numeric_cols:
        print("no numeric columns present")
        return
        
    for col in numeric_cols:
        print("line plot")
        plt.figure(figsize=(10,5))
        plt.plot(df.index,df[col])
        plt.title(f"{col} vs row index")
        plt.xlabel("row index")
        plt.ylabel(col)
        plt.tight_layout()
        plt.show()
        
        if df[col].dtypes!="bool":
            
            plt.figure()
            plt.hist(df[col].dropna(),bins=20)
            plt.title(f"Histogram of {col} ")
            plt.xlabel(col)
            plt.ylabel("frequency")
            plt.tight_layout()
            plt.show()
            
            plt.figure()
            plt.boxplot(df[col].dropna(),vert="True")
            plt.title(f"Boxplot of {col} ")
            plt.xlabel(col)
            plt.ylabel("frequency")
            plt.tight_layout()
            plt.show()


    for i in range(len(numeric_cols)):
        for j in range(i+1,len(numeric_cols)):
            x=numeric_cols[i]
            y=numeric_cols[j]
            
            plt.figure()
            plt.scatter(df[x].dropna(),df[y].dropna())
            plt.title(f"scatterplot {x} vs {y}")
            plt.xlabel(x)
            plt.ylabel(y)
            plt.tight_layout()
            plt.show()
        
            plt.figure()
            plt.plot(df[x].dropna(),df[y].dropna(),label=f"{y} vs {x}")
            plt.title(f"lineplot {x} vs {y}")
            plt.xlabel(x)
            plt.ylabel(y)
            plt.legend()
            plt.tight_layout()
            plt.show()
            
#if we change the numeric_cols to catgorical_cols in 1st for loop we can get the 2d graph for categorical av numerical cols. 
#for 3d graph we have to take 3 for loop for x,y and z axis

    for i in range(len(categorical_cols)):
        for j in range(i+1,len(numeric_cols)):
            data=df.groupby(categorical_cols[i])[numeric_cols[j]].mean().reset_index(name="freq")
            
            plt.figure()
            plt.bar(data[categorical_cols[i]].dropna(),data.freq.dropna(),label=f"{y} vs {x}")
            plt.title(f"barplot {categorical_cols[i]} vs {numeric_cols[j]}")
            plt.xlabel(categorical_cols[i])
            plt.ylabel("Frequency")
            plt.legend()
            plt.tight_layout()
            plt.show()
            
            
            
def plot_3d(df:pd.DataFrame,numeric_cols, categorical_cols, datetime_cols):
    if len(numeric_cols)<3:
        return 
    
    for i in range(len(numeric_cols)):
        for j in range(i+1,len(numeric_cols)):
            for k in range(j+1,len(numeric_cols)):
                x=numeric_cols[i]
                y=numeric_cols[j]
                z=numeric_cols[k]
                
                fig=plt.figure()
                ax=fig.add_subplot(111,projection='3d')
                ax.scatter(df[x],df[y],df[z])
                ax.set_xlabel(x)
                ax.set_ylabel(y)
                ax.set_zlabel(z)
                ax.set_title(f"3D scatter:{x} vs {y} vs {z}")
                plt.show()
                
    print(datetime_cols)     
    if datetime_cols and len(numeric_cols)>=2:
        #datetime_cols=pd.to_datetime["datetime_cols"]
        
        
        
        for dt in range(len(datetime_cols)):
            for i in range(len(numeric_cols)):
                for j in range(i+1,len(numeric_cols)):
                    #dummy=df.groupby(datetime_cols[dt])[numeric_cols[i], numeric_cols[j]].sum()
                    
                    l=np.arange(len(df))
                    print(l)
                    print(len(df[datetime_cols[dt]]))
                    
                    step=2000
                    x=datetime_cols[dt]
                    y=numeric_cols[i]
                    z=numeric_cols[j]
                    
                    fig=plt.figure()
                    ax=fig.add_subplot(111,projection='3d')
                    ax.scatter(l,df[y],df[z])
                    ax.set_xlabel(x)
                    ax.set_ylabel(y)
                    ax.set_zlabel(z)
                    ax.set_title(f"3D scatter:{x}  (time) vs {y} vs {z}")
                    ax.set_xticks(l[::step],df[datetime_cols[dt]][::step], rotation=90)
                    #ax.set_xticklabels=(df[datetime_cols[dt]][::step])
                    plt.show()
                    
                    
                    
                
    


                    
def main():
    
    numeric_cols, categorical_cols, datetime_cols = analyze_columns(df)
    print("\nDetected column types:")
    print(f"  Numeric     : {numeric_cols}")
    print(f"  Categorical : {categorical_cols}")
    print(f"  Datetime    : {datetime_cols}")

 
    
    print_2d_suggestions(numeric_cols, categorical_cols, datetime_cols)
    print_3d_suggestions(numeric_cols, categorical_cols, datetime_cols)
    plot_2d(numeric_cols, categorical_cols, datetime_cols)
    plot_3d(df,numeric_cols, categorical_cols, datetime_cols)
    
    
if __name__ == "__main__":
    main()
