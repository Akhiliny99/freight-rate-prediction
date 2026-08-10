import pandas as pd

# load the data
df = pd.read_csv("train-test.csv")

# how big is it?
print("Shape (rows, columns):", df.shape)

# what columns do we have?
print("\nColumn names:")
print(df.columns.tolist())

# peek at the first few rows
print("\nFirst 5 rows:")
print(df.head())

# check for missing values in each column
print("\nMissing values per column:")
print(df.isna().sum())

# check basic stats — helps spot weird values (negatives where there shouldn't be any, etc.)
print("\nSummary statistics:")
print(df.describe())

# how many rows have a negative weight?
negative_weight_count = (df["weight"] < 0).sum()
print("\nRows with negative weight:", negative_weight_count)

# look at a few of them
print("\nSample negative weight rows:")
print(df[df["weight"] < 0][["load_id", "weight"]].head())

# fix negative weights by taking the absolute value
df["weight"] = df["weight"].abs()

# confirm the fix worked
print("\nRows with negative weight after fix:", (df["weight"] < 0).sum())
print("New min weight:", df["weight"].min())

# check for duplicate load_ids
print("\nDuplicate load_id count:", df["load_id"].duplicated().sum())

# check what equipment types exist
print("\nEquipment types:")
print(df["equipment"].value_counts())

# check the date range
print("\nDate range:", df["date"].min(), "to", df["date"].max())

# check correlation between numeric columns and posted_rate
numeric_cols = ["distance", "weight", "market_index", "quote_signal", "posted_rate"]
print("\nCorrelation with posted_rate:")
print(df[numeric_cols].corr()["posted_rate"])

# calculate rate per mile
df["rate_per_mile"] = df["posted_rate"] / df["distance"]

print("\nAverage rate per mile by equipment type:")
print(df.groupby("equipment")["rate_per_mile"].mean())