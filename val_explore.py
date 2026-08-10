import pandas as pd

df = pd.read_csv("train-test.csv")
val_df = pd.read_csv("validation.csv")

train_pickup_cities = set(df["pickup"].unique())
val_pickup_cities = set(val_df["pickup"].unique())

new_cities = val_pickup_cities - train_pickup_cities
print("\nCities in validation.csv but NOT in train-test.csv:", new_cities)
print("Count:", len(new_cities))

df["date"] = pd.to_datetime(df["date"])

split_date = "2025-09-01"

train_df = df[df["date"] < split_date]
test_df = df[df["date"] >= split_date]

print("\nTraining rows:", len(train_df), "from", train_df["date"].min(), "to", train_df["date"].max())
print("Testing rows:", len(test_df), "from", test_df["date"].min(), "to", test_df["date"].max())

# convert equipment type into numeric columns (one-hot encoding)
train_df = pd.get_dummies(train_df, columns=["equipment"])
test_df = pd.get_dummies(test_df, columns=["equipment"])

print("\nNew columns after encoding equipment:")
print(train_df.columns.tolist())

feature_cols = [
    "distance",
    "pickup_lat", "pickup_lon",
    "delivery_lat", "delivery_lon",
    "weight",
    "market_index",
    "quote_signal",
    "equipment_Dry Van", "equipment_Flatbed", "equipment_Reefer",
]

X_train = train_df[feature_cols].copy()
y_train = train_df["posted_rate"]

X_test = test_df[feature_cols].copy()
y_test = test_df["posted_rate"]

print("\nX_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

# fill missing values with the median (a safe, simple choice)
weight_median = X_train["weight"].median()
market_index_median = X_train["market_index"].median()

X_train["weight"] = X_train["weight"].fillna(weight_median)
X_train["market_index"] = X_train["market_index"].fillna(market_index_median)

X_test["weight"] = X_test["weight"].fillna(weight_median)
X_test["market_index"] = X_test["market_index"].fillna(market_index_median)

print("\nRemaining missing values in X_train:")
print(X_train.isna().sum())

from sklearn.ensemble import HistGradientBoostingRegressor

model = HistGradientBoostingRegressor(random_state=42)
model.fit(X_train, y_train)

print("\nModel trained!")

from sklearn.metrics import mean_absolute_error

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
print("\nMean Absolute Error (MAE): $", round(mae, 2))

# compare a few actual vs predicted prices
comparison = pd.DataFrame({
    "actual": y_test.values[:10],
    "predicted": predictions[:10].round(2)
})
print("\nSample comparison:")
print(comparison)

# baseline: just guess using average rate-per-mile x distance (no fancy features)
avg_rate_per_mile = (train_df["posted_rate"] / train_df["distance"]).mean()
baseline_predictions = test_df["distance"] * avg_rate_per_mile

baseline_mae = mean_absolute_error(y_test, baseline_predictions)
print("\nBaseline MAE (distance x average rate/mile): $", round(baseline_mae, 2))
print("Your model's MAE: $", round(mae, 2))