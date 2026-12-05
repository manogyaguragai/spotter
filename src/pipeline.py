"""
Freight rate prediction pipeline: clean -> train -> predict -> save.

Run from the repo root:  python -m src.pipeline
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# paths
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# settings
#price per mile limits, set in the empty gaps of the histogram
RPM_LOW, RPM_HIGH = 1.40, 3.75

# Model inputs. City names are left out: they added nothing on the Sep–Oct test (Δ $0.10).
FEATURES = [
    "distance", "weight", "equipment",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "market_index", "quote_signal", "day_of_week",
]
TARGET = "rate_per_mile"  # model learns $/mile; we multiply by distance to get dollars

# Random forest settings chosen by tuning on the Sep–Oct test (MAE $55.17).
MODEL_PARAMS = dict(n_estimators=300, min_samples_leaf=10, max_features=1.0,
                    n_jobs=-1, random_state=42)

#read the provided files
def load_data():
    train = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    validate = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    return train, validate, template


#drop corrupted prices from training
def remove_bad_prices(train):
    train = train.copy()
    train[TARGET] = train["posted_rate"] / train["distance"]
    keep = train[TARGET].between(RPM_LOW, RPM_HIGH)
    print(f"removed {(~keep).sum()} corrupted prices")
    return train[keep].copy()


#same input fixes on both files, fill values from training only
def fix_inputs(train, validate):
    weight_by_equipment = train["weight"].abs().groupby(train["equipment"]).median()

    for df in (train, validate):
        df["weight"] = df["weight"].abs()
        df["weight"] = df["weight"].fillna(df["equipment"].map(weight_by_equipment))
        df["market_index"] = df["market_index"].fillna(df.groupby("date")["market_index"].transform("mean"))
        df["day_of_week"] = df["date"].dt.dayofweek

    return train, validate

#one-hot encode equipment, match training columns if given
def make_features(df, columns=None):
    X = pd.get_dummies(df[FEATURES], columns=["equipment"])
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0)
    return X


#train random forest on price per mile
def train_model(train):
    X = make_features(train)
    model = RandomForestRegressor(**MODEL_PARAMS)
    model.fit(X, train[TARGET])
    return model, X.columns


#predict dollar price: $/mile times distance
def predict(model, columns, df):
    return model.predict(make_features(df, columns)) * df["distance"].to_numpy()


#fill the template in its original order and save
def save_submission(template, validate, preds):
    out = template[["load_id"]].merge(
        validate[["load_id"]].assign(predicted_rate=np.round(preds, 2)), on="load_id", how="left"
    )
    out.to_csv(ROOT / "validation_predictions.csv", index=False)
    print(f"saved {len(out)} predictions")


#predict the fixed December lane, filling inputs the file doesn't have
def save_december(model, columns, train_raw, validate):
    path = DATA / "december_chart_inputs.csv"
    december = pd.read_csv(path, parse_dates=["date"])
    dec = december.copy()

    #typical coordinates for these two cities in training
    dec["pickup_lat"] = train_raw.loc[train_raw["pickup"] == "Lexington", "pickup_lat"].median()
    dec["pickup_lon"] = train_raw.loc[train_raw["pickup"] == "Lexington", "pickup_lon"].median()
    dec["delivery_lat"] = train_raw.loc[train_raw["delivery"] == "Fort Wayne", "delivery_lat"].median()
    dec["delivery_lon"] = train_raw.loc[train_raw["delivery"] == "Fort Wayne", "delivery_lon"].median()

    #market signals: that day's average across December loads in validation
    daily_signals = validate.groupby("date")[["market_index", "quote_signal"]].mean()
    dec = dec.join(daily_signals, on="date")
    dec["day_of_week"] = dec["date"].dt.dayofweek

    december["predicted_rate"] = np.round(predict(model, columns, dec), 2)
    december["date"] = december["date"].dt.strftime("%Y-%m-%d")
    december.to_csv(path, index=False)
    print("saved december chart predictions")


def main():
    train_raw, validate, template = load_data()
    train = remove_bad_prices(train_raw)
    train, validate = fix_inputs(train, validate)

    model, columns = train_model(train)
    save_submission(template, validate, predict(model, columns, validate))
    save_december(model, columns, train_raw, validate)


if __name__ == "__main__":
    main()