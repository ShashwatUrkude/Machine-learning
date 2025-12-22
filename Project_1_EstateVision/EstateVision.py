import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

def build_pipeline(num_attribs, cat_attribs):
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs)
    ])

    return full_pipeline


# ================= TRAINING =================
housing = pd.read_csv("housing.csv")

housing['income_cat'] = pd.cut(
    housing["median_income"],
    bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
    labels=[1, 2, 3, 4, 5]
)

split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

for train_index, test_index in split.split(housing, housing['income_cat']):
    strat_train_set = housing.loc[train_index]
    strat_test_set = housing.loc[test_index]

# Drop the temporary category feature
strat_train_set = strat_train_set.drop("income_cat", axis=1)
strat_test_set = strat_test_set.drop("income_cat", axis=1)

# Separate labels and features
train_labels = strat_train_set["median_house_value"].copy()
train_features = strat_train_set.drop("median_house_value", axis=1)

test_labels = strat_test_set["median_house_value"].copy()
test_features = strat_test_set.drop("median_house_value", axis=1)

num_attribs = train_features.drop("ocean_proximity", axis=1).columns.tolist()
cat_attribs = ["ocean_proximity"]

pipeline = build_pipeline(num_attribs, cat_attribs)

train_prepared = pipeline.fit_transform(train_features)

model = RandomForestRegressor(random_state=42)
model.fit(train_prepared, train_labels)

# ================= EVALUATION =================
test_prepared = pipeline.transform(test_features)
test_predictions = model.predict(test_prepared)

rmse = np.sqrt(mean_squared_error(test_labels, test_predictions))
print("Test RMSE:", rmse)

# ================= SAVING ARTIFACTS =================
joblib.dump(model, MODEL_FILE)
joblib.dump(pipeline, PIPELINE_FILE)

print("Training complete. Model and pipeline saved.")
