from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .features import (CATEGORICAL_FEATURES, CITY_ZONES, NUMERIC_FEATURES,
                       VEHICLES, WEATHERS, engineer)


def build_pipeline() -> Pipeline:
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical = OneHotEncoder(
        categories=[CITY_ZONES, VEHICLES, WEATHERS], handle_unknown="ignore"
    )
    preprocess = ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("features", FunctionTransformer(engineer)),
        ("preprocess", preprocess),
        ("model", HuberRegressor(max_iter=2000)),
    ])
