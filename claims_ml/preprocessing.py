from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import BIN_FEATURES, CAT_FEATURES, NUM_FEATURES


def make_preprocessor():
    return make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM_FEATURES),
        (SimpleImputer(strategy="most_frequent"), BIN_FEATURES),
        (make_pipeline(SimpleImputer(strategy="most_frequent"),
                       OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)),
         CAT_FEATURES),
        verbose_feature_names_out=False,
    )
