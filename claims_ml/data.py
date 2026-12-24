import pandas as pd
from sklearn.model_selection import train_test_split

from .config import CAT_FEATURES, DATA_PATH, FEATURES, RANDOM_STATE, TARGET, TEST_SIZE


def load_data():
    return pd.read_csv(DATA_PATH)


def make_x(df):
    X = df[FEATURES].copy()
    X[CAT_FEATURES] = X[CAT_FEATURES].astype(str)
    return X


def make_xy(df):
    return make_x(df), df[TARGET].astype(int)


def split(X, y):
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
