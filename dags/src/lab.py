import os
import pickle
import pandas as pd

from typing import List, Optional, Tuple

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from kneed import KneeLocator


# ============================
# CONFIG — EDIT FOR NEW DATASET
# ============================
CONFIG = {
    "train_csv": os.path.join(os.path.dirname(__file__), "../data/mall_customers.csv"),
    "test_csv": os.path.join(os.path.dirname(__file__), "../data/mall_customers_test.csv"),
    "numeric_cols": ["Age", "Annual Income (k$)", "Spending Score (1-100)"],
    "categorical_cols": ["Gender"],  # gender is categorical
    "scaler": "minmax",
    "k_min": 1,
    "k_max": 10,
    "random_state": 42,
    "model_dir": os.path.join(os.path.dirname(os.path.dirname(__file__)), "model"),
    "model_filename": "kmeans.pkl",
    "transformer_filename": "preprocessor.pkl",
}


# ============================
# UTIL
# ============================
def _make_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
    scaler: str = "standard",
) -> ColumnTransformer:
    if scaler not in {"standard", "minmax"}:
        raise ValueError("scaler must be 'standard' or 'minmax'")

    scaler_obj = StandardScaler() if scaler == "standard" else MinMaxScaler()

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", scaler_obj),
        ]
    )

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    # If no categorical columns, build a transformer with only numeric part
    transformers = []
    if numeric_cols:
        transformers.append(("num", num_pipe, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", cat_pipe, categorical_cols))

    if not transformers:
        raise ValueError("You must specify at least one numeric or categorical column.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


# ============================
# I/O (compatible with your signatures)
# ============================
def load_data() -> bytes:
    """
    Loads data from CONFIG['train_csv'], serializes it, and returns the serialized data.
    Returns:
        bytes: Serialized DataFrame.
    """
    df = pd.read_csv(CONFIG["train_csv"])
    return pickle.dumps(df)


def data_preprocessing(data: bytes) -> bytes:
    """
    Deserializes data, fits a preprocessing transformer (impute/encode/scale),
    transforms the data, saves the transformer, and returns serialized array.
    Args:
        data (bytes): Serialized DataFrame.
    Returns:
        bytes: Serialized numpy array (preprocessed features).
    """
    df: pd.DataFrame = pickle.loads(data)

    preprocessor = _make_preprocessor(
        CONFIG["numeric_cols"], CONFIG["categorical_cols"], CONFIG["scaler"]
    )

    X = preprocessor.fit_transform(df)

    # Save the fitted transformer for use at inference
    _ensure_dir(CONFIG["model_dir"])
    with open(os.path.join(CONFIG["model_dir"], CONFIG["transformer_filename"]), "wb") as f:
        pickle.dump(preprocessor, f)

    return pickle.dumps(X)


def build_save_model(data: bytes, filename: str) -> list:
    """
    Builds KMeans models across k range, selects elbow k, saves the best model,
    and returns SSE list (for k_min..k_max).
    Args:
        data (bytes): Serialized preprocessed array.
        filename (str): Model filename to save (e.g., 'kmeans.pkl').
    Returns:
        list: SSE values for k in [k_min, k_max].
    """
    X = pickle.loads(data)

    kmeans_kwargs = {
        "init": "k-means++",
        "n_init": 10,
        "max_iter": 300,
        "random_state": CONFIG["random_state"],
    }

    sse = []
    ks = list(range(CONFIG["k_min"], CONFIG["k_max"] + 1))

    models = {}
    for k in ks:
        km = KMeans(n_clusters=k, **kmeans_kwargs)
        km.fit(X)
        sse.append(km.inertia_)
        models[k] = km

    # Determine elbow
    kl = KneeLocator(ks, sse, curve="convex", direction="decreasing")
    elbow_k = kl.elbow if kl.elbow is not None else max(ks)  # fallback if no clear elbow

    best_model = models[elbow_k]

    # Save the elbow-optimal model
    _ensure_dir(CONFIG["model_dir"])
    output_path = os.path.join(CONFIG["model_dir"], filename)
    with open(output_path, "wb") as f:
        pickle.dump(best_model, f)

    return sse


def load_model_elbow(filename: str, sse: list):
    """
    Loads saved KMeans model and preprocessing transformer,
    transforms test CSV, and returns first prediction (to match your original API).
    Args:
        filename (str): Saved model filename (e.g., 'kmeans.pkl').
        sse (list): SSE values (unused here except for parity with original signature).
    Returns:
        int: Predicted cluster for the first test row.
    """
    model_path = os.path.join(CONFIG["model_dir"], filename)
    preproc_path = os.path.join(CONFIG["model_dir"], CONFIG["transformer_filename"])

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    if not os.path.exists(preproc_path):
        raise FileNotFoundError(f"Preprocessor not found at {preproc_path}")

    with open(model_path, "rb") as f:
        model: KMeans = pickle.load(f)
    with open(preproc_path, "rb") as f:
        preprocessor: ColumnTransformer = pickle.load(f)

    # Load and transform test data
    test_df = pd.read_csv(CONFIG["test_csv"])
    X_test = preprocessor.transform(test_df)

    preds = model.predict(X_test)
    return preds[0] if len(preds) > 0 else None
