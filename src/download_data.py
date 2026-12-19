"""Download the credit-card fraud dataset from OpenML (no account needed).

Source: OpenML dataset 1597 ("creditcard"), the anonymised European
credit-card transactions collected by Worldline / ULB Machine Learning
Group (September 2013) -- the same underlying data as the well-known
Kaggle "Credit Card Fraud Detection" set, but fetched from OpenML so no
Kaggle authentication is required. OpenML lists the licence as
"Public". Data are cached under ``data/`` and are NOT committed to
this repository (see .gitignore).
"""
from pathlib import Path

from sklearn.datasets import fetch_openml

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_HOME = REPO_ROOT / "data" / "openml_cache"
OPENML_DATA_ID = 1597


def load_dataset():
    """Return (X, y, description) with y as int 0/1 (1 = fraud)."""
    bunch = fetch_openml(
        data_id=OPENML_DATA_ID, as_frame=True, data_home=str(DATA_HOME)
    )
    X = bunch.data.copy()
    # OpenML may return numeric columns as strings depending on parser.
    for col in X.columns:
        X[col] = X[col].astype(float)
    y = bunch.target.astype(int)
    y.name = "Class"
    return X, y, bunch.DESCR


if __name__ == "__main__":
    X, y, descr = load_dataset()
    print(f"Downloaded OpenML data_id={OPENML_DATA_ID} to {DATA_HOME}")
    print(f"Shape: {X.shape}; fraud cases: {int(y.sum())} "
          f"({y.mean():.4%} of transactions)")
    print("\n--- OpenML description (first 1500 chars) ---")
    print((descr or "")[:1500])
