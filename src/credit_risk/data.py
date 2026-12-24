"""Download, clean and split the Polish Companies Bankruptcy dataset.

Run `python -m credit_risk.data` to download the data and write data/splits.json,
which holds the row counts and a hash of each split.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import train_test_split

URL = "https://archive.ics.uci.edu/static/public/365/polish+companies+bankruptcy+data.zip"
SHA256 = "17377929aa0b204bbf957e56462cf827c19fe4e2ce89f27dfbc77f9ea2bb16c9"
RAW_ZIP = Path("data/raw/polish_bankruptcy.zip")
SPLITS_FILE = Path("data/splits.json")

# Financials from year 3 of the study; the label is bankruptcy within the following 3 years.
# One file only: the same firm can appear in several files and there is no firm ID to group on.
ARFF_NAME = "3year.arff"
TARGET = "class"
SEED = 42

# Two rows with this many identical non-zero ratios (of 64) are copies of one statement.
# Unrelated firms rarely share more than 5 by chance; see docs/INCIDENTS.md.
MIN_SHARED_VALUES = 16


def download(path: Path = RAW_ZIP, url: str = URL, sha256: str = SHA256) -> Path:
    """Fetch the file if it is missing, and always check it is the exact one we built on."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        response = httpx.get(url, follow_redirects=True, timeout=120)
        response.raise_for_status()
        content = response.content
    else:
        content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != sha256:
        raise ValueError(f"{path} has unexpected SHA-256 {digest}; the dataset changed or the file is corrupt")
    if not path.exists():
        path.write_bytes(content)
    return path


def read_arff(zip_path: Path, name: str = ARFF_NAME) -> pd.DataFrame:
    """Read one numeric ARFF file from the zip. Missing values ('?') become NaN."""
    with zipfile.ZipFile(zip_path) as archive:
        lines = archive.read(name).decode("utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().lower() == "@data")
    columns = [line.split()[1] for line in lines[:start] if line.lower().startswith("@attribute")]
    body = "\n".join(lines[start + 1 :])
    return pd.read_csv(io.StringIO(body), names=columns, na_values="?", skipinitialspace=True)


# Attr27 (operating profit / financial expenses): whether it is blank predicts bankruptcy so strongly that it
# carried the model, and the column contradicts Attr11 and Attr18 in a third of rows. See `credit_risk.missing_audit` and docs/INCIDENTS.md.
LEAKY_COLUMNS = ["Attr27"]


def statement_groups(X: pd.DataFrame, min_shared: int = MIN_SHARED_VALUES) -> np.ndarray:
    """Label rows so that near-copies of the same financial statement get the same group number."""
    n = len(X)
    one_hot = []
    for column in X:
        # Zeros and NaN are common for unrelated firms, so they do not count as a match.
        codes, values = pd.factorize(X[column].where(X[column] != 0))
        rows = np.flatnonzero(codes >= 0)
        one_hot.append(csr_matrix((np.ones(len(rows), "int32"), (rows, codes[rows])), shape=(n, len(values))))
    matrix = hstack(one_hot).tocsr()
    shared = matrix @ matrix.T  # shared[i, j] = number of identical values in rows i and j
    return connected_components(shared >= min_shared, directed=False)[1]


def clean(df: pd.DataFrame, drop_leaky: bool = True) -> pd.DataFrame:
    """Keep one row per financial statement. Missing values stay NaN: imputation is fitted inside training folds.

    When copies disagree on the label, the bankrupt row is kept, because that firm did fail.
    """
    df = df.drop_duplicates().astype({TARGET: int}).reset_index(drop=True)
    groups = pd.Series(statement_groups(df.drop(columns=TARGET)))
    keep = df[TARGET].groupby(groups).idxmax()
    df = df.loc[sorted(keep)].reset_index(drop=True)
    return df.drop(columns=LEAKY_COLUMNS, errors="ignore") if drop_leaky else df


def split(df: pd.DataFrame, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Stratified, shuffled 60/20/20 split. Shuffling matters: the raw file is sorted by class."""
    train, rest = train_test_split(df, test_size=0.4, stratify=df[TARGET], random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest[TARGET], random_state=seed)
    # Fresh indices, so the original (class-sorted) row position cannot leak downstream.
    return {name: part.reset_index(drop=True) for name, part in [("train", train), ("val", val), ("test", test)]}


def frame_hash(df: pd.DataFrame) -> str:
    """Content hash of a split, stored with every run so a result can be traced to its data."""
    header = ",".join(df.columns).encode()
    return hashlib.sha256(header + df.to_numpy(dtype="float64").tobytes()).hexdigest()


def load_splits() -> dict[str, pd.DataFrame]:
    return split(clean(read_arff(download())))


def xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df.drop(columns=TARGET), df[TARGET]


def main() -> None:
    raw = read_arff(download())
    cleaned = clean(raw)
    summary = {"source": ARFF_NAME, "seed": SEED, "raw_rows": len(raw), "clean_rows": len(cleaned), "splits": {}}
    for name, part in split(cleaned).items():
        summary["splits"][name] = {
            "rows": len(part),
            "bankrupt": int(part[TARGET].sum()),
            "sha256": frame_hash(part),
        }
    SPLITS_FILE.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
