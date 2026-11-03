"""Dataset loading, cleaning, and the course-mandated splits for Project 5.

Single source of truth for data access: no other module or notebook should
read the raw CSVs directly.

Course datasets
---------------
``data/synergy/Nagtegaal_2019.csv``
    Official course dataset (sciebo-distributed 600-row subset of Nagtegaal_2019;
    116/600 = 19.3% pass title/abstract screening).
``data/full/Nagtegaal_2019.csv``
    Optional full 2,019-row file (brief's reference URL); only for extra analyses
    (e.g., active-learning simulation robustness checks), never for model selection.

Mandated split (course starter ``baseline.ipynb``, requirement R11)
------------------------------------------------------------------
60/20/20 stratified, ``SEED = 42`` (360/120/120 on the 600-row file).
Validation is used for all development and comparisons; the test set is
reserved for the final evaluation only. The split code below mirrors the
starter notebook exactly so the T007 reproduction gate is structurally
guaranteed.

Edge cases (verified, see README.md §C/§I)
------------------------------------------
- 54 records have empty abstracts -> ``text`` is title-only for those.
- 0 duplicate records in the course file (asserted on load).
- No publication-date column -> no chronological splits possible.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42

# --- Paths (relative to the project root) ---------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SYNERGY_CSV = PROJECT_ROOT / "data" / "synergy" / "Nagtegaal_2019.csv"
FULL_CSV = PROJECT_ROOT / "data" / "full" / "Nagtegaal_2019.csv"

# --- Verified SHA-256 checksums (recorded in README.md §I) -----------------
SYNERGY_SHA256 = "9f4b4f6b09ede8a2e3290ba9bef3ec7a606da7d7db487de32b2ba7dfb0697b02"
FULL_SHA256 = "abfbdb973aa125f26ce872a5193c931d0690f7fe2e1fb75551de9c0acecd200f"

# --- Column names -----------------------------------------------------------
LABEL_COL = "label_abstract_screening"   # target (T/A screening stage, R8)
INCLUDED_COL = "label_included"          # final inclusion (context only)


def sha256_of(path: Path | str) -> str:
    """SHA-256 hex digest of a file (streamed)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataset(
    csv_path: Path | str = SYNERGY_CSV,
    expected_sha256: Optional[str] = SYNERGY_SHA256,
) -> pd.DataFrame:
    """Load the raw dataset CSV and verify file integrity (SHA-256).

    Raises
    ------
    FileNotFoundError, ValueError (checksum mismatch or duplicate record_ids).
    """
    csv_path = Path(csv_path)
    if expected_sha256 is not None:
        actual = sha256_of(csv_path)
        if actual != expected_sha256:
            raise ValueError(
                f"Checksum mismatch for {csv_path}:\n"
                f"  expected {expected_sha256}\n"
                f"  actual   {actual}\n"
                "The dataset file may have been modified. Re-download it "
                "(see README.md §I) or pass expected_sha256=None to override."
            )
    df = pd.read_csv(csv_path)
    if df["record_id"].duplicated().any():
        raise ValueError(f"Duplicate record_ids in {csv_path}; aborting.")
    return df


@dataclass(frozen=True)
class DataSplits:
    """Course-mandated 3-way split. ``test`` is for final evaluation only."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Add model-ready columns to a raw dataset frame.

    - ``text``  = title + ". " + abstract (empty abstracts tolerated -> title-only)
    - ``label`` = ``label_abstract_screening`` cast to int (the T/A target, R8)
    """
    out = df.copy()
    out["text"] = (
        out["title"].fillna("").str.strip()
        + ". "
        + out["abstract"].fillna("").str.strip()
    )
    # Drop the trailing ". " for title-only records (empty abstracts).
    out.loc[out["abstract"].isna() | (out["abstract"].str.strip() == ""), "text"] = (
        out.loc[out["abstract"].isna() | (out["abstract"].str.strip() == ""), "title"]
        .fillna("")
        .str.strip()
    )
    out["label"] = out[LABEL_COL].astype(int)
    return out


def make_splits(df: pd.DataFrame, seed: int = SEED) -> DataSplits:
    """The course-mandated 3-way split (exact protocol of ``baseline.ipynb``).

    60/20/20, stratified on the target label, ``random_state=seed``.
    On the 600-row course file this yields 360/120/120.
    """
    train_df, temp_df = train_test_split(
        df, test_size=0.4, stratify=df["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df["label"], random_state=seed
    )
    return DataSplits(train=train_df, val=val_df, test=test_df)


def load_all(seed: int = SEED) -> tuple[pd.DataFrame, DataSplits]:
    """One-call convenience: load (verified) + prepare + split.

    Returns
    -------
    (full_prepared, splits)
        ``full_prepared`` — all 600 prepared records (for simulation analyses
        only, e.g., T009 active-learning simulation — NOT for model selection).
        ``splits`` — the course-mandated train/val/test split.
    """
    raw = load_dataset(SYNERGY_CSV)
    prepared = prepare(raw)
    return prepared, make_splits(prepared, seed=seed)
