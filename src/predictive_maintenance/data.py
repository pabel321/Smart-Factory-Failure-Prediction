from __future__ import annotations

from pathlib import Path
import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .constants import (
    BINARY_TARGET,
    FAILURE_FLAG_COLUMNS,
    FAILURE_TYPE_NAMES,
    FAILURE_TYPE_TARGET,
    RAW_FEATURES,
)

DATASET_URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"


def download_ai4i(destination: str | Path, url: str = DATASET_URL) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = response.read()
    except Exception as exc:
        raise RuntimeError(
            "Could not download the AI4I dataset. Check your internet connection or place "
            f"ai4i2020.csv manually at {destination}."
        ) from exc

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        csv_members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not csv_members:
            raise RuntimeError("The downloaded archive did not contain a CSV file.")
        preferred = next((name for name in csv_members if "ai4i" in name.lower()), csv_members[0])
        with archive.open(preferred) as source, destination.open("wb") as target:
            target.write(source.read())
    return destination


def derive_failure_type(frame: pd.DataFrame) -> pd.Series:
    missing = [column for column in FAILURE_FLAG_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Cannot derive failure type; missing flag columns: {missing}")

    flags = frame[FAILURE_FLAG_COLUMNS].fillna(0).astype(int)
    active_counts = flags.sum(axis=1)
    labels = np.full(len(frame), "No Failure", dtype=object)
    if BINARY_TARGET in frame.columns:
        unspecified = (active_counts == 0) & (frame[BINARY_TARGET].fillna(0).astype(int) == 1)
        labels[unspecified] = "Unspecified Failure"
    for flag, name in FAILURE_TYPE_NAMES.items():
        labels[(flags[flag] == 1) & (active_counts == 1)] = name
    labels[active_counts > 1] = "Multiple Failure"
    return pd.Series(labels, index=frame.index, name=FAILURE_TYPE_TARGET)


def load_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python scripts/download_data.py` first."
        )
    frame = pd.read_csv(path)
    required = RAW_FEATURES + [BINARY_TARGET] + FAILURE_FLAG_COLUMNS
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    frame[FAILURE_TYPE_TARGET] = derive_failure_type(frame)
    return frame


def split_dataset(
    frame: pd.DataFrame,
    test_size: float = 0.20,
    validation_size: float = 0.20,
    random_state: int = 42,
):
    X = frame[RAW_FEATURES].copy()
    y_binary = frame[BINARY_TARGET].astype(int)
    y_type = frame[FAILURE_TYPE_TARGET].astype(str)

    X_train_val, X_test, yb_train_val, yb_test, yt_train_val, yt_test = train_test_split(
        X,
        y_binary,
        y_type,
        test_size=test_size,
        random_state=random_state,
        stratify=y_binary,
    )
    relative_validation_size = validation_size / (1.0 - test_size)
    X_train, X_val, yb_train, yb_val, yt_train, yt_val = train_test_split(
        X_train_val,
        yb_train_val,
        yt_train_val,
        test_size=relative_validation_size,
        random_state=random_state,
        stratify=yb_train_val,
    )
    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "yb_train": yb_train,
        "yb_val": yb_val,
        "yb_test": yb_test,
        "yt_train": yt_train,
        "yt_val": yt_val,
        "yt_test": yt_test,
    }


def make_demo_dataset(n_rows: int = 1200, random_state: int = 42) -> pd.DataFrame:
    """Generate a small synthetic dataset for smoke tests and demonstrations.

    This is not a replacement for the UCI dataset and should not be used for
    portfolio metrics. It only makes the software runnable without a download.
    """
    rng = np.random.default_rng(random_state)
    machine_type = rng.choice(["L", "M", "H"], size=n_rows, p=[0.6, 0.3, 0.1])
    air = rng.normal(300.0, 2.0, n_rows)
    process = air + rng.normal(10.0, 1.2, n_rows)
    speed = np.clip(rng.normal(1538, 180, n_rows), 1100, 2900)
    torque = np.clip(rng.normal(40, 10, n_rows), 3, 80)
    wear = rng.integers(0, 254, n_rows)

    heat_risk = (process - air < 8.8) & (speed < 1450)
    power = torque * speed * (2 * np.pi / 60)
    power_risk = (power < 3500) | (power > 9000)
    wear_risk = wear > 225
    strain_risk = torque * wear > 10500
    random_risk = rng.random(n_rows) < 0.003

    twf = (wear_risk & (rng.random(n_rows) < 0.35)).astype(int)
    hdf = (heat_risk & (rng.random(n_rows) < 0.45)).astype(int)
    pwf = (power_risk & (rng.random(n_rows) < 0.15)).astype(int)
    osf = (strain_risk & (rng.random(n_rows) < 0.30)).astype(int)
    rnf = random_risk.astype(int)
    failure = np.maximum.reduce([twf, hdf, pwf, osf, rnf])

    frame = pd.DataFrame({
        "UDI": np.arange(1, n_rows + 1),
        "Product ID": [f"{t}{100000+i}" for i, t in enumerate(machine_type)],
        "Type": machine_type,
        "Air temperature [K]": air.round(1),
        "Process temperature [K]": process.round(1),
        "Rotational speed [rpm]": speed.round().astype(int),
        "Torque [Nm]": torque.round(1),
        "Tool wear [min]": wear,
        "Machine failure": failure,
        "TWF": twf,
        "HDF": hdf,
        "PWF": pwf,
        "OSF": osf,
        "RNF": rnf,
    })
    frame[FAILURE_TYPE_TARGET] = derive_failure_type(frame)
    return frame
