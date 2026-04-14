# Loads the UCI HAR dataset (real accel + gyro from 30 subjects) and
# splits it into per-client partitions.
#
# Each client is a group of subjects. Raw sensor samples only ever exist
# inside that client's process; only the model weights are shared.

import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

DATA_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)
DATA_DIR = "data"
ZIP_PATH = os.path.join(DATA_DIR, "uci_har.zip")
# the archive from UCI is a zip containing the real dataset zip + a
# metadata file, so unwrap it twice
INNER_ZIP = os.path.join(DATA_DIR, "UCI HAR Dataset.zip")
HAR_DIR = os.path.join(DATA_DIR, "UCI HAR Dataset")

WINDOW_SIZE = 128   # samples per window (2.56 s at 50 Hz)
NUM_CHANNELS = 6    # total_acc x/y/z + body_gyro x/y/z
NUM_CLASSES = 6     # see activity_labels.txt
NUM_CLIENTS = 3     # edge nodes in the simulation

CHANNELS = [
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
]

LOCAL_TEST_FRACTION = 0.2   # fraction each client keeps for local evaluation


# ---------------------------------------------------------------------------
# download / extract (cached, so it only happens once)
# ---------------------------------------------------------------------------

def _ensure_dataset():
    """Download (once) and unwrap the nested archive into data/."""
    if os.path.isdir(HAR_DIR):
        return

    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(ZIP_PATH):
        print(f"Downloading UCI HAR dataset ({DATA_URL}) ...")
        urllib.request.urlretrieve(DATA_URL, ZIP_PATH)
        print("Download finished.")

    if not os.path.exists(INNER_ZIP):
        print("Extracting ...")
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(DATA_DIR)

    with zipfile.ZipFile(INNER_ZIP, "r") as zf:
        # the inner zip ships with some __MACOSX metadata folders; skip them
        for member in zf.infolist():
            if "__MACOSX" in member.filename:
                continue
            zf.extract(member, DATA_DIR)


# ---------------------------------------------------------------------------
# raw file readers
# ---------------------------------------------------------------------------

def _read_activity_names():
    """Return the 6 activity names in label order."""
    path = os.path.join(HAR_DIR, "activity_labels.txt")
    df = pd.read_csv(path, sep=r"\s+", header=None, names=["id", "name"])
    return df["name"].tolist()


def _read_signal_file(split, channel):
    """Read one Inertial Signals file -> array of shape (n_windows, 128)."""
    path = os.path.join(
        HAR_DIR, split, "Inertial Signals",
        f"{channel}_{split}.txt",
    )
    return pd.read_csv(path, sep=r"\s+", header=None).to_numpy(dtype=np.float32)


def _read_labels(split):
    """Read y_{split}.txt -> integer labels (1..6)."""
    path = os.path.join(HAR_DIR, split, f"y_{split}.txt")
    return pd.read_csv(path, sep=r"\s+", header=None)[0].to_numpy(dtype=np.int64)


def _read_subjects(split):
    """Read subject_{split}.txt -> subject id per window."""
    path = os.path.join(HAR_DIR, split, f"subject_{split}.txt")
    return pd.read_csv(path, sep=r"\s+", header=None)[0].to_numpy(dtype=np.int64)


# ---------------------------------------------------------------------------
# dataset assembly
# ---------------------------------------------------------------------------

def _load_split(split):
    """Load one split as X (n, 128, 6), y (n,), subject (n,)."""
    signals = [_read_signal_file(split, ch) for ch in CHANNELS]
    # stack channels on the last axis: (n_windows, 128, n_channels)
    x = np.stack(signals, axis=-1)
    y = _read_labels(split)
    subject = _read_subjects(split)
    return x, y, subject


def load_raw_data():
    """Return train/test splits plus activity names."""
    _ensure_dataset()
    train = _load_split("train")
    test = _load_split("test")
    activities = _read_activity_names()
    return train, test, activities


# ---------------------------------------------------------------------------
# federated partitioning
# ---------------------------------------------------------------------------

def _partition_subjects(subjects, num_clients, seed=42):
    """Split the unique subject ids into num_clients groups (shuffled)."""
    unique = np.unique(subjects)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    groups = np.array_split(unique, num_clients)
    # np.array_split can leave empty groups; drop them
    return [g for g in groups if len(g) > 0]


def _client_train_eval_split(x, y, fraction=LOCAL_TEST_FRACTION, seed=42):
    """Split one client's data into a local training and local eval set."""
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.permutation(n)
    split_at = int((1.0 - fraction) * n)
    train_idx, eval_idx = idx[:split_at], idx[split_at:]
    return x[train_idx], y[train_idx], x[eval_idx], y[eval_idx]


def load_client_data(client_id):
    """(x_train, y_train, x_eval, y_eval) for one edge node."""
    (x_train_all, y_train_all, subj_train), _, _ = load_raw_data()
    groups = _partition_subjects(subj_train, NUM_CLIENTS)
    group = groups[client_id]

    mask = np.isin(subj_train, group)
    x, y = x_train_all[mask], y_train_all[mask]

    y = np.eye(NUM_CLASSES)[y - 1]  # 1..6 -> one-hot
    return _client_train_eval_split(x, y)


def load_server_test_data():
    """Return the held-out test set (unseen subjects) for the server."""
    _, (x_test, y_test, _), _ = load_raw_data()
    y_onehot = np.eye(NUM_CLASSES)[y_test - 1]
    return x_test, y_onehot


def client_summary():
    """Print how much data each client holds."""
    (x_train, y_train, subj_train), (x_test, y_test, subj_test), activities = load_raw_data()
    print(f"total train windows : {len(x_train)}  ({len(np.unique(subj_train))} subjects)")
    print(f"total test windows  : {len(x_test)}  ({len(np.unique(subj_test))} subjects)")
    print(f"activities          : {activities}")
    groups = _partition_subjects(subj_train, NUM_CLIENTS)
    for i, group in enumerate(groups):
        mask = np.isin(subj_train, group)
        print(f"client {i}: subjects {group.tolist()} -> {int(mask.sum())} windows")


if __name__ == "__main__":
    client_summary()
