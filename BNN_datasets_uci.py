import os
import numpy as np
import config

UCI_DATASETS = [
    "boston",
    "concrete",
    "energy",
    "kin8nm",
    "naval",
    "power",
    "protein",
    "wine",
    "yacht",
]


def load_uci(name: str, split_idx: int = 0, uci_dir: str = None) -> dict:

    base_dir = uci_dir or config.PATHS["uci"]
    ds_dir = os.path.join(base_dir, name)

    if not os.path.exists(ds_dir) or not os.path.exists(os.path.join(ds_dir, "data.txt")):
        raise FileNotFoundError(
            f"UCI dataset cache not found at '{ds_dir}'. "
            "Run 'python prepare_data.py --uci' on a machine with internet access and copy data_cache/."
        )


    data_path = os.path.join(ds_dir, "data.txt")
    feat_path = os.path.join(ds_dir, "index_features.txt")
    target_path = os.path.join(ds_dir, "index_target.txt")

    data = np.loadtxt(data_path)
    feat_idx = np.loadtxt(feat_path, dtype=int)
    target_idx = int(np.loadtxt(target_path, dtype=int))

    X = data[:, feat_idx]
    y = data[:, target_idx]


    n_splits_path = os.path.join(ds_dir, "n_splits.txt")
    if os.path.exists(n_splits_path):
        n_splits = int(np.loadtxt(n_splits_path, dtype=int))
    else:
        n_splits = 5 if name == "protein" else 20

    if split_idx < 0 or split_idx >= n_splits:
        raise ValueError(f"Invalid split_idx={split_idx} for {name} (valid: 0..{n_splits-1})")

    train_file = os.path.join(ds_dir, f"index_train_{split_idx}.txt")
    test_file = os.path.join(ds_dir, f"index_test_{split_idx}.txt")

    if not os.path.exists(train_file) or not os.path.exists(test_file):
        raise FileNotFoundError(
            f"UCI split {split_idx} files not found in '{ds_dir}'. "
            "Run 'python prepare_data.py --uci' on a machine with internet access and copy data_cache/."
        )

    train_idx_official = np.loadtxt(train_file, dtype=int)
    test_idx_official = np.loadtxt(test_file, dtype=int)


    n_train_official = len(train_idx_official)
    n_val = max(1, int(round(n_train_official * 0.1)))

    rng = np.random.RandomState(split_idx)
    perm = rng.permutation(n_train_official)
    val_sub = perm[:n_val]
    train_sub = perm[n_val:]

    val_idx = train_idx_official[val_sub]
    train_idx = train_idx_official[train_sub]
    test_idx = test_idx_official


    X_train_raw = X[train_idx]
    X_val_raw = X[val_idx]
    X_test_raw = X[test_idx]

    x_mean = np.mean(X_train_raw, axis=0)
    x_std = np.std(X_train_raw, axis=0)
    x_std = np.where(x_std == 0.0, 1.0, x_std)

    X_train = ((X_train_raw - x_mean) / x_std).astype(np.float32)
    X_val = ((X_val_raw - x_mean) / x_std).astype(np.float32)
    X_test = ((X_test_raw - x_mean) / x_std).astype(np.float32)


    y_train_raw = y[train_idx].reshape(-1, 1)
    y_val_raw = y[val_idx].reshape(-1, 1)
    y_test_raw = y[test_idx].reshape(-1, 1)

    y_mean = float(np.mean(y_train_raw))
    y_std = float(np.std(y_train_raw))
    if y_std == 0.0:
        y_std = 1.0

    y_train = ((y_train_raw - y_mean) / y_std).astype(np.float32)
    y_val = ((y_val_raw - y_mean) / y_std).astype(np.float32)
    y_test = ((y_test_raw - y_mean) / y_std).astype(np.float32)
    y_test_orig = y_test_raw.astype(np.float32)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "input_dim": int(X.shape[1]),
        "horizon": 1,
        "target_stats": (y_mean, y_std),
        "y_test_orig": y_test_orig,
        "n_splits": n_splits,
        "dataset": name,
        "split_idx": split_idx,
        "train_indices": train_idx,
        "val_indices": val_idx,
        "test_indices": test_idx,
    }
