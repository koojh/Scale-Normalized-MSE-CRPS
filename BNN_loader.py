import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import StandardScaler

def create_sequences_for_original(data, target_col_idx, lookback_b, horizon_h):

    num_samples = len(data) - lookback_b - horizon_h + 1
    if num_samples <= 0:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    X_windows_ = sliding_window_view(data, window_shape=lookback_b, axis=0)
    X_windows = X_windows_[:num_samples].transpose(0, 2, 1)
    X = X_windows.reshape(num_samples, -1)

    y_windows_ = sliding_window_view(data[:, target_col_idx], window_shape=horizon_h, axis=0)
    y = y_windows_[lookback_b : lookback_b + num_samples]

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

def load_static_toy_data(filepath, TARGET_COL="Value", train_ratio=0.7, val_ratio=0.1, horizon_h=1):

    df = pd.read_excel(filepath)
    df.columns = df.columns.str.strip()

    X_raw = df[['Time']].values
    y_raw = df[[TARGET_COL]].values
    true_mean = df['True_Mean'].values
    true_std = df['True_Std'].values

    n_total = len(df)
    indices = np.arange(n_total)
    rng = np.random.RandomState(42)
    rng.shuffle(indices)

    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = np.sort(indices[n_train + n_val :])

    scaler_X = StandardScaler()
    scaler_X.fit(X_raw[train_idx])
    X_scaled = scaler_X.transform(X_raw)

    scaler_y = StandardScaler()
    scaler_y.fit(y_raw[train_idx])
    y_scaled = scaler_y.transform(y_raw)

    return {
        "X_train": X_scaled[train_idx],
        "y_train": y_scaled[train_idx],
        "X_val": X_scaled[val_idx],
        "y_val": y_scaled[val_idx],
        "X_test": X_scaled[test_idx],
        "y_test": y_scaled[test_idx],
        "true_std_test": true_std[test_idx],
        "true_mean_test": true_mean[test_idx],
        "target_stats": (scaler_y.mean_[0], scaler_y.scale_[0]),
        "input_dim": 1,
    }

def load_toy_data(filepath, TARGET_COL="Value", train_ratio=0.7, val_ratio=0.1, horizon_h=1):

    df = pd.read_excel(filepath)
    df.columns = df.columns.str.strip()

    data_values = df[[TARGET_COL]].values
    n_total = len(data_values)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_raw = data_values[:n_train]
    val_raw = data_values[n_train : n_train + n_val]
    test_raw = data_values[n_train + n_val :]

    scaler = StandardScaler()
    train_data = scaler.fit_transform(train_raw)
    val_data = scaler.transform(val_raw)
    test_data = scaler.transform(test_raw)

    true_std_test = df['True_Std'].values[n_train + n_val :]
    true_mean_test = df['True_Mean'].values[n_train + n_val :]

    return {
        "train": train_data,
        "val": val_data,
        "test": test_data,
        "true_std_test": true_std_test,
        "true_mean_test": true_mean_test,
        "target_idx": 0,
        "target_stats": (scaler.mean_[0], scaler.scale_[0]),
        "num_features": 1,
    }

def load_e1_cell_data(mean_complexity="Easy", hetero_ratio="Moderate", outlier_type="Clean", seed=42, n_samples=10000):

    from BNN_toy_generator import generate_e1_cell
    raw = generate_e1_cell(
        mean_complexity=mean_complexity,
        hetero_ratio=hetero_ratio,
        outlier_type=outlier_type,
        n_samples=n_samples,
        seed=seed
    )
    x = raw["x"].reshape(-1, 1)
    train_idx = raw["train_idx"]
    val_idx = raw["val_idx"]
    test_idx = raw["test_idx"]

    scaler_X = StandardScaler()
    scaler_X.fit(x[train_idx])
    X_scaled = scaler_X.transform(x)

    y_raw = raw["y_clean"].reshape(-1, 1).copy()
    y_raw[train_idx] = raw["y_train"].reshape(-1, 1)

    scaler_y = StandardScaler()
    scaler_y.fit(y_raw[train_idx])
    y_scaled = scaler_y.transform(y_raw)

    return {
        "X_train": X_scaled[train_idx],
        "y_train": y_scaled[train_idx],
        "X_val": X_scaled[val_idx],
        "y_val": y_scaled[val_idx],
        "X_test": X_scaled[test_idx],
        "y_test": y_scaled[test_idx],
        "y_test_orig": raw["y_clean"][test_idx].reshape(-1, 1),
        "true_std": raw["sigma"][test_idx].reshape(-1, 1),
        "true_mean": raw["mu"][test_idx].reshape(-1, 1),
        "target_stats": (scaler_y.mean_[0], scaler_y.scale_[0]),
        "input_dim": 1,
        "horizon": 1,
        "cell_name": raw["cell_name"],
    }
