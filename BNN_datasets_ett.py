import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import config
import BNN_loader


def load_ett(name: str = "ETTh1", ett_path: str = None) -> dict:

    path = ett_path or os.path.join(config.PATHS["ett"], f"{name}.csv")

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"ETT dataset cache not found at '{path}'. "
            "Run 'python prepare_data.py --ett' on a machine with internet access and copy data_cache/."
        )

    df = pd.read_csv(path)
    data_cols = [c for c in df.columns if c != "date"]
    if "OT" not in data_cols:
        raise ValueError(f"Target column 'OT' not found in {path}. Columns: {data_cols}")

    target_col_idx = data_cols.index("OT")
    raw_values = df[data_cols].values.astype(np.float32)


    train_raw = raw_values[:8640]
    val_raw = raw_values[8640 - 96 : 11520]
    test_raw = raw_values[11520 - 96 : 14400]


    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_raw)
    val_scaled = scaler.transform(val_raw)
    test_scaled = scaler.transform(test_raw)

    target_mean = float(scaler.mean_[target_col_idx])
    target_scale = float(scaler.scale_[target_col_idx])


    X_train, y_train = BNN_loader.create_sequences_for_original(
        train_scaled, target_col_idx, lookback_b=96, horizon_h=24
    )
    X_val, y_val = BNN_loader.create_sequences_for_original(
        val_scaled, target_col_idx, lookback_b=96, horizon_h=24
    )
    X_test, y_test = BNN_loader.create_sequences_for_original(
        test_scaled, target_col_idx, lookback_b=96, horizon_h=24
    )

    y_test_orig = y_test * target_scale + target_mean

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "input_dim": int(X_train.shape[1]),
        "horizon": 24,
        "target_stats": (target_mean, target_scale),
        "y_test_orig": y_test_orig,
        "dataset": name,
        "feature_names": data_cols,
        "target_col_idx": target_col_idx,
    }
