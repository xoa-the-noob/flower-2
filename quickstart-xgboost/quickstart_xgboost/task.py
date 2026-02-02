from typing import Any, Dict
import pandas as pd
import xgboost as xgb
import numpy as np

def load_data(partition_id: int):
    files = ["client2.csv", "client3.csv"]
    df = pd.read_csv(files[partition_id])

    # Shuffle ONCE per client (important)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values

    # KEY CHANGE: log-transform target
    y_log = np.log1p(y)

    split = int(len(df) * 0.8)

    train_dmatrix = xgb.DMatrix(X[:split], label=y_log[:split])
    valid_dmatrix = xgb.DMatrix(X[split:], label=y_log[split:])

    return (
        train_dmatrix,
        valid_dmatrix,
        y[:split],      # original-scale train labels
        y[split:],      # original-scale val labels
        len(y[:split]),
        len(y[split:])
    )

def replace_keys(config: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively replace '-' with '_' in dictionary keys for XGBoost compatibility."""
    new_config = {}
    for key, value in config.items():
        new_key = key.replace("-", "_")
        if isinstance(value, dict):
            new_config[new_key] = replace_keys(value)
        else:
            new_config[new_key] = value
    return new_config