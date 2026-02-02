"""quickstart-xgboost: A Flower / XGBoost app."""

import warnings
import xgboost as xgb
import numpy as np
import traceback
from flwr.client import ClientApp
from flwr.common import Context, Message, RecordDict, ArrayRecord, MetricRecord
from flwr.common.config import unflatten_dict
from quickstart_xgboost.task import load_data, replace_keys

# Ignore warnings
warnings.filterwarnings("ignore", category=UserWarning)

app = ClientApp()

@app.train()
def train(msg: Message, context: Context) -> Message:
    partition_id = context.node_config["partition-id"]
    print(f"[Client {partition_id}] Starting training round...")

    try:
        # 1. Load Data
        train_dmatrix, _, _, _, num_train, _ = load_data(partition_id)
        
        # 2. Get Config
        cfg = replace_keys(unflatten_dict(context.run_config))
        params = cfg["params"]
        num_local_round = context.run_config["local-epochs"]

        # 3. Load Global Model (Cyclic: Load model from previous client)
        global_model = None
        arrays = msg.content.get("arrays")
        
        if arrays:
            # Reconstruct byte array from chunks
            model_bytes = b"".join([arrays[str(i)].numpy().tobytes() for i in range(len(arrays))])
            
            if model_bytes:
                try:
                    global_model = xgb.Booster(params=params)
                    global_model.load_model(bytearray(model_bytes))
                    print(f"[Client {partition_id}] Loaded existing global model.")
                except Exception as e:
                    print(f"[Client {partition_id}] Warning: Failed to load global model: {e}")

        # 4. Train
        bst = xgb.train(
            params,
            train_dmatrix,
            num_boost_round=num_local_round,
            xgb_model=global_model
        )

        # 5. Save the FULL model (Using JSON for compatibility)
        # We explicitly cast to python 'bytes' to detach from XGBoost C++ memory
        full_model_bytes = bytes(bst.save_raw("json"))
        print(f"[Client {partition_id}] Training successful. Model size: {len(full_model_bytes)} bytes")
        
        # 6. Return Result (The Contiguous Fix)
        # strict copy + ascontiguousarray ensures Ray on Windows doesn't crash
        model_array = np.frombuffer(full_model_bytes, dtype=np.uint8)
        model_array = np.ascontiguousarray(model_array)

        return Message(
            content=RecordDict({
                "arrays": ArrayRecord([model_array]),
                "metrics": MetricRecord({"num-examples": int(num_train)})
            }),
            reply_to=msg
        )

    except Exception as e:
        print(f"!!! [Client {partition_id}] TRAINING FAILED !!!")
        print(traceback.format_exc())
        raise e

@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    partition_id = context.node_config["partition-id"]
    
    # 1. Load Validation Data
    _, valid_dmatrix, _, y_val_orig, _, num_val = load_data(partition_id)
    
    # 2. Get Config
    cfg = replace_keys(unflatten_dict(context.run_config))
    params = cfg["params"]

    # 3. Load Model
    bst = xgb.Booster(params=params)
    arrays = msg.content.get("arrays")
    
    is_valid_model = False
    
    if arrays:
         model_bytes = b"".join([arrays[str(i)].numpy().tobytes() for i in range(len(arrays))])
         
         if model_bytes:
             try:
                bst.load_model(bytearray(model_bytes))
                is_valid_model = True
             except:
                 pass

    # 4. Predict
    val_mae = float('inf')
    
    if is_valid_model:
        try:
            # Predict and inverse log-transform (assuming log1p was used in task.py)
            val_pred = np.expm1(bst.predict(valid_dmatrix))
            val_mae = float(np.mean(np.abs(val_pred - y_val_orig)))
        except Exception as e:
            print(f"[Client {partition_id}] Prediction failed: {e}")
    else:
        # If no model yet, we can't evaluate
        pass

    print(f"[Client {partition_id}] Evaluate MAE: {val_mae:.2f}")

    return Message(
        content=RecordDict({
            "metrics": MetricRecord({"val_mae": val_mae})
        }),
        reply_to=msg
    )