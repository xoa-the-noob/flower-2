"""quickstart_xgboost: A Flower / XGBoost app."""

import numpy as np
from flwr.common import Context, ndarrays_to_parameters
from flwr.server import ServerApp, ServerAppComponents
from flwr.server.strategy import FedXgbCyclic

def server_fn(context: Context):
    # 1. Create empty initial parameters
    # This tells the server: "Here is the starting model (empty), don't ask the clients."
    initial_params = ndarrays_to_parameters([np.frombuffer(b"", dtype=np.uint8)])

    # 2. Initialize the Cyclic Strategy with initial_parameters
    strategy = FedXgbCyclic(
        fraction_fit=1.0, 
        fraction_evaluate=1.0,
        min_available_clients=2,
        min_fit_clients=2,
        min_evaluate_clients=2,
        initial_parameters=initial_params,  # <--- CRITICAL FIX
    )

    # 3. Return Components
    return ServerAppComponents(strategy=strategy)

# Create the ServerApp
app = ServerApp(server_fn=server_fn)