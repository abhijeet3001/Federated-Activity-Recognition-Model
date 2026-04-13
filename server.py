# Flower server: coordinates the federated training.
#
# Collects each client's weights, averages them (FedAvg), and evaluates
# on test subjects no client ever saw. Start this before the clients.

import numpy as np

import flwr as fl
from flwr.common import ndarrays_to_parameters
from flwr.server.strategy import FedAvg

from load_data import NUM_CLIENTS, load_server_test_data
from model import build_model

NUM_ROUNDS = 3
SERVER_ADDRESS = "0.0.0.0:8080"
FINAL_MODEL_PATH = "federated_model.keras"


def main():
    model = build_model()
    x_test, y_test = load_server_test_data()

    # score the global model after each round, on subjects no client has seen
    def evaluate_fn(server_round, parameters, config):
        # flwr already hands us the weights as a list of arrays
        model.set_weights(parameters)
        loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
        print(f"[server] round {server_round}: global accuracy = {accuracy:.4f} "
              f"(loss {loss:.4f})")
        if server_round == NUM_ROUNDS:
            model.save(FINAL_MODEL_PATH)
            print(f"[server] saved final aggregated model -> {FINAL_MODEL_PATH}")
        return loss, {"accuracy": accuracy}

    # average the per-client accuracies reported in round summaries
    def aggregate_eval_metrics(metrics):
        accuracies = [m["accuracy"] for _, m in metrics]
        return {"avg_client_accuracy": float(np.mean(accuracies))}

    strategy = FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=NUM_CLIENTS,
        min_evaluate_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS,
        evaluate_fn=evaluate_fn,
        evaluate_metrics_aggregation_fn=aggregate_eval_metrics,
        initial_parameters=ndarrays_to_parameters(model.get_weights()),
    )

    fl.server.start_server(
        server_address=SERVER_ADDRESS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )


if __name__ == "__main__":
    main()
