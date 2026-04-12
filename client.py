# Flower client: one edge node.
#
# Loads its own partition of the data (grouped by subject), does a few
# local epochs, and sends the updated weights back. Raw sensor samples
# never leave this process.
#
# usage: python client.py --client-id 0   (one instance per node)

import argparse

import flwr as fl
from flwr.client import NumPyClient

from load_data import load_client_data
from model import build_model

EPOCHS_PER_ROUND = 3
BATCH_SIZE = 64


class ActivityClient(NumPyClient):
    def __init__(self, model, x_train, y_train, x_eval, y_eval):
        self.model = model
        self.x_train = x_train
        self.y_train = y_train
        self.x_eval = x_eval
        self.y_eval = y_eval

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        # start from the global model sent by the server
        self.model.set_weights(parameters)
        self.model.fit(
            self.x_train,
            self.y_train,
            epochs=EPOCHS_PER_ROUND,
            batch_size=BATCH_SIZE,
            verbose=0,
        )
        return self.model.get_weights(), len(self.x_train), {}

    def evaluate(self, parameters, config):
        # evaluate the (global) model on data this client has never trained on
        self.model.set_weights(parameters)
        loss, accuracy = self.model.evaluate(self.x_eval, self.y_eval, verbose=0)
        return loss, len(self.x_eval), {"accuracy": accuracy}


def main():
    parser = argparse.ArgumentParser(description="Edge node for federated training")
    parser.add_argument("--client-id", type=int, required=True,
                        help="which data partition this node owns")
    args = parser.parse_args()

    model = build_model()
    x_train, y_train, x_eval, y_eval = load_client_data(args.client_id)
    print(f"[client {args.client_id}] {len(x_train)} train / "
          f"{len(x_eval)} eval windows loaded")

    client = ActivityClient(model, x_train, y_train, x_eval, y_eval)
    fl.client.start_client(
        server_address="127.0.0.1:8080",
        client=client.to_client(),
    )


if __name__ == "__main__":
    main()
