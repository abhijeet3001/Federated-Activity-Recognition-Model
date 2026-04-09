# Federated Activity Recognition Model

Classify human activity (walking, up/down stairs, sitting, standing, laying)
from smartphone accelerometer + gyroscope signals using **Federated Learning**.
The model is trained collaboratively across several edge nodes with the
[Flower](https://flower.ai) framework, while all raw sensor telemetry stays on
each local device.

> Work in progress — a simple end-to-end demo of a decentralized training
> network. Each client is a group of users (edge nodes) with its own private
> data partition; only model weights are ever sent to the central server for
> Federated Averaging (FedAvg).

## Dataset

[UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
— real accelerometer/gyroscope recordings from 30 subjects, windowed into
128-timestep samples at 50 Hz.

- 21 subjects → **training**, split into 3 client partitions (one per edge node)
- 9 subjects → **test**, held out for centralized evaluation on the server
  (these subjects were never seen by any client)

## Setup

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Status

- [x] Data loading + federated partitioning
- [ ] CNN model
- [ ] Flower client / server
- [ ] TFLite conversion