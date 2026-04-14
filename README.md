# Federated Activity Recognition Model

Classify human activity (walking, up/down stairs, sitting, standing, laying)
from smartphone accelerometer + gyroscope signals using **Federated Learning**.
The model is trained collaboratively across several edge nodes with the
[Flower](https://flower.ai) framework, while all raw sensor telemetry stays on
each local device — only model weights ever leave a node.

## How it works

```
          edge node 0 (subjects 1-7) ----\
                                          \
          edge node 1 (subjects 8-14) -----+---->  server  (FedAvg,
                                          /          rounds 1..3,
          edge node 2 (subjects 15-21) ---/          global model)
```

- Each **edge node** (`client.py`) owns a private partition of the training
  data, grouped by subject. It trains the latest global model locally for a
  few epochs and sends only the updated weights back.
- The **server** (`server.py`) averages the clients' weights with Federated
  Averaging (FedAvg) and evaluates the aggregated model each round on test
  subjects that **no client has ever seen**.
- After training, the global model is converted to **TensorFlow Lite**
  (`convert_tflite.py`) for on-device inference.

## Dataset

[UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
— real accelerometer/gyroscope recordings from 30 subjects, windowed into
128-timestep samples at 50 Hz.

- 21 subjects → **training**, split into 3 client partitions
- 9 subjects → **test**, held out for centralized evaluation on the server

## Setup

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Running the simulation

Start the server first, then one terminal per edge node:

```bash
# terminal 1 - server
./run_server.sh

# terminals 2-4 - three edge nodes
python client.py --client-id 0
python client.py --client-id 1
python client.py --client-id 2
```

After 3 rounds the server saves `federated_model.keras`, and the accuracy on
the held-out test subjects is printed per round.

## Results

Federated training over 3 edge nodes (3 rounds, 3 local epochs per node),
with 9 held-out subjects for centralized evaluation:

| Round | Global accuracy (test subjects) |
|-------|----------------------------------|
| 1     | 76.3%                            |
| 2     | 82.0%                            |
| 3     | 84.3%                            |

The converted TFLite model reaches the same 84.3% on the test subjects, so
quantization cost us nothing here.

## On-device inference (TFLite)

```bash
python convert_tflite.py   # -> federated_model.tflite + tflite accuracy
```

## Project structure

```
├── load_data.py        # UCI HAR download, parsing, federated partitioning
├── model.py            # 1D-CNN for (128, 6) sensor windows
├── client.py           # Flower client (edge node)
├── server.py           # Flower server (FedAvg coordinator)
├── convert_tflite.py   # keras -> tflite conversion + accuracy check
├── visualize_data.py   # plots one window per activity
└── requirements.txt
```