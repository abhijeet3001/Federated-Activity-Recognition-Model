#!/usr/bin/env bash
# Start the federated learning server (run this first, then start clients).
set -e

source .venv/bin/activate
python server.py
