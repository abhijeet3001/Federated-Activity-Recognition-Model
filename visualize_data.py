"""
Quick look at the sensor windows before building the model.

Plots one 128-sample window of each activity (6 channels) and prints how
much data ends up on each edge node. Saves the figure to plots/.
"""

import os

import matplotlib

matplotlib.use("Agg")  # headless - no display needed
import matplotlib.pyplot as plt
import numpy as np

from load_data import CHANNELS, load_raw_data, load_client_data, client_summary


def plot_windows():
    (x_train, y_train, _), _, activities = load_raw_data()

    # one window per activity class (first occurrence in the training split)
    picks = []
    for label in range(1, len(activities) + 1):
        idx = np.argmax(y_train == label)
        picks.append(x_train[idx])

    fig, axes = plt.subplots(len(activities), len(CHANNELS),
                             figsize=(16, 10), sharex=True)
    for row, (label, window) in enumerate(zip(activities, picks)):
        for col, channel in enumerate(CHANNELS):
            axes[row, col].plot(window[:, col], lw=0.9)
            if row == 0:
                axes[row, col].set_title(channel)
        axes[row, 0].set_ylabel(label, fontsize=9)

    fig.suptitle("UCI HAR - one sensor window per activity (128 samples)")
    fig.tight_layout()

    os.makedirs("plots", exist_ok=True)
    out = "plots/sensor_signals.png"
    fig.savefig(out, dpi=120)
    print(f"saved {out}")


if __name__ == "__main__":
    plot_windows()
    client_summary()