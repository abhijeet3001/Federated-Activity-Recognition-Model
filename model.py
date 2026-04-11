# 1D-CNN that maps a 128x6 sensor window to one of 6 activities.
# Two conv blocks + a dense head - tried going deeper and it made no
# difference on this data, so this is what we ship to tflite.

from tensorflow.keras import layers, models

from load_data import NUM_CHANNELS, NUM_CLASSES, WINDOW_SIZE


def build_model():
    model = models.Sequential(
        [
            layers.Input(shape=(WINDOW_SIZE, NUM_CHANNELS)),
            layers.Conv1D(32, 5, activation="relu"),
            layers.MaxPooling1D(2),
            layers.Conv1D(64, 5, activation="relu"),
            layers.MaxPooling1D(2),
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
