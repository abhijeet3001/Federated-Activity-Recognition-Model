# Converts the aggregated model to TensorFlow Lite so it runs on a
# phone/watch, then re-checks its accuracy on the test subjects.
# Needs federated_model.keras from the server's last round.

import numpy as np
import tensorflow as tf

from load_data import load_server_test_data

MODEL_PATH = "federated_model.keras"
TFLITE_PATH = "federated_model.tflite"


def main():
    model = tf.keras.models.load_model(MODEL_PATH)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    with open(TFLITE_PATH, "wb") as f:
        f.write(tflite_model)
    print(f"saved {TFLITE_PATH} ({len(tflite_model) / 1024:.0f} KB)")

    # run the same test subjects through the tflite model for comparison
    x_test, y_test = load_server_test_data()

    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    correct = 0
    for i in range(len(x_test)):
        interpreter.set_tensor(
            input_details[0]["index"], x_test[i : i + 1].astype(np.float32)
        )
        interpreter.invoke()
        pred = np.argmax(interpreter.get_tensor(output_details[0]["index"]))
        correct += int(pred == np.argmax(y_test[i]))

    print(f"tflite accuracy on test subjects: {correct / len(x_test):.4f}")


if __name__ == "__main__":
    main()
