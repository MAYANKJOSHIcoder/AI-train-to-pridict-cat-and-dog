import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # Suppress TensorFlow logs

import tensorflow as tf
import cv2
import numpy as np

# Load trained model
model = tf.keras.models.load_model("cats_dogs_classifier.keras")

def predict_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return "Error: Failed to load image!"

    img = cv2.resize(img, (128, 128))
    img = img / 255.0  # Normalize
    img = img.reshape(1, 128, 128, 3)

    prediction = model.predict(img, verbose=1)  # No progress bar

    return "Dog 🐶" if prediction[0][0] > 0.5 else "Cat 🐱"

# Example usage
image_path = "random_pet.jpg"
print("Prediction:", predict_image(image_path))
