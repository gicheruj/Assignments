import tensorflow as tf
import numpy as np
from PIL import Image
import sys

# Load the trained model
model = tf.keras.models.load_model('cat_dog_model.h5')

# Get image path from command line
img_path = sys.argv[1]

# Load and preprocess the image
img = Image.open(img_path).resize((150, 150))
img_array = np.array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)[0][0]

if prediction > 0.5:
    print(f"It's a DOG 🐶 (confidence: {prediction:.2f})")
else:
    print(f"It's a CAT 🐱 (confidence: {1 - prediction:.2f})")
