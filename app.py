import tensorflow as tf
import numpy as np
import gradio as gr
from PIL import Image

model = tf.keras.models.load_model('cat_dog_model.h5')

def predict(image):
    img = Image.fromarray(image).resize((150, 150))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)[0]
    class_idx = np.argmax(predictions)
    confidence = predictions[class_idx]

    if class_idx == 0:
        return f"🐱 Cat (confidence: {confidence:.2f})"
    elif class_idx == 1:
        return f"🐶 Dog (confidence: {confidence:.2f})"
    else:
        return f"❓ Neither a cat nor a dog! (confidence: {confidence:.2f})"

app = gr.Interface(
    fn=predict,
    inputs=gr.Image(),
    outputs=gr.Text(),
    title="Cat vs Dog Classifier",
    description="Upload an image and I'll tell you if it's a cat or a dog!"
)

app.launch()
