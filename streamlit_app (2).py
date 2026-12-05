import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# Same order as class_names in Colab
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


@st.cache_resource
def load_model():
    # Join the two parts back into one model file
    with open("brain_tumor_model.keras", "wb") as full:
        for part in ["model.part1", "model.part2"]:
            with open(part, "rb") as piece:
                full.write(piece.read())
    return tf.keras.models.load_model("brain_tumor_model.keras", compile=False)


st.title("Brain Tumor Detection")
st.caption("For learning purposes only. Not a medical diagnosis.")

file = st.file_uploader("Upload an MRI image", type=["jpg", "jpeg", "png"])

if file:
    image = Image.open(file).convert("RGB")
    st.image(image, width=300)

    resized = image.resize((224, 224), Image.BILINEAR)
    batch = np.expand_dims(np.array(resized, dtype="float32"), axis=0)
    scores = load_model().predict(batch)[0]
    best = int(np.argmax(scores))

    if scores[best] < 0.70:
        st.subheader("Result: Not sure")
        st.write("Please upload a clear MRI image.")
    else:
        st.subheader(f"Result: {CLASSES[best]}")
    st.write(f"Model confidence: {scores[best] * 100:.2f}%")
