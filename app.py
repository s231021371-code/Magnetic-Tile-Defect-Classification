import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import json
import time

from PIL import Image, UnidentifiedImageError
from pathlib import Path

st.set_page_config(
    page_title="Magnetic Tile Inspection",
    page_icon="🔍",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        BASE_DIR / "best_model.keras",
        compile=False
    )
    return model

with open(BASE_DIR / "class_names.json") as f:
    class_names = json.load(f)

st.title("Magnetic Tile Surface Defect Classification")

st.write(
    "AI-powered surface inspection using EfficientNetB0"
)

st.sidebar.header("Project Information")
st.sidebar.write("Model: EfficientNetB0")
st.sidebar.write("Number of classes: 6")
st.sidebar.write("Test accuracy: 84.65%")

st.sidebar.divider()
st.sidebar.write("IMJ41203 - Artificial Intelligence")

st.subheader("Inspect a Magnetic Tile")

input_method = st.radio(
    "Select image source",
    ["Upload image", "Use camera"],
    horizontal=True
)

if input_method == "Upload image":
    uploaded_file = st.file_uploader(
        "Upload a magnetic tile image",
        type=["jpg", "jpeg", "png"]
    )
else:
    uploaded_file = st.camera_input(
        "Capture a magnetic tile image"
    )

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file)

        if image.width * image.height > 12000000:
            st.error("Please use a smaller image.")
            st.stop()

        image = image.convert("RGB")

    except (UnidentifiedImageError, OSError, ValueError):
        st.error("Invalid image. Please upload another file.")
        st.stop()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Input Image")
        st.image(image, width=350)

    model = load_model()

    image_array = tf.convert_to_tensor(
        np.array(image)
    )

    image_array = tf.image.resize_with_pad(
        image_array, 224, 224
    )

    image_array = tf.expand_dims(image_array, axis=0)

    start_time = time.perf_counter()

    predictions = model(
        image_array,
        training=False
    ).numpy()[0]

    inference_time = (
        time.perf_counter() - start_time
    ) * 1000

    predicted_index = int(np.argmax(predictions))

    predicted_class = class_names[predicted_index]
    confidence = float(predictions[predicted_index]) * 100

    with col2:

        st.subheader("Inspection Result")

        if predicted_class == "Defect-free":
            st.success("Prediction: Defect-free")
        else:
            st.warning(
                f"Predicted defect: {predicted_class}"
            )

        st.metric("Predicted Class", predicted_class)
        st.metric("Confidence", f"{confidence:.2f}%")
        st.metric(
            "Inference Time",
            f"{inference_time:.2f} ms"
        )

    st.subheader("Classification Probabilities")

    probability_df = pd.DataFrame({
        "Class": class_names,
        "Probability (%)": predictions * 100
    }).set_index("Class")

    st.bar_chart(probability_df)

else:
    st.info("Upload or capture an image to begin inspection.")

st.divider()

st.caption(
    "University AI project prototype. Predictions may "
    "be incorrect and require human verification."
)
