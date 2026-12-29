"""
app.py — Streamlit frontend for handwritten digit recognition.

Upload an image of a handwritten digit (0-9) and this app uses the CNN
model trained in Digit-Analyzer.ipynb (via train_model.py) to predict which
digit it is.

Setup:
    1. Make sure mnist_train.csv and mnist_test.csv are in this folder.
    2. Run:  python train_model.py      (creates cnn_model.keras)
    3. Run:  streamlit run app.py

Requirements (requirements.txt):
    streamlit
    tensorflow
    pillow
    numpy
"""

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Digit Recognizer", page_icon="🔢", layout="centered")


@st.cache_resource
def get_model():
    return load_model("cnn_model.keras")


def preprocess_image(pil_img: Image.Image, invert: bool) -> np.ndarray:
    """Convert an uploaded image into the (1, 28, 28, 1) format the CNN expects."""
    img = pil_img.convert("L")  # grayscale

    if invert:
        img = ImageOps.invert(img)

    # crop to the bounding box of the digit so it's centered, like MNIST digits
    arr = np.array(img)
    threshold = arr.mean() * 0.6
    mask = arr > threshold
    if mask.any():
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        pad = 10
        arr = arr[max(0, rmin - pad): rmax + pad, max(0, cmin - pad): cmax + pad]
        img = Image.fromarray(arr)

    img = img.resize((28, 28), Image.LANCZOS)
    arr = np.array(img).astype("float32") / 255.0
    arr = arr.reshape(1, 28, 28, 1)
    return arr, img


st.title("🔢 Handwritten Digit Recognizer")
st.write("Upload an image of a single handwritten digit (0–9) and the CNN model will predict it.")

invert_colors = st.checkbox(
    "Digit is dark on a light background (e.g. pen on paper)",
    value=True,
    help="MNIST digits are white on black. Leave this checked for normal photos/scans "
         "of handwriting; uncheck it if your image already has a white digit on a black background.",
)

uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    pil_img = Image.open(uploaded_file)

    col1, col2 = st.columns(2)
    with col1:
        st.image(pil_img, caption="Uploaded image", use_container_width=True)

    try:
        model = get_model()
    except (OSError, IOError):
        st.error(
            "Could not find cnn_model.keras. Run `python train_model.py` first "
            "to train and save the model, then restart this app."
        )
        st.stop()

    processed_arr, processed_img = preprocess_image(pil_img, invert_colors)

    with col2:
        st.image(
            processed_img.resize((140, 140)),
            caption="Model input (28×28)",
            use_container_width=False,
        )

    preds = model.predict(processed_arr, verbose=0)[0]
    predicted_digit = int(np.argmax(preds))
    confidence = float(preds[predicted_digit]) * 100

    st.markdown(f"## Prediction: **{predicted_digit}**")
    st.write(f"Confidence: {confidence:.2f}%")

    st.bar_chart({"probability": preds})
else:
    st.info("Upload a PNG or JPG image to get a prediction.")
