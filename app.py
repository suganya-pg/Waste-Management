
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

st.set_page_config(
    page_title="Garbage Classification",
    page_icon="♻️",
    layout="centered"
)

st.title("♻️ Garbage Classification System")
st.write("Upload a waste image to predict its category.")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "best_waste_model.keras"
    )

model = load_model()

with open("class_names.json", "r") as f:
    class_names = json.load(f)

uploaded_file = st.file_uploader(
    "Upload a waste image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Predict Waste Category"):

        image = image.resize((128, 128))

        image_array = np.array(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(image_array, verbose=0)[0]

        predicted_index = int(np.argmax(predictions))
        predicted_class = class_names[predicted_index]
        confidence = float(predictions[predicted_index] * 100)

        st.success(f"Predicted Category: {predicted_class}")
        st.metric("Prediction Confidence", f"{confidence:.2f}%")

        st.subheader("Top 3 Predictions")

        top_indices = np.argsort(predictions)[::-1][:3]

        for index in top_indices:
            st.write(
                f"{class_names[index]}: "
                f"{predictions[index] * 100:.2f}%"
            )
            st.progress(float(predictions[index]))
