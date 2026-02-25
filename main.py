from keras.models import load_model  # TensorFlow is required for Keras to work
from PIL import Image, ImageOps  # Install pillow instead of PIL
import numpy as np
import streamlit as st


st.title("Simpele AI Scanner")

# Model laden
model = load_model("keras_model.h5", compile=False)
class_names = open("labels.txt", "r").readlines()

# Upload knop
file = st.file_uploader("Upload een foto", type=["jpg", "png"])

if file:
    # Foto laten zien
    img = Image.open(file).convert("RGB")
    st.image(img, width=300)

    # Foto klaarmaken voor de AI (224x224 pixels)
    img = ImageOps.fit(img, (224, 224))
    img_array = np.asarray(img)
    normalized_img = (img_array.astype(np.float32) / 127.5) - 1
    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    data[0] = normalized_img

    # Voorspelling maken
    prediction = model.predict(data)
    index = np.argmax(prediction)
    class_name = class_names[index]
    confidence_score = prediction[0][index]

    st.divider()

    # Resultaat tonen
    st.write(f"## Dit is een: {class_name[2:]}")
    st.progress(int(confidence_score * 100), text=f"Zekerheid: {int(confidence_score * 100)}%")