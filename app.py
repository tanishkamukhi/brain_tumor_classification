import os
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as kimage


st.set_page_config(page_title="🧠 Brain Tumor Classifier", layout="centered")
st.markdown("<h2 style='text-align:center;color:#4b9cd3;'>🧠 Brain Tumor Classification App</h2>", unsafe_allow_html=True)
st.caption("Upload an MRI image to classify the tumor type.")

MODEL_PATH = "models/brain_tumor_model.h5"
CLASS_LABELS = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

model = None
if os.path.exists(MODEL_PATH):
    try:
        with st.spinner("Loading model..."):
            model = load_model(MODEL_PATH)
        st.success("✅ Model loaded successfully!")
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
else:
    st.warning("⚠️ Model file not found! Train it first using train_model.py")

uploaded = st.file_uploader("Choose an MRI image", type=["jpg", "jpeg", "png"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(uploaded_file, caption="Uploaded MRI Image", use_container_width=True)


    if model and st.button("🔍 Predict"):
        img = img.resize((224, 224))
        arr = kimage.img_to_array(img)
        arr = np.expand_dims(arr, axis=0) / 255.0

        with st.spinner("Analyzing..."):
            preds = model.predict(arr)
            idx = np.argmax(preds)
            label = CLASS_LABELS[idx]
            conf = float(np.max(preds)) * 100.0

        st.success(f"🧾 Prediction: **{label}**")
        st.info(f"Confidence: **{conf:.2f}%**")
