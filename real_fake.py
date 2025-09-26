import streamlit as st
from PIL import Image
import torch
from transformers import ViTForImageClassification, ViTImageProcessor

# ====== Config ======
MODEL_REPO = "vijithsai/my-vit-deep-fake-detection-finetuned"  # your HF repo
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ====== Load model & processor ======
@st.cache_resource
def load_model():
    model = ViTForImageClassification.from_pretrained(MODEL_REPO)
    processor = ViTImageProcessor.from_pretrained(MODEL_REPO)
    model.to(DEVICE)
    model.eval()
    return model, processor

model, processor = load_model()

# ====== Streamlit UI ======
st.set_page_config(page_title="DeepFake Detector", page_icon="🕵️", layout="centered")

st.title("🕵️ DeepFake Detection App")
st.write("Upload an image and the model will classify it as **Real** or **Fake**.")

# Upload image
uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess
    inputs = processor(images=image, return_tensors="pt").to(DEVICE)

    # Prediction
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        pred_idx = torch.argmax(probs, dim=-1).item()
        confidence = probs[0][pred_idx].item()

    # Labels (ensure order matches your dataset: ImageFolder sorts alphabetically)
    labels = ["Fake", "Real"]  # adjust if reversed
    prediction = labels[pred_idx]

    st.markdown(f"### ✅ Prediction: **{prediction}**")
    