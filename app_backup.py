import torch
import torch.nn as nn
import streamlit as st

from PIL import Image
from torchvision import models
from torchvision.models import MobileNet_V2_Weights

import config


# =========================
# SETTINGS
# =========================

MODEL_PATH = "plant_disease_model.pth"


# =========================
# LOAD TRAINED MODEL
# =========================

@st.cache_resource
def load_trained_model():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device
    )

    class_names = checkpoint["class_names"]
    num_classes = checkpoint["num_classes"]

    weights = MobileNet_V2_Weights.IMAGENET1K_V1

    model = models.mobilenet_v2(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        num_classes
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)

    model.eval()

    transform = weights.transforms()

    return model, class_names, transform, device


# =========================
# PREDICT IMAGE
# =========================

def predict_image(image, model, transform, class_names, device):

    image_tensor = transform(image).unsqueeze(0)

    image_tensor = image_tensor.to(device)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_index = torch.max(
            probabilities,
            dim=1
        )

    predicted_class = class_names[predicted_index.item()]

    confidence_percent = confidence.item() * 100

    return predicted_class, confidence_percent


# =========================
# MAIN APP
# =========================

def main():

    st.set_page_config(
        page_title="AgroLens",
        page_icon="🌿",
        layout="centered"
    )

    st.title("AgroLens")

    st.caption(
        "AI-powered plant disease detection using a trained MobileNetV2 model."
    )

    # -------------------------
    # LOAD MODEL
    # -------------------------

    try:

        model, class_names, transform, device = load_trained_model()

    except FileNotFoundError:

        st.error(
            "Could not find plant_disease_model.pth. "
            "Make sure the model file is inside the AgroLens folder."
        )

        st.stop()

    except Exception as e:

        st.error(f"Could not load the trained model: {e}")

        st.stop()


    # -------------------------
    # SHOW MODEL INFORMATION
    # -------------------------

    st.success(
        f"Trained model loaded successfully — {len(class_names)} classes."
    )


    # -------------------------
    # UPLOAD IMAGE
    # -------------------------

    uploaded = st.file_uploader(
        "Upload a leaf image",
        type=["png", "jpg", "jpeg", "webp", "bmp"]
    )


    if uploaded is None:

        st.info(
            "Upload an image of a plant leaf to detect its condition."
        )

        return


    # -------------------------
    # READ IMAGE
    # -------------------------

    try:

        image = Image.open(uploaded).convert("RGB")

    except Exception as e:

        st.error(f"Could not read image: {e}")

        return


    st.image(
        image,
        caption="Uploaded image",
        use_container_width=True
    )


    # -------------------------
    # PREDICT
    # -------------------------

    with st.spinner("Analyzing leaf..."):

        predicted_class, confidence = predict_image(
            image,
            model,
            transform,
            class_names,
            device
        )


    # -------------------------
    # RESULT
    # -------------------------

    st.subheader("Prediction")

    st.write(
        f"**Most likely class:** `{predicted_class}`"
    )

    st.write(
        f"**Confidence:** {confidence:.2f}%"
    )


    # -------------------------
    # SUGGESTIONS
    # -------------------------

    st.subheader("Suggestions")

    try:

        remedy = config.remedy_for_label(predicted_class)

        st.write(remedy)

    except Exception:

        st.write(
            "No specific suggestion is available for this class yet."
        )


    # -------------------------
    # MODEL INFORMATION
    # -------------------------

    with st.expander("Model information"):

        st.write(
            "Model: MobileNetV2 with transfer learning"
        )

        st.write(
            f"Number of classes: {len(class_names)}"
        )

        st.write(
            f"Device: {device}"
        )

        st.write("Classes:")

        for class_name in class_names:

            st.write(f"- {class_name}")


if __name__ == "__main__":
    main()