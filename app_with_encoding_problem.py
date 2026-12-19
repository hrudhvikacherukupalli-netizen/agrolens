import textwrap

import streamlit as st
import torch
import torch.nn as nn

from PIL import Image
from torchvision import models
from torchvision.models import MobileNet_V2_Weights


# ============================================================
# PAGE SETTINGS
# ============================================================

st.set_page_config(
    page_title="AgroLens",
    page_icon="ðŸŒ¿",
    layout="wide"
)


# ============================================================
# CLEAN CSS
# ============================================================

css = textwrap.dedent("""
<style>

/* =========================================================
   AGROLENS DARK THEME
   ========================================================= */

.stApp {
    background: #0d1712;
    color: #e8f1eb;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}


/* ---------- Header ---------- */

.brand {
    font-size: 25px;
    font-weight: 800;
    color: #e8f1eb !important;
}

.tagline {
    color: #9aaa9f !important;
    font-size: 13px;
    margin-top: -5px;
}


/* ---------- Hero ---------- */

.hero-title {
    text-align: center;
    font-size: 46px;
    font-weight: 800;
    color: #f0f7f2 !important;
    margin-top: 35px;
    margin-bottom: 8px;
}

.hero-title span {
    color: #72c88a !important;
}

.hero-text {
    text-align: center;
    max-width: 650px;
    margin: auto;
    color: #aab9b0 !important;
    font-size: 16px;
    line-height: 1.6;
    margin-bottom: 35px;
}


/* ---------- Section titles ---------- */

.section-title {
    font-size: 19px;
    font-weight: 750;
    color: #dcebe1 !important;
    margin-top: 25px;
    margin-bottom: 12px;
}


/* ---------- Upload ---------- */

[data-testid="stFileUploader"] {
    background: #17231c !important;
    border: 1px dashed #456450 !important;
    border-radius: 16px;
    padding: 10px;
}

[data-testid="stFileUploader"] * {
    color: #dce8df !important;
}


/* ---------- Cards ---------- */

.card {
    background: #17231c;
    border: 1px solid #2d4635;
    border-radius: 16px;
    padding: 18px;
    text-align: center;
    min-height: 100px;
}

.card-icon {
    font-size: 25px;
}

.card-title {
    font-weight: 750;
    color: #e1eee5 !important;
    margin-top: 6px;
}

.card-subtitle {
    font-size: 12px;
    color: #91a196 !important;
}


/* ---------- Result ---------- */

.result-box {
    background: #17231c;
    border: 1px solid #2d4635;
    border-radius: 18px;
    padding: 24px;
}

.result-label {
    color: #91a196 !important;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.result-name {
    color: #eef7f0 !important;
    font-size: 27px;
    font-weight: 800;
    margin-top: 6px;
}

.confidence {
    color: #72c88a !important;
    font-size: 25px;
    font-weight: 800;
}


/* ---------- Streamlit metrics ---------- */

[data-testid="stMetric"] {
    background: #17231c;
    border: 1px solid #2d4635;
    border-radius: 16px;
    padding: 18px;
}

[data-testid="stMetricLabel"] {
    color: #91a196 !important;
}

[data-testid="stMetricValue"] {
    color: #eef7f0 !important;
}

[data-testid="stMetricDelta"] {
    color: #72c88a !important;
}


/* ---------- Normal text ---------- */

.stMarkdown,
.stMarkdown p,
.stMarkdown h1,
.stMarkdown h2,
.stMarkdown h3,
.stMarkdown h4 {
    color: #dcebe1;
}


/* ---------- How it works ---------- */

.stColumns h3 {
    color: #e5f0e8 !important;
}

.stColumns p {
    color: #9aaa9f !important;
}


/* ---------- Buttons ---------- */

.stButton > button {
    background: #315d3e !important;
    color: white !important;
    border: 1px solid #4a7c58 !important;
    border-radius: 10px;
}

.stButton > button:hover {
    background: #3e7650 !important;
    color: white !important;
}


/* ---------- Divider ---------- */

hr {
    border-color: #2d4635 !important;
}


/* ---------- Footer ---------- */

.footer {
    text-align: center;
    color: #718077 !important;
    font-size: 11px;
    margin-top: 45px;
}

</style>
""")

st.markdown(css, unsafe_allow_html=True)


# ============================================================
# MODEL
# ============================================================

MODEL_PATH = "plant_disease_model.pth"


@st.cache_resource
def load_model():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device
    )

    class_names = checkpoint["class_names"]
    num_classes = checkpoint["num_classes"]

    model = models.mobilenet_v2(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        num_classes
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    weights = MobileNet_V2_Weights.IMAGENET1K_V1
    transform = weights.transforms()

    return model, class_names, transform, device


# ============================================================
# PREDICTION
# ============================================================

def predict(image, model, transform, class_names, device, selected_crop):

    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image_tensor)

        # Only allow diseases belonging to the selected crop
        allowed_indices = [
            i for i, name in enumerate(class_names)
            if name.startswith(selected_crop + "___")
        ]

        filtered_output = torch.full_like(output, float("-inf"))
        filtered_output[:, allowed_indices] = output[:, allowed_indices]

        probabilities = torch.softmax(filtered_output, dim=1)

        top_probabilities, top_indices = torch.topk(
            probabilities,
            k=min(3, len(allowed_indices)),
            dim=1
        )

    predicted_index = top_indices[0][0].item()
    confidence = top_probabilities[0][0].item() * 100

    label = class_names[predicted_index]

    alternatives = []

    for i in range(1, min(3, len(allowed_indices))):
        index = top_indices[0][i].item()
        probability = top_probabilities[0][i].item() * 100

        alternatives.append(
            (class_names[index], probability)
        )

    return label, confidence, alternatives

# ============================================================
# DISPLAY NAME
# ============================================================

def readable_name(label):

    return label.replace("___", " â€” ").replace("_", " ")

# ============================================================
# DISEASE INFORMATION & SUGGESTIONS
# ============================================================

DISEASE_INFO = {

    "Corn___Common_Rust": {
        "title": "Corn Common Rust",
        "crop": "Corn",
        "summary": "A fungal disease that can cause rust-colored spots and reduce plant vigor.",
        "suggestions": [
            "Monitor the crop regularly for new rust symptoms.",
            "Use corn varieties with good resistance where available.",
            "Remove heavily infected plant material after harvest.",
            "Maintain good field management and avoid unnecessary plant stress.",
            "If the disease is severe, consult a local agricultural expert about approved fungicide options."
        ]
    },

    "Corn___Gray_Leaf_Spot": {
        "title": "Corn Gray Leaf Spot",
        "crop": "Corn",
        "summary": "A fungal disease that produces gray or tan lesions on corn leaves.",
        "suggestions": [
            "Use resistant or tolerant corn varieties where available.",
            "Practice crop rotation to reduce disease pressure.",
            "Manage infected crop residue appropriately.",
            "Monitor lower leaves for early symptoms.",
            "For severe outbreaks, consult local agricultural guidance about approved treatments."
        ]
    },

    "Corn___Healthy": {
        "title": "Healthy Corn",
        "crop": "Corn",
        "summary": "The uploaded image appears consistent with a healthy corn leaf.",
        "suggestions": [
            "Continue regular crop monitoring.",
            "Maintain appropriate irrigation and soil nutrition.",
            "Watch for changes in leaf color, spots, or lesions.",
            "Use good field sanitation and crop management practices."
        ]
    },

    "Corn___Northern_Leaf_Blight": {
        "title": "Corn Northern Leaf Blight",
        "crop": "Corn",
        "summary": "A fungal disease associated with elongated lesions on corn leaves.",
        "suggestions": [
            "Use resistant corn varieties where available.",
            "Practice crop rotation.",
            "Manage infected crop residue after harvest.",
            "Inspect fields regularly during humid conditions.",
            "For significant disease pressure, seek local agricultural advice about approved treatments."
        ]
    },

    "Potato___Early_Blight": {
        "title": "Potato Early Blight",
        "crop": "Potato",
        "summary": "A fungal disease that commonly produces dark spots on potato leaves.",
        "suggestions": [
            "Remove or properly manage heavily infected plant material.",
            "Avoid prolonged leaf wetness where possible.",
            "Maintain adequate plant nutrition and avoid plant stress.",
            "Practice crop rotation between potato crops.",
            "For severe disease, consult local agricultural guidance about approved fungicide options."
        ]
    },

    "Potato___Healthy": {
        "title": "Healthy Potato",
        "crop": "Potato",
        "summary": "The uploaded image appears consistent with a healthy potato leaf.",
        "suggestions": [
            "Continue regular inspection of the crop.",
            "Maintain appropriate irrigation and nutrition.",
            "Monitor for early signs of blight or other leaf diseases.",
            "Use healthy planting material and good field sanitation."
        ]
    },

    "Potato___Late_Blight": {
        "title": "Potato Late Blight",
        "crop": "Potato",
        "summary": "A serious disease of potato that can spread rapidly under cool and wet conditions.",
        "suggestions": [
            "Inspect the crop frequently, especially during cool and wet weather.",
            "Remove and properly manage severely infected plant material.",
            "Avoid unnecessary leaf wetness where possible.",
            "Use healthy planting material and appropriate crop rotation.",
            "Because late blight can spread rapidly, seek local agricultural advice promptly for severe cases."
        ]
    },

    "Rice___Brown_Spot": {
        "title": "Rice Brown Spot",
        "crop": "Rice",
        "summary": "A fungal disease that produces brown lesions on rice leaves.",
        "suggestions": [
            "Maintain balanced crop nutrition.",
            "Use healthy, quality seed.",
            "Monitor fields regularly for expanding brown lesions.",
            "Practice appropriate water and field management.",
            "Consult local agricultural guidance if symptoms become widespread."
        ]
    },

    "Rice___Healthy": {
        "title": "Healthy Rice",
        "crop": "Rice",
        "summary": "The uploaded image appears consistent with a healthy rice leaf.",
        "suggestions": [
            "Continue regular field monitoring.",
            "Maintain appropriate water and nutrient management.",
            "Use healthy seed for future planting.",
            "Monitor for unusual spots, discoloration, or lesions."
        ]
    },

    "Rice___Leaf_Blast": {
        "title": "Rice Leaf Blast",
        "crop": "Rice",
        "summary": "A fungal disease that can produce characteristic lesions on rice leaves.",
        "suggestions": [
            "Use rice varieties with suitable resistance where available.",
            "Avoid excessive nitrogen application.",
            "Maintain balanced crop nutrition.",
            "Monitor the field regularly, particularly during favorable weather.",
            "For serious outbreaks, consult local agricultural experts about approved disease-management options."
        ]
    },

    "Rice___Neck_Blast": {
        "title": "Rice Neck Blast",
        "crop": "Rice",
        "summary": "A form of rice blast that affects the neck area of the panicle and can reduce grain production.",
        "suggestions": [
            "Monitor the crop carefully around the flowering stage.",
            "Use resistant varieties where available.",
            "Maintain balanced nitrogen management.",
            "Use healthy seed and good field management practices.",
            "Seek local agricultural guidance promptly when neck blast is suspected."
        ]
    },

    "Wheat___Brown_Rust": {
        "title": "Wheat Brown Rust",
        "crop": "Wheat",
        "summary": "A fungal rust disease that produces brown-orange pustules on wheat leaves.",
        "suggestions": [
            "Monitor the crop regularly for new rust symptoms.",
            "Use rust-resistant wheat varieties where available.",
            "Remove volunteer wheat and manage crop residues appropriately.",
            "Monitor disease development during favorable weather.",
            "Consult local agricultural guidance if disease levels increase significantly."
        ]
    },

    "Wheat___Healthy": {
        "title": "Healthy Wheat",
        "crop": "Wheat",
        "summary": "The uploaded image appears consistent with a healthy wheat leaf.",
        "suggestions": [
            "Continue regular crop monitoring.",
            "Maintain appropriate soil nutrition and irrigation.",
            "Use healthy seed for future crops.",
            "Watch for rust-colored spots or other unusual leaf symptoms."
        ]
    },

    "Wheat___Yellow_Rust": {
        "title": "Wheat Yellow Rust",
        "crop": "Wheat",
        "summary": "A fungal rust disease that commonly produces yellow-orange streaks or pustules on wheat leaves.",
        "suggestions": [
            "Monitor the crop regularly for spreading yellow rust symptoms.",
            "Use resistant wheat varieties where available.",
            "Scout neighboring areas because rust can spread between plants and fields.",
            "Maintain balanced crop nutrition.",
            "For significant outbreaks, consult local agricultural guidance about approved disease-management options."
        ]
    }
}


# ============================================================
# HEADER
# ============================================================

header_left, header_right = st.columns([3, 1])

with header_left:

    st.markdown(
        '<div class="brand">ðŸŒ¿ AgroLens</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="tagline">AI-powered plant health detection</div>',
        unsafe_allow_html=True
    )


with header_right:

    st.write("")


# ============================================================
# HERO
# ============================================================

st.markdown(
    '<div class="hero-title">Detect plant diseases<br>with <span>AI.</span></div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="hero-text">
    Upload a clear image of a plant leaf and AgroLens
    will analyze it using a trained deep-learning model.
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD MODEL
# ============================================================

try:

    model, class_names, transform, device = load_model()

except Exception as error:

    st.error(
        "The trained model could not be loaded."
    )

    st.code(str(error))

    st.stop()


# ============================================================
# UPLOAD
# ============================================================

st.markdown(
    '<div class="section-title">ðŸ“· Upload a leaf image</div>',
    unsafe_allow_html=True
)

selected_crop = st.selectbox(
    "ðŸŒ± Select the crop",
    ["Corn", "Potato", "Rice", "Wheat"]
)

uploaded_file = st.file_uploader(
    "Choose a plant leaf image",
    type=["jpg", "jpeg", "png", "webp"],
    help="Use a clear image where the leaf is visible."
)


# ============================================================
# SUPPORTED PLANTS
# ============================================================

st.markdown(
    '<div class="section-title">ðŸŒ± Supported plants</div>',
    unsafe_allow_html=True
)

plant_columns = st.columns(4)

plants = [
    ("ðŸŒ½", "Corn", "4 conditions"),
    ("ðŸ¥”", "Potato", "3 conditions"),
    ("ðŸŒ¾", "Rice", "4 conditions"),
    ("ðŸŒ¾", "Wheat", "3 conditions")
]

for column, plant in zip(plant_columns, plants):

    icon, name, conditions = plant

    with column:

        st.markdown(
            f"""
            <div class="card">
                <div class="card-icon">{icon}</div>
                <div class="card-title">{name}</div>
                <div class="card-subtitle">{conditions}</div>
            </div>
            """,
            unsafe_allow_html=True
        )


# ============================================================
# ANALYSIS
# ============================================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.markdown(
        '<div class="section-title">ðŸ”Ž Analysis</div>',
        unsafe_allow_html=True
    )

    image_column, result_column = st.columns(
        [1.1, 0.9],
        gap="large"
    )

    with image_column:

        st.image(
            image,
            caption="Uploaded leaf",
            width="stretch"
        )


    with result_column:

        with st.spinner("Analyzing the leaf..."):

            label, confidence, alternatives = predict(
                image,
                model,
                transform,
                class_names,
                device,
                selected_crop
            )

        readable = readable_name(label)

        st.markdown(
            '<div class="result-box">',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="result-label">Predicted condition</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f'<div class="result-name">{readable}</div>',
            unsafe_allow_html=True
        )

        st.divider()

        st.markdown(
            '<div class="result-label">Model confidence</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f'<div class="confidence">{confidence:.1f}%</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )

    if confidence >= 85:
      st.info(
        "This is the model's strongest prediction among the selected crop's diseases. "
        "The confidence score does not guarantee an accurate diagnosis."
    )

    elif confidence >= 65:
      st.warning(
        "The model shows some uncertainty between possible conditions. "
        "A clearer leaf image may improve the result."
    )

    else:
      st.warning(
        "The model is uncertain about this prediction. "
        "Please upload a clear image showing the affected leaf."
    )
    # ====================================================
    # ALTERNATIVE PREDICTIONS
    # ====================================================

    st.markdown(
            '<div class="result-label" style="margin-top:22px;">'
            'OTHER POSSIBLE PREDICTIONS'
            '</div>',
            unsafe_allow_html=True
        )

    for alt_label, alt_confidence in alternatives:

            st.markdown(
                f"""
                <div style="
                    background:#17231c;
                    border:1px solid #2d4635;
                    border-radius:10px;
                    padding:12px 15px;
                    margin:7px 0;
                    color:#dcebe1;
                    font-size:14px;
                ">
                    <strong>{readable_name(alt_label)}</strong>
                    <span style="
                        float:right;
                        color:#72c88a;
                        font-weight:700;
                    ">
                        {alt_confidence:.1f}%
                    </span>
                </div>
                """,
                unsafe_allow_html=True
            )

    # ========================================================
    # DISEASE SUGGESTIONS
    # ========================================================

    info = DISEASE_INFO.get(label)

    if info:

        st.markdown(
            '<div class="section-title">ðŸ’¡ Recommended next steps</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="result-box">
                <div class="result-label">ABOUT THIS CONDITION</div>
                <div style="
                    color:#dcebe1;
                    font-size:15px;
                    line-height:1.6;
                    margin-top:8px;
                    margin-bottom:18px;
                ">
                    {info["summary"]}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        for suggestion in info["suggestions"]:

            st.markdown(
                f"""
                <div style="
                    background:#17231c;
                    border:1px solid #2d4635;
                    border-radius:10px;
                    padding:12px 15px;
                    margin:7px 0;
                    color:#cbdacf;
                    font-size:14px;
                ">
                    âœ“ &nbsp; {suggestion}
                </div>
                """,
                unsafe_allow_html=True
            )

# ============================================================
# MODEL INFORMATION
# ============================================================

st.markdown(
    '<div class="section-title">ðŸ“Š Model overview</div>',
    unsafe_allow_html=True
)

stat_columns = st.columns(4)

statistics = [
    ("14", "Disease classes"),
    ("4", "Plant types"),
    ("10,000", "Dataset images"),
    ("93.1%", "Test accuracy")
]

for column, (number, description) in zip(
    stat_columns,
    statistics
):

    with column:

        st.metric(
            label=description,
            value=number
        )


# ============================================================
# HOW IT WORKS
# ============================================================

st.markdown(
    '<div class="section-title">âš™ï¸ How AgroLens works</div>',
    unsafe_allow_html=True
)

steps = st.columns(3)

with steps[0]:

    st.markdown("### 01 Â· Upload")

    st.write(
        "Upload a clear photograph of a plant leaf."
    )


with steps[1]:

    st.markdown("### 02 Â· Analyze")

    st.write(
        "The trained deep-learning model analyzes the image."
    )


with steps[2]:

    st.markdown("### 03 Â· Predict")

    st.write(
        "AgroLens identifies the most likely condition."
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
    AgroLens Â· AI-assisted plant health detection<br>
    Built with Python, PyTorch and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
