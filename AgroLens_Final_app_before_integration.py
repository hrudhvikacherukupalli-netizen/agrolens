import textwrap
import csv
import io
import re
from xml.sax.saxutils import escape as xml_escape
from datetime import datetime
from html import escape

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
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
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

    device = torch.device("cpu")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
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

    return label.replace("___", " — ").replace("_", " ")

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



# AGROLENS GARDEN — FOUR-PAGE FARMER-FIRST EXPERIENCE
st.markdown("""<style>
.stApp {background:radial-gradient(ellipse at 90% 0%,#153a2d 0%,#0b1714 42%,#08120f 100%) !important;color:#e9f6ed !important;}
.block-container {max-width:1180px;padding-top:1.5rem;padding-bottom:3rem;}
[data-testid="stSidebar"] {background:#101f1a !important;border-right:1px solid #294639;}
[data-testid="stSidebar"] * {color:#e1f1e6 !important;}
.stMarkdown,.stMarkdown p,.stMarkdown h1,.stMarkdown h2,.stMarkdown h3,.stMarkdown h4,
.stCaption, label, [data-testid="stWidgetLabel"] * {color:#e4f1e8 !important;}
.stButton>button {background:#247a54 !important;color:white !important;border:1px solid #3b956b !important;border-radius:13px !important;padding:.65rem 1.4rem !important;font-weight:700;}
.stButton>button:hover {background:#319766 !important;}
[data-testid="stFileUploader"] {background:#14251e !important;border:2px dashed #4a8060 !important;border-radius:18px !important;}
[data-testid="stFileUploader"] * {color:#e0f1e5 !important;}
[data-testid="stExpander"] {background:#15261f;border:1px solid #294638;border-radius:14px;}
[data-testid="stAlert"] {border-radius:14px;}
[data-testid="stMetric"] {background:#15261f !important;border:1px solid #294638 !important;}
[data-testid="stMetric"] * {color:#e5f3e9 !important;}
[data-testid="stChatMessage"] {background:#14261e;border:1px solid #294638;border-radius:16px;margin-bottom:8px;}
[data-testid="stChatInput"] {background:#14261e;}
.hero-new {background:linear-gradient(115deg,rgba(8,43,31,.96),rgba(27,100,66,.88)),radial-gradient(circle at 90% 20%,#5cc58c,transparent 50%);border:1px solid #356e50;border-radius:28px;padding:50px 45px;margin:12px 0 28px;color:white;box-shadow:0 16px 45px #0005;}
.hero-new h1 {font-size:clamp(32px,5vw,55px);color:#fff !important;line-height:1.12;margin:12px 0;letter-spacing:-1px;}
.hero-new p {color:#dcf5e4 !important;font-size:17px;max-width:600px;line-height:1.6;}
.eyebrow {font-size:12px;letter-spacing:2px;font-weight:800;color:#9be1b5;}
.tile {background:linear-gradient(140deg,#1a3026,#12231c);border:1px solid #31533f;border-radius:21px;padding:25px 22px;min-height:168px;box-shadow:0 6px 25px #0003;margin:7px 0;}
.tile h3 {font-size:20px;margin:10px 0 6px;color:#e4f5e9 !important;}
.tile p {font-size:14px;color:#a9c7b2 !important;line-height:1.55;}
.result-tile {background:#172a21;border:1px solid #31533f;border-radius:20px;padding:25px;margin:12px 0;box-shadow:0 6px 25px #0003;}
.result-tile .big {font-size:27px;font-weight:800;color:#9be8b4;}
.result-tile .small {font-size:12px;color:#b0cbb9;letter-spacing:1px;font-weight:800;}
.footer-new {text-align:center;color:#a2b9a9;font-size:12px;margin:35px 0;}
</style>""", unsafe_allow_html=True)


st.markdown("""<style>
.stApp {background:radial-gradient(ellipse at 85% 0%,#1b4632 0%,transparent 42%),radial-gradient(ellipse at 0% 55%,#122d22 0%,transparent 38%),#081610 !important;}
.block-container {max-width:1240px !important;padding-top:1.1rem !important;}
.living-header {display:flex;align-items:center;gap:13px;padding:7px 0 20px;}
.living-logo {display:grid;place-items:center;width:46px;height:46px;border-radius:15px;background:linear-gradient(135deg,#b8f0a6,#55a87c);color:#103222;font-size:32px;box-shadow:0 0 26px #72d99b40;}
.living-header strong {font-size:26px;letter-spacing:-1px;color:#f4fff2;}
.living-header small {display:block;font-size:9px;letter-spacing:2px;color:#a9c8b2;font-weight:700;}
.living-status {margin-left:auto;background:#163225;border:1px solid #3b684c;border-radius:30px;padding:10px 15px;font-size:10px;letter-spacing:1px;color:#c6e5cd;font-weight:800;}
.living-rule {border-bottom:1px solid #31513e;margin:12px 0 24px;}
.stButton>button[kind="secondary"] {background:#142b21 !important;color:#e5f4e6 !important;border:1px solid #355742 !important;}
.stButton>button[kind="primary"] {background:linear-gradient(110deg,#319766,#277a54) !important;border:1px solid #71bd8d !important;}
.stButton>button {transition:transform .15s ease,filter .15s ease;}
.stButton>button:hover {transform:translateY(-2px);filter:brightness(1.08);}
.living-hero {position:relative;display:grid;grid-template-columns:1.2fr 1fr;min-height:360px;overflow:hidden;border:1px solid #4b825e;border-radius:28px;background:radial-gradient(circle at 86% 42%,#307b52,transparent 43%),linear-gradient(110deg,#1b402e,#0c241b);box-shadow:0 25px 60px #0005;}
.living-copy {z-index:2;padding:48px 15px 38px 45px;}
.living-eyebrow {font-size:11px;letter-spacing:2px;color:#b9e7b5;font-weight:800;}
.living-hero h1 {font-size:clamp(36px,4.7vw,64px);line-height:1.08;letter-spacing:-2px;margin:20px 0;color:#f6fff4 !important;}
.living-hero h1 em {font-style:normal;color:#b8eda9;}
.living-hero p {font-size:16px;line-height:1.75;color:#c7e1ce !important;max-width:480px;}
.living-tags {display:flex;gap:9px;flex-wrap:wrap;margin-top:20px;}
.living-tags span {font-size:11px;color:#e4f8e5;border:1px solid #569668;border-radius:30px;padding:7px 10px;background:#255b413b;}
.living-art {position:relative;min-height:300px;overflow:hidden;}
.living-orbit {position:absolute;top:18px;left:10%;width:320px;height:320px;border:1px dashed #b0edb64a;border-radius:50%;box-shadow:0 0 0 38px #b0edb609;}
.living-leaf {position:absolute;left:29%;top:40px;width:190px;height:250px;border-radius:7% 85% 10% 82%;transform:rotate(-31deg);background:linear-gradient(130deg,#c6f9a7,#6acb8c 50%,#2a7854);box-shadow:inset 12px 13px 32px #efffd661,15px 25px 70px #0008,0 0 55px #a0e8a739;}
.living-leaf:after {content:"";position:absolute;top:14%;left:47%;width:3px;height:79%;background:#e3ffd1a6;transform:rotate(-38deg);border-radius:5px;}
.living-float {position:absolute;border:1px solid #76b88d88;border-radius:13px;padding:12px 15px;background:#0e271ee8;color:#dcf8df;font-size:10px;font-weight:800;letter-spacing:1px;box-shadow:0 10px 25px #0005;}
.living-float.top {top:52px;right:15px;}.living-float.bottom {bottom:35px;left:8px;}
.living-section {margin:40px 0 18px;}.living-section small {font-size:10px;letter-spacing:2px;color:#9fe1aa;font-weight:800;}.living-section h2 {font-size:clamp(23px,3vw,32px);letter-spacing:-.7px;color:#f0fff0 !important;margin:9px 0;}.living-section p {color:#a8c4b2 !important;}
.living-feature {min-height:172px;padding:23px 25px 18px;margin:10px 0 0;border:1px solid #42624c;border-radius:22px;background:linear-gradient(135deg,#1c3829,#13271e);box-shadow:0 8px 25px #0002;}
.living-feature-top {display:flex;justify-content:space-between;align-items:center;color:#a7c4af;font-size:10px;letter-spacing:1.5px;font-weight:800;}.living-feature-top span:last-child {font-size:32px;}
.living-feature h3 {font-size:23px;color:#f0fff0 !important;margin:14px 0 7px;}.living-feature p {font-size:13px;line-height:1.6;color:#b8d0be !important;}
.living-crop {display:flex;flex-direction:column;align-items:center;gap:10px;background:linear-gradient(145deg,#1b392a,#10251b);border:1px solid #365b43;border-radius:20px;padding:24px 8px;margin-bottom:14px;}.living-crop span {font-size:40px;}.living-crop strong {font-size:16px;color:#e8f7e8;}
@media(max-width:780px){.living-status{display:none;}.living-hero{grid-template-columns:1fr;}.living-copy{padding:29px 25px 15px;}.living-art{min-height:150px;}.living-leaf{width:105px;height:135px;top:0;left:45%;}.living-orbit{top:-100px;left:25%;}.living-float.top{top:8px;}.living-float.bottom{bottom:8px;}}
@media(prefers-reduced-motion:reduce){*{transition:none !important;animation:none !important;}}
</style>""",unsafe_allow_html=True)

@st.cache_resource
def get_app_model():
    return load_model()

try:
    model, class_names, transform, device = get_app_model()
except Exception as error:
    st.error("The saved AgroLens model could not be loaded.")
    st.code(str(error))
    st.stop()

if "assessments" not in st.session_state:
    st.session_state.assessments = []
if "latest" not in st.session_state:
    st.session_state.latest = None
if "chat" not in st.session_state:
    st.session_state.chat = []
if "page" not in st.session_state:
    st.session_state.page = "Home"

NAV = [("⌂ Home", "Home"), ("◎ Scan", "Scan Plant"), ("✓ Care Plan", "My Care Plan"),
       ("✦ Companion", "Crop Companion"), ("▦ Toolkit", "Farmer's Toolkit"), ("ⓘ About", "Learn & About")]
def navigate(destination):
    st.session_state.page = destination
    st.rerun()
# Keep a minimal optional sidebar for accessibility, but use the floating dock
# as the primary navigation. All existing pages and feature state remain intact.
with st.sidebar:
    st.markdown("## 🌿 AgroLens")
    st.caption("INTELLIGENCE FOR EVERY LEAF")
    st.write("Use the floating navigation dock at the bottom to move between tools.")
    if st.button("About AgroLens", key="sidebar_about", use_container_width=True):
        navigate("Learn & About")
    st.caption("Educational screening, not a diagnosis.")

st.markdown('''<div class="living-header"><div class="living-logo">✳</div><div><strong>AgroLens<span style="color:#b5eda5">.</span></strong><small>INTELLIGENCE FOR EVERY LEAF</small></div><div class="living-status">● &nbsp; YOUR DIGITAL FARM COMPANION</div></div>''', unsafe_allow_html=True)

st.markdown("""<style>
/* Center content in both sidebar states, and give the dock room to breathe. */
[data-testid="stAppViewContainer"] > .main,
[data-testid="stAppViewContainer"] [data-testid="stMain"] {
    width: 100% !important; min-width: 0 !important; flex: 1 1 auto !important;
}
[data-testid="stMainBlockContainer"],
[data-testid="stMain"] .block-container,
.main .block-container {
    width: min(100%, 1200px) !important;
    max-width: 1200px !important;
    margin-left: auto !important;
    margin-right: auto !important;
    padding-left: clamp(18px, 3vw, 42px) !important;
    padding-right: clamp(18px, 3vw, 42px) !important;
    padding-bottom: 40px !important;
}
/* Avoid reserving a sidebar-sized column when the sidebar is collapsed. */
[data-testid="stSidebar"][aria-expanded="false"] {
    min-width: 0 !important; width: 0 !important;
}
[data-testid="stSidebarCollapsedControl"] {opacity:.48;}
/* Bottom navigation in document flow: it never obscures the page. */
.st-key-agrolens_bottom_dock {
    position: relative !important;
    left: auto !important;
    bottom: auto !important;
    transform: none !important;
    z-index: 1 !important;
    width: min(910px, 100%) !important;
    padding: 9px 12px !important;
    margin: 24px auto 12px auto !important;
    background: linear-gradient(120deg, rgba(15,43,30,.97), rgba(12,32,24,.98)) !important;
    border: 1px solid rgba(157,226,169,.34) !important;
    border-radius: 24px !important;
    box-shadow: 0 18px 55px #000b, 0 0 34px #60d99b15 !important;
    backdrop-filter: blur(18px);
}
.st-key-agrolens_bottom_dock [data-testid="stHorizontalBlock"] {align-items:center;gap:8px !important;}
.st-key-agrolens_bottom_dock .stButton button {
    min-height: 46px !important; border-radius: 15px !important;
    font-size: 12px !important; font-weight: 750 !important;
    white-space: nowrap !important;
}
.st-key-agrolens_bottom_dock .stButton button[kind="primary"] {
    background: linear-gradient(115deg,#82d6a0,#49a774) !important;
    color: #0b2618 !important; border-color:#b0edb5 !important;
    box-shadow:0 0 18px #82d6a033 !important;
}
@media(max-width:680px){
 .st-key-agrolens_bottom_dock {bottom:auto !important;width:100% !important;padding:8px 5px !important;border-radius:18px !important;}
 .st-key-agrolens_bottom_dock [data-testid="stHorizontalBlock"] {gap:2px !important;flex-wrap:nowrap !important;}
 .st-key-agrolens_bottom_dock [data-testid="column"] {min-width:0 !important;flex:1 1 0 !important;}
 .st-key-agrolens_bottom_dock .stButton button {min-height:43px !important;padding:5px 2px !important;font-size:9px !important;letter-spacing:-.3px !important;}
 [data-testid="stMainBlockContainer"] {padding-bottom:28px !important;}
}
</style>""", unsafe_allow_html=True)



def assessment(image, crop):
    label, confidence, alternatives = predict(image, model, transform, class_names, device, crop)
    gap = confidence - (alternatives[0][1] if alternatives else 0)
    return {"label":label,"confidence":confidence,"alternatives":alternatives,
            "uncertain":confidence < 70 or gap < 20}


def show_result(result):
    label=result["label"]
    st.markdown(f'<div class="result-tile"><div class="small">MOST LIKELY CONDITION</div><div class="big">{escape(readable_name(label))}</div><p style="color:#b4d0bd">Model score: <b>{result["confidence"]:.1f}%</b></p></div>',unsafe_allow_html=True)
    if result["uncertain"]:
        st.warning("⚠️ This result needs a second look. The model has a low top score or close alternatives. Try another photo and consider expert advice.")
    else:
        st.info("The model favors this condition. Even a high score cannot guarantee a correct diagnosis.")
    st.markdown("**Other possible conditions**")
    st.progress(result["confidence"]/100,text=f'{readable_name(label)} · {result["confidence"]:.1f}%')
    for alt,score in result["alternatives"]:
        st.progress(score/100,text=f'{readable_name(alt)} · {score:.1f}%')
    info=DISEASE_INFO.get(label)
    if info:
        st.markdown("### 🌱 What you can do")
        st.write(info["summary"])
        for tip in info["suggestions"]:
            st.markdown("- "+tip)


def make_summary(crop,items,summary):
    lines=["AGROLENS — PLANT HEALTH SUMMARY",datetime.now().strftime("%d %B %Y, %I:%M %p"),
           "Crop: "+crop,"Images: "+str(len(items)),"",summary,""]
    for item in items:
        r=item["result"]
        lines += [f'{item["filename"]}: {readable_name(r["label"])} ({r["confidence"]:.1f}% model score)']
    lines += ["","Results are screening estimates, not confirmed diagnoses.",
              "If results conflict or symptoms spread, consult a local agricultural expert."]
    return "\n".join(lines)


def pdf_styles():
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name="AgroTitle",parent=styles["Title"],fontSize=23,leading=29,textColor=colors.HexColor("#15583b"),spaceAfter=15))
    styles.add(ParagraphStyle(name="AgroHeading",parent=styles["Heading2"],textColor=colors.HexColor("#15583b"),spaceBefore=13,spaceAfter=7))
    styles.add(ParagraphStyle(name="AgroBody",parent=styles["BodyText"],fontSize=10,leading=15,spaceAfter=7))
    styles.add(ParagraphStyle(name="AgroSmall",parent=styles["BodyText"],fontSize=8,leading=12,textColor=colors.HexColor("#526358"),spaceAfter=7))
    return styles


def pdf_document(story):
    from reportlab.platypus import SimpleDocTemplate
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    buf=io.BytesIO()
    doc=SimpleDocTemplate(buf,pagesize=A4,rightMargin=19*mm,leftMargin=19*mm,topMargin=19*mm,bottomMargin=19*mm,
                          title="AgroLens Crop Health Report")
    doc.build(story)
    return buf.getvalue()


def checklist_pdf(plan):
    from reportlab.platypus import Paragraph, Spacer
    from reportlab.lib.units import mm
    styles=pdf_styles()
    story=[Paragraph("AgroLens | Field Observation Checklist",styles["AgroTitle"]),
           Paragraph(datetime.now().strftime("Prepared %d %B %Y"),styles["AgroSmall"])]
    for line in plan.splitlines():
        line=line.strip()
        if not line: continue
        if line.startswith("### "):
            story.append(Paragraph(xml_escape(line[4:]),styles["AgroHeading"]))
        else:
            clean=re.sub(r"\*\*(.*?)\*\*",r"\1",line).strip("*")
            story.append(Paragraph(xml_escape(clean),styles["AgroBody"]))
    story.append(Spacer(1,5*mm))
    story.append(Paragraph("This is an observation aid, not a diagnosis or treatment prescription.",styles["AgroSmall"]))
    return pdf_document(story)


def expert_report_pdf(latest, observations):
    from reportlab.platypus import Paragraph, Spacer, Image as PDFImage, KeepTogether
    from reportlab.lib.units import mm
    styles=pdf_styles()
    story=[Paragraph("AgroLens | Crop Health Assessment",styles["AgroTitle"]),
           Paragraph("Report prepared: "+datetime.now().strftime("%d %B %Y, %I:%M %p"),styles["AgroSmall"]),
           Paragraph("For discussion with an agricultural expert - not a confirmed diagnosis.",styles["AgroBody"]),
           Paragraph("Crop: "+xml_escape(latest["crop"])+" | Photos reviewed: "+str(len(latest["results"])),styles["AgroBody"]),
           Paragraph("Assessment summary",styles["AgroHeading"]),
           Paragraph(xml_escape(latest["summary"]),styles["AgroBody"]),
           Paragraph("Field observations supplied by user",styles["AgroHeading"])]
    for title,key in [("Observed extent", "extent"),("Symptoms first noticed", "onset"),("Location / field reference", "location"),("Additional notes", "notes")]:
        story.append(Paragraph("<b>"+title+":</b> "+xml_escape(observations.get(key) or "Not provided"),styles["AgroBody"]))
    story.append(Paragraph("Severity assessment",styles["AgroHeading"]))
    story.append(Paragraph("<b>AI-estimated disease severity: Not available.</b> AgroLens classifies image appearance; it does not measure infected leaf area, field-wide disease severity, or disease progression. The user-reported extent above is not a verified severity grade.",styles["AgroBody"]))
    for i,item in enumerate(latest["results"],1):
        result=item["result"]
        story.append(Paragraph("Photo "+str(i)+" - "+xml_escape(item["filename"]),styles["AgroHeading"]))
        photo=item["image"].copy()
        photo.thumbnail((950,750))
        imgbytes=io.BytesIO()
        photo.save(imgbytes,format="JPEG",quality=82)
        imgbytes.seek(0)
        w,h=photo.size
        scale=min(145*mm/w,83*mm/h)
        story.append(PDFImage(imgbytes,width=w*scale,height=h*scale))
        story.append(Spacer(1,3*mm))
        story.append(Paragraph("<b>Top image classification:</b> "+xml_escape(readable_name(result["label"]))+f' ({result["confidence"]:.1f}% model score)',styles["AgroBody"]))
        alternatives=", ".join(f'{readable_name(name)} ({score:.1f}%)' for name,score in result["alternatives"])
        story.append(Paragraph("<b>Other possible conditions:</b> "+xml_escape(alternatives or "None"),styles["AgroBody"]))
        story.append(Paragraph("<b>Uncertainty flag:</b> "+("Yes - review recommended" if result["uncertain"] else "No threshold triggered; prediction still not guaranteed"),styles["AgroBody"]))
        info=DISEASE_INFO.get(result["label"])
        if info:
            story.append(Paragraph("<b>About this possible condition:</b> "+xml_escape(info["summary"]),styles["AgroBody"]))
            story.append(Paragraph("<b>General observation and care suggestions:</b>",styles["AgroBody"]))
            for tip in info["suggestions"]:
                story.append(Paragraph("- "+xml_escape(tip),styles["AgroBody"]))
    story.append(Paragraph("Questions for the agricultural expert",styles["AgroHeading"]))
    for q in ["Do the visible symptoms match the AI-suggested condition?", "What other diseases or non-disease causes should be ruled out?", "How should actual disease severity and field spread be assessed?", "What locally appropriate follow-up or management is recommended?"]:
        story.append(Paragraph("- "+xml_escape(q),styles["AgroBody"]))
    story.append(Paragraph("Important limitations",styles["AgroHeading"]))
    story.append(Paragraph("Model scores are relative to the selected crop's supported classes and are not calibrated probabilities of correctness. The model cannot confirm a disease, estimate severity, or assess the whole field from these photos. Consult a qualified agricultural expert before treatment decisions.",styles["AgroSmall"]))
    return pdf_document(story)


# Optional online voice services. Text chat remains available without them.
VOICE_LANGUAGES = {
    "English": ("en-IN", "en"),
    "Hindi / हिन्दी": ("hi-IN", "hi"),
    "Kannada / ಕನ್ನಡ": ("kn-IN", "kn"),
    "Tamil / தமிழ்": ("ta-IN", "ta"),
    "Telugu / తెలుగు": ("te-IN", "te"),
}


def transcribe_crop_audio(audio_bytes, locale):
    import speech_recognition as sr
    recognizer = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
        audio = recognizer.record(source)
    return recognizer.recognize_google(audio, language=locale)


def translate_crop_text(text, source, target):
    if source == target:
        return text
    from deep_translator import GoogleTranslator
    return GoogleTranslator(source=source, target=target).translate(text)


def speak_crop_answer(text, language):
    from gtts import gTTS
    # Remove Markdown punctuation so it isn't spoken as formatting.
    plain = re.sub(r"[*#`]+", "", text)
    output = io.BytesIO()
    gTTS(text=plain[:4500], lang=language, slow=False).write_to_fp(output)
    return output.getvalue()


# Offline recognition for common Hindi crop questions. Other languages use online translation.
CROP_ALIASES = {
    "Wheat": ("wheat", "गेहूं", "गेहूँ", "गेंहू", "गेहु", "ಗೋಧಿ", "கோதுமை", "గోధుమ"),
    "Rice": ("rice", "paddy", "धान", "चावल", "भात", "ಅಕ್ಕಿ", "நெல்", "వరి", "బియ్యం"),
    "Corn": ("corn", "maize", "मक्का", "मकई", "ಜೋಳ", "மக்காச்சோளம்", "మొక్కజొన్న"),
    "Potato": ("potato", "आलू", "ಆಲೂಗಡ್ಡೆ", "உருளைக்கிழங்கு", "బంగాళాదుంప"),
}

HINDI_DISEASE_ALIASES = {
    "Wheat___Yellow_Rust": ("पीला रतुआ", "पीले रतुए", "पीला रस्ट", "पीली रतुआ", "धारीदार रतुआ"),
    "Wheat___Brown_Rust": ("भूरा रतुआ", "भूरे रतुए", "भूरा रस्ट", "पत्ती रतुआ"),
    "Rice___Brown_Spot": ("भूरा धब्बा", "भूरे धब्बे"),
    "Rice___Leaf_Blast": ("पत्ती ब्लास्ट", "लीफ ब्लास्ट"),
    "Rice___Neck_Blast": ("नेक ब्लास्ट", "गर्दन ब्लास्ट"),
    "Potato___Early_Blight": ("अगेती झुलसा",),
    "Potato___Late_Blight": ("पछेती झुलसा",),
}


def crop_from_question(question):
    q = question.casefold()
    for crop, aliases in CROP_ALIASES.items():
        if any(re.search(r"(?<![\w])" + re.escape(a) + r"(?![\w])", q) for a in aliases):
            return crop
    return None


def hindi_local_answer(question, crop, chosen, latest):
    """Small, deliberately limited Hindi fallback when translation is unavailable."""
    q = question.casefold()
    explicit = next((key for key, names in HINDI_DISEASE_ALIASES.items()
                     if any(name in q for name in names)), None)
    key = explicit or (chosen if chosen in DISEASE_INFO and DISEASE_INFO[chosen]["crop"] == crop else None)
    if not key and latest and latest["crop"] == crop and latest["results"]:
        key = latest["results"][0]["result"]["label"]
    if not key:
        return (f"आपने {crop} के बारे में पूछा है। कृपया रोग का नाम बताएं या पहले पत्ती की तस्वीर स्कैन करें। "
                "यह ऐप केवल सामान्य जानकारी देता है, पक्की जांच नहीं।")
    is_care = any(x in q for x in ("क्या करना", "उपाय", "बचाव", "इलाज", "रोकथाम", "नियंत्रण", "देखभाल", "कैसे बच"))
    if key == "Wheat___Yellow_Rust":
        if is_care:
            return ("**गेहूं का पीला रतुआ — सामान्य देखभाल**\n\n"
                    "- खेत में पीली धारियों और रोग के फैलाव की नियमित जांच करें।\n"
                    "- उपलब्ध होने पर रोग-प्रतिरोधी गेहूं की किस्में चुनें।\n"
                    "- आसपास के पौधों में भी लक्षण देखें।\n"
                    "- फसल को संतुलित पोषण दें।\n"
                    "- अधिक फैलाव होने पर स्थानीय कृषि विशेषज्ञ से अनुमोदित उपाय पूछें।\n\n"
                    "**ध्यान दें:** केवल तस्वीर या चैट से रोग की पुष्टि नहीं होती।")
        return ("**गेहूं का पीला रतुआ — लक्षण**\n\n"
                "पत्तियों पर पीले या नारंगी रंग के छोटे फफोले या लंबी समानांतर धारियां दिखाई दे सकती हैं। "
                "भूरे रतुए में धब्बे अक्सर अधिक बिखरे हुए होते हैं।\n\n"
                "**ध्यान दें:** AgroLens कभी-कभी पीले रतुए को भूरे रतुए के रूप में पहचान सकता है। "
                "यह सामान्य जानकारी है, पक्का निदान नहीं।")
    if key == "Wheat___Brown_Rust":
        if is_care:
            return ("**गेहूं का भूरा रतुआ — सामान्य देखभाल**\n\n"
                    "खेत की नियमित जांच करें, उपलब्ध होने पर प्रतिरोधी किस्में चुनें, "
                    "और रोग बढ़ने पर स्थानीय कृषि विशेषज्ञ से सलाह लें। बिना पुष्टि के दवा न चुनें।")
        return ("**गेहूं का भूरा रतुआ — लक्षण**\n\n"
                "गेहूं की पत्तियों पर बिखरे हुए भूरे-नारंगी फफोले दिख सकते हैं। "
                "पीले रतुए से भ्रम संभव है; विशेषज्ञ से पुष्टि करें।")
    info = DISEASE_INFO[key]
    return (f"**{info['title']}** के बारे में मेरे पास सीमित हिंदी जानकारी है। "
            "सामान्य सलाह: लक्षणों की तस्वीर लें, कई पौधों की जांच करें, "
            "और समस्या बढ़ने पर स्थानीय कृषि विशेषज्ञ से संपर्क करें। "
            "सटीक जानकारी के लिए अंग्रेज़ी में पूछें या इंटरनेट उपलब्ध होने पर फिर प्रयास करें।")


def answer_in_language(question, language_code):
    """Return (displayed question, displayed answer, English answer for reference, notice)."""
    crop = crop_from_question(question) or st.session_state.get("advisor_crop", "Rice")
    latest = st.session_state.get("latest")
    chosen = st.session_state.get("advisor_condition", "Choose a condition")
    if language_code == "hi" and re.search(r"[\u0900-\u097f]", question):
        # Built-in Hindi answers avoid depending on a rate-limited translation endpoint.
        answer = hindi_local_answer(question, crop, chosen, latest)
        return question, answer, None, "Using built-in Hindi guidance for common crop questions."
    if language_code != "en":
        try:
            english_question = translate_crop_text(question, language_code, "en")
        except Exception as err:
            return question, None, None, ("Translation service is unavailable or rate-limited. "
                                           "Your question was saved; please try again later or use English. "
                                           f"({type(err).__name__})")
    else:
        english_question = question
    english_answer = companion_answer(english_question)
    if language_code == "en":
        return question, english_answer, english_answer, None
    try:
        translated_answer = translate_crop_text(english_answer, "en", language_code)
        return question, translated_answer, english_answer, None
    except Exception as err:
        return question, english_answer, english_answer, ("Translation of the reply is unavailable. "
                                                          "Showing the English answer, clearly labeled. "
                                                          f"({type(err).__name__})")


def companion_answer(question):
    """Conservative offline FAQ assistant, grounded in selected crop/condition and scan."""
    q = re.sub(r"\s+", " ", question.lower()).strip()
    crop = crop_from_question(question) or st.session_state.get("advisor_crop", "Rice")
    latest = st.session_state.get("latest")
    chosen = st.session_state.get("advisor_condition", "Choose a condition")
    crop_labels = [k for k in DISEASE_INFO if k.startswith(crop + "___")]
    if chosen not in crop_labels:
        chosen = "Choose a condition"

    # Explicit disease names in the question take precedence over the dropdown.
    # Longer names first avoids partial-name collisions.
    explicit = []
    for key in DISEASE_INFO:
        condition = key.split("___", 1)[1].replace("_", " ").lower()
        full = readable_name(key).lower().replace(" — ", " ")
        if full in q or (condition in q and key.startswith(crop + "___")):
            explicit.append(key)
    key = max(explicit, key=len) if explicit else None
    if not key and chosen in crop_labels:
        key = chosen
    if not key and latest and latest["crop"] == crop and latest["results"]:
        key = latest["results"][0]["result"]["label"]

    def has(*phrases):
        return any(phrase in q for phrase in phrases)

    if not q:
        return "Please enter a question about your crop or its symptoms."
    if has("hello", "hi there", "hey", "good morning"):
        return f"Hello! I'm ready to help with **{crop}**. Select a condition or scan a leaf, then ask about symptoms, prevention, or next steps."
    if has("compare", "disagree", "different results", "agreement"):
        if not latest or latest["crop"] != crop:
            return f"I don't have a recent **{crop}** multi-photo scan to compare. Scan multiple {crop.lower()} leaves first."
        labels = [readable_name(x["result"]["label"]) for x in latest["results"]]
        return (f"Your last **{crop}** scan includes **{len(labels)}** photo(s) and **{len(set(labels))}** different top classification(s). "
                + latest["summary"] + "\n\nAgreement does not confirm a diagnosis.")
    if has("my scan", "last scan", "my result", "my prediction", "what did you detect", "what was detected"):
        if not latest:
            return "You haven't scanned a crop yet. Open **Scan Plant** and take or upload a photograph."
        if latest["crop"] != crop:
            return f"Your most recent scan was **{latest['crop']}**, but you selected **{crop}** here. Change the crop selector to discuss that scan."
        parts = [f"- {readable_name(x['result']['label'])}: {x['result']['confidence']:.1f}% model score" for x in latest["results"]]
        return "**Your latest scan:**\n" + "\n".join(parts) + "\n\n" + latest["summary"] + "\n\nThese are not confirmed diagnoses."
    if has("confidence", "accuracy", "certain", "how sure", "reliable", "trust", "probability"):
        return ("The displayed score ranks supported conditions for the selected crop. It is **not a calibrated probability that the diagnosis is correct**. "
                "The model scored **93.1%** on its original test set but has made confident mistakes on unfamiliar photos, especially Wheat Yellow Rust. "
                "For important decisions, verify symptoms with a local agricultural expert.")
    if has("photo", "picture", "upload", "camera", "blurry", "take a photo"):
        return "Take a sharp photo in even daylight, showing the affected leaf and a close-up of symptoms. You can use **Take a photo** or **Upload photos** on the Scan Plant page."
    if has("spreading", "urgent", "severe", "quickly", "emergency"):
        return "Inspect several plants, record when symptoms appeared, and contact a local agricultural extension officer promptly if the problem is spreading. A photograph alone cannot establish severity or prescribe treatment."
    if has("fertilizer", "fertiliser", "pesticide", "fungicide", "dosage", "dose", "chemical", "spray", "medicine"):
        return ("I can't recommend a specific chemical, dose, or spray schedule from this information. "
                "The correct choice depends on a verified diagnosis, local approvals, crop stage, and field conditions. Consult a local agricultural specialist and follow product labels.")
    if has("weather", "temperature", "rain forecast", "humidity today", "tomorrow"):
        return "I don't have live weather data. Check a local weather service and note recent rainfall and humidity when discussing crop symptoms with an expert."

    if has("yellow rust", "stripe rust") and crop == "Wheat" and not key:
        key = "Wheat___Yellow_Rust"
    if has("brown rust", "leaf rust") and crop == "Wheat" and not key:
        key = "Wheat___Brown_Rust"

    if has("difference between", "difference", "distinguish", "versus", " vs ") and crop == "Wheat" and has("rust"):
        return ("**Wheat Yellow Rust** often forms yellow-orange pustules in long parallel stripes. "
                "**Wheat Brown Rust** more often has scattered orange-brown pustules. Appearance can overlap, so confirm with a crop specialist. "
                "AgroLens is known to confuse unfamiliar Yellow Rust images with Brown Rust.")

    if key and has("symptom", "sign", "look like", "what is", "explain", "cause", "meaning", "about", "identify"):
        info = DISEASE_INFO[key]
        return f"**{info['title']}**\n\n{info['summary']}\n\nThis description is general information, not confirmation of your plant's condition."
    if key and has("care", "prevent", "avoid", "manage", "treat", "treatment", "control", "next", "what should", "help", "stop", "protect", "recommend"):
        info = DISEASE_INFO[key]
        tips = "\n".join("- " + tip for tip in info["suggestions"])
        return f"**General care guidance for {info['title']}**\n\n{tips}\n\nThese are general suggestions; verify the condition before choosing treatment."
    if key and has("is it", "does my", "do i have", "confirmed", "diagnosis"):
        return (f"I can't confirm **{readable_name(key)}** from chat alone. The selection is context, not proof of disease. "
                "A photo-based prediction also needs symptom verification.")
    if key and has("it", "this disease", "this condition", "tell me more"):
        info = DISEASE_INFO[key]
        return f"**{info['title']}**: {info['summary']}\n\nAsk me about its symptoms or general care steps."

    if has("which disease", "what disease", "diagnose", "identify my crop"):
        return "I can't diagnose a crop from text alone. Use **Scan Plant** for an AI screening result, then check the symptoms and seek expert confirmation."
    if has("what crops", "supported crops", "how many diseases"):
        return "AgroLens supports **Corn, Potato, Rice, and Wheat**, with **14 crop-condition classes** in total. It cannot identify every possible plant problem."
    if has("how does", "how it works", "model", "mobilenet"):
        return "AgroLens uses a **MobileNetV2** image classifier trained for 14 crop-condition classes. You choose the crop, supply a photo, and the app ranks conditions for that crop. See **Learn & About** for evaluation and limitations."

    return (f"I don't know enough to answer that reliably for **{crop}**" +
            (f" ({readable_name(key)})" if key else "") +
            ". I can explain supported disease symptoms, general care, photo-taking, and your latest scan. "
            "For other questions, please ask a qualified local agricultural expert.")


def guided_check(crop, symptom, spread, stage):
    """Observational triage, not disease identification."""
    lines=[f"### Your {crop} observation plan",
           f"**What you noticed:** {symptom.lower()}; {spread.lower()}; {stage.lower()}.",
           "**Next steps**",
           "1. Photograph the affected leaf in daylight and capture a wider view of the plant.",
           "2. Check a few other plants and note whether the pattern is changing.",
           "3. Review recent rain, irrigation, or nutrient changes without assuming a cause."]
    if spread == "Spreading quickly":
        lines.append("4. **Priority:** Seek local agricultural advice promptly because the symptoms are spreading.")
    elif spread == "Several plants affected":
        lines.append("4. Monitor the affected area closely and ask a local crop specialist if symptoms persist.")
    else:
        lines.append("4. Recheck the plant over the next few days and record any changes.")
    if symptom == "Spots or lesions":
        lines.append("**Photo tip:** Include a close-up showing the shape and edges of the spots.")
    elif symptom == "Yellowing or discoloration":
        lines.append("**Photo tip:** Include both affected and unaffected leaves for comparison.")
    elif symptom == "Wilting or drooping":
        lines.append("**Note:** Wilting can have several causes; a leaf-image classifier cannot determine the cause reliably.")
    lines.append("*This checklist organizes observations. It does not diagnose a disease or prescribe treatment.*")
    return "\n\n".join(lines)


# ============================================================
# FARMER-FIRST EXPERIENCE — six connected pages
# ============================================================

st.markdown("""<style>
/* Responsive farmer-first polish */
.block-container {max-width:1250px !important;}
[data-testid="stSidebar"] {min-width:245px;}
[data-testid="stTabs"] button {font-weight:650;}
[data-testid="stCameraInput"] {border-radius:18px;}
[data-testid="stDownloadButton"] button {border-radius:12px !important;}
[data-testid="stForm"] {background:#14261e;border:1px solid #294638;border-radius:18px;padding:18px;}
[data-testid="stCheckbox"] label {font-size:15px;}
[data-testid="stDataFrame"] {border-radius:14px;overflow:hidden;}
.step-card {background:#14261e;border:1px solid #2d5140;border-radius:17px;padding:20px;margin:8px 0;}
.step-card h3 {margin:4px 0 8px !important;}
.step-card p {color:#b4d0bd !important;}
@media(max-width:650px){.hero-new{padding:26px 20px !important;border-radius:19px !important;}.hero-new h1{font-size:32px !important;}.tile{min-height:120px;padding:16px;}}
</style>""", unsafe_allow_html=True)

if "care_tasks" not in st.session_state:
    st.session_state.care_tasks = []
if "care_source" not in st.session_state:
    st.session_state.care_source = ""
if "scan_mode" not in st.session_state:
    st.session_state.scan_mode = "Upload photos"


def build_care_tasks(latest):
    """Observation-oriented tasks; no prescriptions or severity claims."""
    crop = latest["crop"]
    labels = [item["result"]["label"] for item in latest["results"]]
    tasks = [
        "Take a clear close-up and a full-leaf photograph for comparison",
        "Inspect a few nearby plants for similar symptoms",
        "Record the date and whether symptoms have spread",
        "Check recent rainfall, irrigation, and crop conditions",
        "Review changes in the leaves after 2–3 days",
    ]
    if any("Healthy" not in label for label in labels):
        tasks.append("Discuss persistent or spreading symptoms with a local agricultural expert")
    if crop == "Wheat" and "Wheat___Brown_Rust" in labels:
        tasks.append("Check for long parallel yellow-orange stripes; AI can confuse Wheat Yellow Rust with Brown Rust")
    if crop == "Rice" and any(x in labels for x in ("Rice___Brown_Spot", "Rice___Leaf_Blast")):
        tasks.append("Compare lesion shapes carefully; AI can confuse Rice Brown Spot and Leaf Blast")
    return [{"task": t, "done": False} for t in tasks]


def start_care_plan():
    latest = st.session_state.latest
    if latest:
        st.session_state.care_tasks = build_care_tasks(latest)
        st.session_state.care_source = latest["crop"] + " · " + datetime.now().strftime("%d %b %Y %H:%M")
        st.session_state.page = "My Care Plan"


def render_recent():
    if not st.session_state.assessments:
        st.info("No scans recorded in this browser session. Scan a crop to get started.")
        return
    for a in reversed(st.session_state.assessments[-8:]):
        with st.expander(f'{a["crop"]} · {a["time"]}'):
            st.write(a["summary"])
            for item in a["results"]:
                st.write(f'{item["filename"]} — {readable_name(item["result"]["label"])}')


if st.session_state.page == "Home":
    st.markdown("""<section class="living-hero"><div class="living-copy"><div class="living-eyebrow">✦ &nbsp; MEET YOUR FARM'S NEW COMPANION</div><h1>Healthy crops.<br><em>Brighter harvests.</em></h1><p>One leaf can tell a story. Scan your crop, explore possible problems, and take the next step with confidence.</p><div class="living-tags"><span>✦ AI crop screening</span><span>◉ Multilingual voice guidance</span></div></div><div class="living-art"><div class="living-orbit"></div><div class="living-leaf"></div><div class="living-float top">✦ SMART CROP CARE</div><div class="living-float bottom">◎ PHOTO TO PLAN</div></div></section>""",unsafe_allow_html=True)
    a,b,_=st.columns([1.5,1.4,2])
    with a:
        if st.button("📷 Scan my crop  →",type="primary",use_container_width=True,key="hero_scan"): navigate("Scan Plant")
    with b:
        if st.button("🎙️ Ask AgroLens  →",use_container_width=True,key="hero_voice"): navigate("Crop Companion")
    st.markdown('<div class="living-section"><small>EXPLORE AGROLENS</small><h2>Everything your crop needs, in one place.</h2><p>Choose a destination. No complicated menus.</p></div>',unsafe_allow_html=True)
    features=[("01","📷","Scan & discover","Take a leaf photo and explore possible conditions.","Scan Plant"),
              ("02","🎙️","Talk to your crop guide","Ask questions by voice or text.","Crop Companion"),
              ("03","🗓️","Plan your next steps","Create a practical observation checklist.","My Care Plan"),
              ("04","🧰","Explore the toolkit","Explore diseases, deficiencies, weather, plans and farm costs.","Farmer's Toolkit")]
    for row in range(2):
        cols=st.columns(2,gap="large")
        for col,(number,icon,title,desc,dest) in zip(cols,features[row*2:row*2+2]):
            with col:
                st.markdown(f'<div class="living-feature"><div class="living-feature-top"><span>{number} / DISCOVER</span><span>{icon}</span></div><h3>{title}</h3><p>{desc}</p></div>',unsafe_allow_html=True)
                if st.button(f"Explore {title} ↗",key="feature_"+dest,use_container_width=True): navigate(dest)
    st.markdown("### New in Farmer's Toolkit")
    tool_a, tool_b = st.columns(2, gap="large")
    with tool_a:
        st.markdown('<div class="living-feature"><div class="living-feature-top"><span>NEW / INVESTIGATE</span><span>🔬</span></div><h3>Disease or deficiency?</h3><p>Explore symptom clues and possible nutrient or environmental causes.</p></div>', unsafe_allow_html=True)
        if st.button("Open Problem Checker ↗", key="home_diff", use_container_width=True): navigate("Farmer's Toolkit")
    with tool_b:
        st.markdown('<div class="living-feature"><div class="living-feature-top"><span>NEW / PLAN</span><span>💰</span></div><h3>Farm Economics Lab</h3><p>Compare your costs and explore hypothetical revenue scenarios.</p></div>', unsafe_allow_html=True)
        if st.button("Open Economics Lab ↗", key="home_econ", use_container_width=True): navigate("Farmer's Toolkit")
    st.markdown('<div class="living-section"><small>MADE FOR REAL FIELDS</small><h2>Four crops. One caring companion.</h2></div>',unsafe_allow_html=True)
    for col,(icon,crop) in zip(st.columns(4),[("🌽","Corn"),("🥔","Potato"),("🌾","Rice"),("🌿","Wheat")]):
        with col: st.markdown(f'<div class="living-crop"><span>{icon}</span><strong>{crop}</strong></div>',unsafe_allow_html=True)
    a,b,c=st.columns(3)
    a.metric("Supported crops","4")
    b.metric("Conditions screened","14")
    c.metric("Scans this session",str(len(st.session_state.assessments)))
    st.info("AgroLens provides educational AI screening, not a confirmed diagnosis. Even high model scores can be wrong.")

elif st.session_state.page == "Scan Plant":
    st.title("📷 Check my crop")
    st.write("**1. Choose your crop.  2. Take or upload a photo.  3. View your assessment and care plan.**")
    crop=st.selectbox("Which crop are you checking?",["Corn","Potato","Rice","Wheat"])
    st.caption("Choose the correct crop: AgroLens only compares conditions for the selected crop.")
    mode=st.radio("How would you like to add photos?",["Upload photos","Take a photo"],horizontal=True,key="scan_mode")
    selected=[]
    if mode == "Upload photos":
        files=st.file_uploader("Choose up to 5 photos of the same crop",type=["png","jpg","jpeg","webp"],accept_multiple_files=True,key="crop_upload")
        selected=list(files or [])
    else:
        captured=st.camera_input("Take a clear picture of the leaf",key="crop_camera")
        if captured is not None:
            selected=[captured]
        st.caption("Camera access depends on your device and browser permissions. You can switch to Upload photos at any time.")
    with st.expander("📸 Tips for a useful photo"):
        st.write("Use natural daylight, keep the leaf in focus, and avoid strong shadows. Photograph the affected area clearly. For multiple images, use the same crop.")
    if len(selected)>5:
        st.warning("Please select no more than five photos.")
    if selected:
        st.caption(f"{len(selected)} photo(s) selected")
    if st.button("🔎 Analyze my crop",type="primary",use_container_width=True,disabled=not selected or len(selected)>5):
        results=[]
        with st.spinner("Analyzing leaf photographs..."):
            for f in selected:
                try:
                    im=Image.open(io.BytesIO(f.getvalue())).convert("RGB")
                    results.append({"filename":f.name,"image":im,"result":assessment(im,crop)})
                except Exception as err:
                    st.error(f"Could not read {f.name}: {err}")
        if results:
            labels=[r["result"]["label"] for r in results]
            if len(results)==1:
                summary="One photo assessed. Consider checking other leaves if symptoms are spreading."
            elif len(set(labels))==1:
                summary="All photos received the same top prediction. Agreement does not prove the prediction is correct."
            else:
                summary="Photos received different predictions. Compare symptoms and consider expert advice."
            n=sum(r["result"]["uncertain"] for r in results)
            if n:
                summary+=f" {n} photo(s) triggered an uncertainty warning."
            st.session_state.expert_pdf=None
            st.session_state.latest={"crop":crop,"results":results,"summary":summary}
            st.session_state.assessments.append({"time":datetime.now().strftime("%d %b %Y %H:%M"),"crop":crop,"summary":summary,"results":[{"filename":x["filename"],"result":x["result"]} for x in results]})
            st.success("Assessment ready. Scroll down to see your results.")
    latest=st.session_state.latest
    if latest:
        st.markdown("## Your latest assessment")
        st.caption("Showing the latest scan in this browser session. A new scan replaces this display.")
        st.info(latest["summary"])
        if latest["crop"]=="Wheat" and any(x["result"]["label"]=="Wheat___Brown_Rust" for x in latest["results"]):
            st.warning("**Known model limitation:** On unfamiliar photographs, AgroLens has repeatedly mistaken Wheat Yellow Rust for Brown Rust, even with very high model scores. Check for parallel yellow-orange stripes and consult an expert before acting.")
        if latest["crop"]=="Rice" and any(x["result"]["label"] in ("Rice___Brown_Spot","Rice___Leaf_Blast") for x in latest["results"]):
            st.warning("**Known model limitation:** Rice Brown Spot and Rice Leaf Blast can be confused. Compare visible symptoms and seek expert advice when unsure.")
        for i,item in enumerate(latest["results"],1):
            st.markdown(f'### Photo {i} · {escape(item["filename"])}')
            left,right=st.columns([1,1.15],gap="large")
            with left: st.image(item["image"],use_container_width=True)
            with right: show_result(item["result"])
        if st.button("🗓️ Create a care plan from this scan",type="primary",use_container_width=True):
            start_care_plan()
            st.rerun()
        st.markdown("### 📄 Download an expert-ready PDF")
        st.write("Include leaf photos, model findings, uncertainty notes, and your field observations.")
        with st.form("expert_report_details"):
            a,b=st.columns(2)
            with a:
                extent=st.selectbox("What have you observed?",["Not sure","One leaf affected","Several leaves on one plant","Several plants affected","Symptoms spreading across the field"])
                onset=st.text_input("When did you first notice symptoms?",placeholder="e.g. 3 days ago")
            with b:
                location=st.text_input("Field reference (optional)",placeholder="e.g. North plot")
                notes=st.text_area("Additional observations",placeholder="e.g. recent rainfall or changes in leaves")
            generate=st.form_submit_button("📄 Prepare expert report",type="primary")
        if generate:
            try:
                st.session_state.expert_pdf=expert_report_pdf(latest,{"extent":extent,"onset":onset,"location":location,"notes":notes})
                st.success("Your PDF report is ready.")
            except ImportError:
                st.error("Install the PDF library with: py -m pip install reportlab")
            except Exception as err:
                st.error(f"Could not create the report: {err}")
        if st.session_state.get("expert_pdf"):
            st.download_button("⬇️ Download expert report (PDF)",st.session_state.expert_pdf,file_name="AgroLens_Expert_Crop_Report.pdf",mime="application/pdf")

elif st.session_state.page == "My Care Plan":
    st.title("🗓️ My care plan")
    st.write("A simple checklist for monitoring your crop after a scan. These are observation steps, not treatment prescriptions.")
    if not st.session_state.care_tasks:
        st.info("You haven't created a care plan yet. Scan a crop first, then choose **Create a care plan**.")
        if st.session_state.latest and st.button("Create a plan from my latest scan",type="primary"):
            start_care_plan()
            st.rerun()
    else:
        st.caption("Based on: "+st.session_state.care_source)
        tasks=st.session_state.care_tasks
        completed=sum(bool(x["done"]) for x in tasks)
        st.metric("Tasks completed",f"{completed} of {len(tasks)}")
        st.progress(completed/len(tasks))
        for i,item in enumerate(tasks):
            checked=st.checkbox(item["task"],value=item["done"],key=f"care_{i}")
            item["done"]=checked
        if completed==len(tasks):
            st.success("All observation tasks completed. Continue monitoring the crop for changes.")
        if st.button("Start a fresh plan from latest scan"):
            start_care_plan()
            st.rerun()
        plan="### AgroLens crop observation checklist\n\n"+"\n".join(("[x] " if x["done"] else "[ ] ")+x["task"] for x in tasks)
        try:
            st.download_button("⬇️ Download care checklist (PDF)",checklist_pdf(plan),file_name="AgroLens_Care_Plan.pdf",mime="application/pdf")
        except ImportError:
            st.error("Install reportlab to create PDF checklists.")
    st.divider()
    st.markdown("### Need more help?")
    if st.button("💬 Ask Crop Companion"):
        st.session_state.page="Crop Companion"
        st.rerun()
    st.caption("Care-plan progress is stored only in the current Streamlit session; it is not yet a permanent farm record.")

elif st.session_state.page == "Crop Companion":
    st.markdown("""<div class="hero-new" style="padding:30px 35px"><div class="eyebrow">CROP QUESTIONS, SIMPLE ANSWERS</div><h1 style="font-size:38px">💬 Ask AgroLens</h1><p>Ask about symptoms, recent scan results, photo tips, and next steps.</p></div>""",unsafe_allow_html=True)
    st.info("The crop-answer engine uses built-in knowledge and recent scan context. Optional voice transcription, translation and spoken replies use online services and require internet access. This is not a confirmed diagnosis service.")
    tab_chat,tab_check,tab_history=st.tabs(["💬 Chat","🩺 Guided crop check","🕘 Recent scans"])
    with tab_chat:
        latest_scan = st.session_state.get("latest")
        crop_options = ["Rice", "Corn", "Potato", "Wheat"]
        if "advisor_crop" not in st.session_state:
            st.session_state.advisor_crop = latest_scan["crop"] if latest_scan else "Rice"
        st.selectbox("Which crop are you asking about?",crop_options,key="advisor_crop")
        active_crop = st.session_state.advisor_crop
        disease_options = ["Choose a condition"] + [k for k in DISEASE_INFO if k.startswith(active_crop + "___")]
        if st.session_state.get("advisor_condition") not in disease_options:
            st.session_state.advisor_condition = "Choose a condition"
        if latest_scan and latest_scan["crop"] == active_crop and st.session_state.advisor_condition == "Choose a condition":
            st.caption("Using your most recent scan as context when no condition is selected.")
        st.selectbox("Condition (optional — choose one for more specific answers)",disease_options,
                     format_func=lambda k: "Use latest scan / general crop questions" if k == "Choose a condition" else readable_name(k).split(" — ",1)[-1],
                     key="advisor_condition")
        if st.session_state.advisor_condition != "Choose a condition":
            st.caption("Selected condition is a topic for questions, not a confirmed diagnosis.")
        suggestions=["Explain my last scan","How do I care for this condition?","What are its symptoms?","Can I trust the confidence score?"]
        cols=st.columns(2)
        picked=None
        for i,option in enumerate(suggestions):
            with cols[i%2]:
                if st.button(option,use_container_width=True,key=f"suggest_{i}"):
                    picked=option
        for entry in st.session_state.chat:
            with st.chat_message(entry["role"]):
                st.markdown(entry["content"])
        st.markdown("#### 🎙️ Speak to AgroLens")
        voice_language = st.selectbox("Voice language", list(VOICE_LANGUAGES), key="voice_language")
        speech_locale, speech_code = VOICE_LANGUAGES[voice_language]
        st.caption("Record a short question, then press Transcribe & Ask. Audio is sent to online speech recognition; do not record private information. Typed chat works offline.")
        recording = st.audio_input("Record your question", key="voice_recording")
        voice_question = None
        if st.button("🎤 Transcribe & Ask", disabled=recording is None, key="voice_submit"):
            try:
                with st.spinner("Recognizing your question..."):
                    spoken = transcribe_crop_audio(recording.getvalue(), speech_locale)
                st.session_state.last_voice_transcript = spoken
                voice_question = spoken  # Preserve original language; translation is handled below.
            except ImportError:
                st.error("Voice packages missing. Install: py -m pip install SpeechRecognition gTTS deep-translator")
            except Exception as err:
                st.warning("Speech recognition failed. Check internet access or type your question instead.")
                st.caption(f"Technical details: {err}")
        if st.session_state.get("last_voice_transcript"):
            st.caption("Last recognized speech: " + st.session_state.last_voice_transcript)
        typed=st.chat_input("Ask a question about your crop...")
        question=voice_question or typed or picked
        if question:
            # Quick-question buttons are English; translate only their answer.
            query_code = "en" if picked and question == picked else speech_code
            if query_code == "en" and speech_code != "en":
                english_answer = companion_answer(question)
                try:
                    answer = translate_crop_text(english_answer, "en", speech_code)
                    notice = None
                except Exception as err:
                    answer = english_answer
                    notice = f"Translation unavailable ({type(err).__name__}); showing English."
            else:
                _, answer, english_answer, notice = answer_in_language(question, speech_code)
            st.session_state.chat.append({"role":"user","content":question})
            if answer is not None:
                if notice and "Showing the English" in notice or (notice and "showing English" in notice):
                    answer = "**English fallback (translation unavailable):**\n\n" + answer
                st.session_state.chat.append({"role":"assistant","content":answer})
                st.session_state.last_voice_answer=answer
                st.session_state.last_voice_answer_language=("en" if "English fallback" in answer else speech_code)
            if notice:
                st.session_state.voice_notice = notice
            else:
                st.session_state.voice_notice = None
            st.rerun()
        if st.session_state.get("voice_notice"):
            st.warning(st.session_state.voice_notice)
        if st.session_state.get("last_voice_answer"):
            if st.button("🔊 Read latest answer aloud", key="voice_play"):
                try:
                    with st.spinner("Preparing spoken answer..."):
                        spoken_answer = st.session_state.last_voice_answer
                        answer_lang = st.session_state.get("last_voice_answer_language", speech_code)
                        voice_data=speak_crop_answer(spoken_answer, answer_lang)
                    st.markdown("**Spoken answer text:**")
                    st.write(spoken_answer)
                    st.audio(voice_data, format="audio/mp3")
                except ImportError:
                    st.error("Voice packages missing. Install: py -m pip install SpeechRecognition gTTS deep-translator")
                except Exception as err:
                    st.warning("Spoken response is unavailable. You can still read the answer above.")
                    st.caption(f"Technical details: {err}")
        if st.session_state.chat and st.button("Clear conversation"):
            st.session_state.chat=[]
            st.rerun()
    with tab_check:
        st.markdown("### Guided crop check")
        st.write("Answer four questions to create a field observation checklist.")
        with st.form("guided_crop_check"):
            c1,c2=st.columns(2)
            with c1:
                check_crop=st.selectbox("Which crop?",["Rice","Corn","Potato","Wheat"],key="check_crop")
                symptom=st.selectbox("What do you notice?",["Spots or lesions","Yellowing or discoloration","Wilting or drooping","Other visible change"])
            with c2:
                spread=st.selectbox("How widespread?",["One leaf affected","Several plants affected","Spreading quickly","Not sure"])
                stage=st.selectbox("Growth stage",["Young plant","Growing leaves","Flowering / grain stage","Not sure"])
            submitted=st.form_submit_button("🌱 Create observation checklist",type="primary",use_container_width=True)
        if submitted:
            st.session_state.guided_plan=guided_check(check_crop,symptom,spread,stage)
        if st.session_state.get("guided_plan"):
            st.markdown(st.session_state.guided_plan)
            try:
                st.download_button("⬇️ Download checklist (PDF)",checklist_pdf(st.session_state.guided_plan),file_name="AgroLens_Observation_Checklist.pdf",mime="application/pdf")
            except ImportError:
                st.error("Install reportlab to create PDF checklists.")
    with tab_history:
        render_recent()

elif st.session_state.page == "Farmer's Toolkit":
    st.title("🧰 Farmer's Toolkit")
    st.write("Explore crop health, investigate possible nutrient stress, plan field checks and compare financial scenarios.")
    tab_library, tab_weather, tab_planner, tab_differential, tab_economics = st.tabs([
        "🌿 Crop Library", "🌦️ Weather", "📅 Planner", "🔬 Problem Checker", "💰 Farm Economics"
    ])

    with tab_library:
        st.subheader("Explore common crop conditions")
        library_crop = st.selectbox("Choose a crop", ["Corn", "Potato", "Rice", "Wheat"], key="library_crop")
        library_labels = [key for key in DISEASE_INFO if key.startswith(library_crop + "___")]
        library_names = {readable_name(key).split(" — ", 1)[-1]: key for key in library_labels}
        library_choice = st.selectbox("Condition", list(library_names), key="library_condition")
        chosen_key = library_names[library_choice]
        chosen_info = DISEASE_INFO[chosen_key]
        st.markdown("### " + chosen_info["title"])
        st.write(chosen_info["summary"])
        st.markdown("**General field guidance**")
        for suggestion in chosen_info["suggestions"]:
            st.markdown("- " + suggestion)
        st.caption("These are educational descriptions, not confirmation of a disease or a pesticide prescription.")
        st.divider()
        st.markdown("### Compare two conditions")
        compare_a, compare_b = st.columns(2)
        with compare_a:
            first = st.selectbox("First condition", library_labels, format_func=readable_name, key="compare_first")
        with compare_b:
            second = st.selectbox("Second condition", library_labels, index=min(1, len(library_labels)-1), format_func=readable_name, key="compare_second")
        if first == second:
            st.info("Select two different conditions to compare.")
        else:
            col_a, col_b = st.columns(2)
            for col, key in ((col_a, first), (col_b, second)):
                with col:
                    st.markdown("**" + DISEASE_INFO[key]["title"] + "**")
                    st.write(DISEASE_INFO[key]["summary"])
                    st.markdown("**What to do**")
                    for tip in DISEASE_INFO[key]["suggestions"][:3]:
                        st.markdown("- " + tip)
            if library_crop == "Wheat" and {first, second} == {"Wheat___Brown_Rust", "Wheat___Yellow_Rust"}:
                st.warning("Yellow/stripe rust often forms lengthwise rows of pustules, while brown/leaf rust more often has scattered pustules. AgroLens has misclassified unfamiliar Yellow Rust photos as Brown Rust even with high model scores. Seek expert confirmation.")
        if st.button("💬 Ask Crop Companion about this condition", key="library_ask"):
            st.session_state.advisor_crop = library_crop
            st.session_state.advisor_condition = chosen_key
            st.session_state.page = "Crop Companion"
            st.rerun()
        library_guide = "AgroLens Crop Guide\n\n" + chosen_info["title"] + "\n" + chosen_info["summary"] + "\n\n" + "\n".join("- " + x for x in chosen_info["suggestions"]) + "\n\nEducational guidance only; consult a local expert for diagnosis and treatment."
        st.download_button("⬇️ Save this crop guide (TXT)", library_guide, file_name="AgroLens_" + chosen_key + "_Guide.txt", mime="text/plain")

    with tab_weather:
        st.subheader("Weather and crop observations")
        st.write("Enter a town or city to request current weather from Open-Meteo. Weather can help guide field inspections, but cannot diagnose disease or calculate a validated disease-risk score.")
        weather_city = st.text_input("Town or city", placeholder="e.g. Bengaluru", key="weather_city")
        if st.button("🌤️ Get current weather", key="get_weather"):
            if not weather_city.strip():
                st.warning("Enter a town or city first.")
            else:
                try:
                    import json
                    from urllib.parse import urlencode
                    from urllib.request import Request, urlopen
                    query = urlencode({"name": weather_city.strip(), "count": 1, "language": "en", "format": "json"})
                    req = Request("https://geocoding-api.open-meteo.com/v1/search?" + query, headers={"User-Agent": "AgroLens/1.0"})
                    with urlopen(req, timeout=8) as response:
                        places = json.load(response).get("results", [])
                    if not places:
                        st.session_state.weather_result = {"error": "Location not found. Try a nearby major town."}
                    else:
                        place = places[0]
                        params = urlencode({"latitude": place["latitude"], "longitude": place["longitude"], "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m", "timezone": "auto"})
                        req = Request("https://api.open-meteo.com/v1/forecast?" + params, headers={"User-Agent": "AgroLens/1.0"})
                        with urlopen(req, timeout=8) as response:
                            payload = json.load(response)
                        st.session_state.weather_result = {"place": ", ".join(filter(None, [place.get("name"), place.get("admin1"), place.get("country")])), "data": payload["current"], "units": payload.get("current_units", {})}
                except Exception:
                    st.session_state.weather_result = {"error": "Live weather is unavailable. Check your internet connection and try again."}
        weather = st.session_state.get("weather_result")
        if weather:
            if "error" in weather:
                st.warning(weather["error"])
            else:
                st.markdown("**" + weather["place"] + "**")
                values, units = weather["data"], weather["units"]
                c1,c2,c3,c4 = st.columns(4)
                for col, key, title in [(c1,"temperature_2m","Temperature"),(c2,"relative_humidity_2m","Humidity"),(c3,"precipitation","Precipitation"),(c4,"wind_speed_10m","Wind")]:
                    col.metric(title, str(values.get(key, "—")) + " " + units.get(key, ""))
                st.caption("Observation time: " + str(values.get("time", "Unknown")) + " (location local time). Source: Open-Meteo. Weather data may be delayed.")
        st.markdown("### Field-check guidance")
        observed = st.selectbox("What conditions have you noticed?", ["Not sure", "Recent rain or persistently wet leaves", "Humid or damp conditions", "Dry or windy conditions"], key="weather_observed")
        if observed == "Recent rain or persistently wet leaves":
            st.info("Wet leaves can favor some fungal diseases. Inspect several plants, record changes, and follow locally appropriate crop guidance.")
        elif observed == "Humid or damp conditions":
            st.info("Humidity can affect disease development. Monitor susceptible crops and document new symptoms; weather alone cannot identify the cause.")
        elif observed == "Dry or windy conditions":
            st.info("Inspect for water stress as well as disease symptoms. Similar-looking leaf changes can have different causes.")
        else:
            st.info("Check leaf appearance, recent rainfall, irrigation, and changes across the field. Avoid treating based on weather alone.")

    with tab_planner:
        st.subheader("Your crop growth planner")
        st.write("Record a crop, planting date, and field tasks. Progress is stored in this browser session, not permanently.")
        if "planner_tasks" not in st.session_state:
            st.session_state.planner_tasks = []
        with st.form("planner_add_task", clear_on_submit=True):
            pcrop = st.selectbox("Crop", ["Corn", "Potato", "Rice", "Wheat"], key="planner_crop")
            pfield = st.text_input("Field or plot name (optional)", placeholder="e.g. North plot")
            planted = st.date_input("Planting date", value=datetime.now().date())
            task = st.selectbox("Task", ["Inspect leaves", "Take follow-up photos", "Check irrigation", "Check soil and nutrients", "Review crop growth", "Consult agricultural expert"])
            due = st.date_input("Task date", value=datetime.now().date(), key="planner_due")
            details = st.text_input("Notes (optional)")
            add = st.form_submit_button("➕ Add field task", type="primary")
        if add:
            st.session_state.planner_tasks.append({"crop":pcrop,"field":pfield,"planted":str(planted),"task":task,"due":str(due),"details":details,"done":False})
            st.success("Task added to your planner.")
        tasks = st.session_state.planner_tasks
        if tasks:
            completed = sum(t["done"] for t in tasks)
            st.progress(completed/len(tasks), text=f"{completed} of {len(tasks)} tasks completed")
            for i, item in enumerate(tasks):
                label = f'{item["due"]} · {item["crop"]} · {item["task"]}'
                done = st.checkbox(label, value=item["done"], key=f"planner_done_{i}")
                item["done"] = done
                if item["field"] or item["details"]:
                    st.caption(" · ".join(x for x in [item["field"],item["details"]] if x))
            output = io.StringIO()
            writer = csv.writer(output)
            writer.writerow(["Crop","Field","Planting date","Task","Due date","Notes","Completed"])
            for item in tasks:
                writer.writerow([item["crop"],item["field"],item["planted"],item["task"],item["due"],item["details"],item["done"]])
            st.download_button("⬇️ Download planner (CSV)", output.getvalue(), file_name="AgroLens_Crop_Planner.csv", mime="text/csv")
            if st.button("Clear completed tasks", key="planner_clear"):
                st.session_state.planner_tasks = [item for item in tasks if not item["done"]]
                st.rerun()
        else:
            st.info("No field tasks yet. Add your first task above.")
        st.caption("This planner does not prescribe crop-specific watering, fertilizing, or pesticide schedules. Consult local agricultural guidance for those decisions.")


    with tab_differential:
        st.subheader("🔬 Disease or nutrient stress?")
        st.write("Yellowing, spotting and poor growth can have multiple causes. Answer a few observation questions to see **possibilities to investigate**, not a diagnosis.")
        st.warning("This is an educational rule-based guide, NOT an AI deficiency classifier. The 14-class image model has not been trained to recognize nutrient deficiencies or environmental stress.")
        dcrop = st.selectbox("Crop you are observing", ["Wheat", "Rice", "Corn", "Potato"], key="diff_crop")
        left, right = st.columns(2)
        with left:
            pattern = st.selectbox("Main visible pattern", ["General yellowing", "Yellowing between green veins", "Brown or scorched leaf edges", "Raised rust-like pustules", "Distinct spots or lesions", "Wilting or drooping", "Not sure"], key="diff_pattern")
            leaf_age = st.selectbox("Where did symptoms appear first?", ["Not sure", "Older/lower leaves", "Younger/upper leaves", "Leaves of different ages"], key="diff_age")
        with right:
            distribution = st.selectbox("How are plants affected?", ["Not sure", "Mostly individual patches", "Many plants fairly uniformly", "Symptoms spreading over time"], key="diff_distribution")
            recent = st.multiselect("Recent observations (optional)", ["Heavy rain or waterlogging", "Very dry soil", "Recent fertilizer changes", "Cool, humid conditions", "No notable change"], key="diff_recent")
        if st.button("🔎 Explore possible causes", type="primary", key="diff_run"):
            possibilities = []
            checks = ["Photograph both affected and unaffected leaves, and inspect multiple plants.", "Record which leaves were affected first and whether symptoms are spreading."]
            if pattern == "Raised rust-like pustules":
                possibilities.append("**Possible fungal rust:** raised orange or brown pustules can be consistent with rust disease, especially in cereals. Check whether pustules rub off and compare with locally documented symptoms.")
                if dcrop == "Wheat":
                    possibilities.append("**Wheat rust comparison:** yellow rust often follows stripes; brown rust may show more scattered pustules. These patterns can overlap.")
            elif pattern == "General yellowing":
                possibilities.append("**Possible nitrogen deficiency:** widespread pale or yellow leaves, often beginning on older leaves, can be a clue. Water stress and root problems can look similar.")
                possibilities.append("**Other possibilities:** excess water, drought, root damage or some diseases can also cause yellowing.")
            elif pattern == "Yellowing between green veins":
                if leaf_age == "Younger/upper leaves":
                    possibilities.append("**Possible iron availability problem:** interveinal yellowing on younger leaves is a common clue, but soil pH, root health and other deficiencies also matter.")
                else:
                    possibilities.append("**Possible nutrient imbalance:** interveinal yellowing may have different causes depending on leaf age, including magnesium or iron availability.")
            elif pattern == "Brown or scorched leaf edges":
                possibilities.append("**Possible potassium deficiency or salt/water stress:** marginal scorch is not specific to one cause. Check irrigation, soil conditions and leaf age.")
            elif pattern == "Distinct spots or lesions":
                possibilities.append("**Possible infectious leaf disease:** spots may fit some fungal or bacterial problems, but nutrient stress, spray injury and environmental damage can also cause lesions.")
            elif pattern == "Wilting or drooping":
                possibilities.append("**Possible water or root stress:** check soil moisture and root-zone conditions; wilting can also occur with disease.")
            else:
                possibilities.append("**Insufficient detail:** a photograph, leaf-age pattern and field history are needed to narrow down possible explanations.")
            if "Heavy rain or waterlogging" in recent or "Very dry soil" in recent:
                checks.append("Check soil moisture and drainage before assuming an infection or nutrient shortage.")
            if "Recent fertilizer changes" in recent:
                checks.append("Review recent fertilizer use and possible salt or application injury.")
            if distribution == "Many plants fairly uniformly":
                checks.append("A uniform field pattern can suggest a shared environmental or nutritional factor, but it does not rule out disease.")
            if distribution == "Symptoms spreading over time":
                checks.append("If symptoms are spreading quickly, contact a local agricultural extension officer.")
            checks.append("For suspected nutrient issues, consider a locally appropriate soil or plant-tissue test before changing fertilizer use.")
            st.session_state.diff_result = (possibilities, checks, dcrop)
        if st.session_state.get("diff_result"):
            possibilities, checks, result_crop = st.session_state.diff_result
            st.markdown("#### What to investigate for " + result_crop)
            for item in possibilities:
                st.info(item)
            st.markdown("#### Sensible next steps")
            for item in checks:
                st.markdown("- " + item)
            st.caption("No pesticide, fertilizer or dosage recommendation is made here. This tool does not confirm causes.")

    with tab_economics:
        st.subheader("💰 Farm Economics Lab")
        st.write("Explore hypothetical revenue-loss scenarios and compare costs you enter yourself. This is **not** a yield-loss forecast or a treatment recommendation.")
        st.info("AgroLens does not measure disease severity or predict yield loss. Choose a hypothetical loss percentage yourself; the model's confidence score must not be used as a severity score.")
        crop_fin = st.selectbox("Crop", ["Wheat", "Rice", "Corn", "Potato"], key="econ_crop")
        a, b, c = st.columns(3)
        with a:
            area = st.number_input("Field area (acres)", min_value=0.0, value=2.0, step=0.5, key="econ_area")
            base_yield = st.number_input("Expected yield (quintals/acre)", min_value=0.0, value=20.0, step=1.0, key="econ_yield")
        with b:
            sale_price = st.number_input("Expected selling price (₹/quintal)", min_value=0.0, value=2500.0, step=100.0, key="econ_price")
            assumed_loss = st.slider("Hypothetical yield loss (%)", min_value=0, max_value=50, value=10, step=1, key="econ_loss")
        with c:
            option_a = st.number_input("Option A total cost (₹)", min_value=0.0, value=3000.0, step=100.0, key="econ_a")
            option_b = st.number_input("Option B total cost (₹)", min_value=0.0, value=5000.0, step=100.0, key="econ_b")
        revenue = area * base_yield * sale_price
        at_risk = revenue * assumed_loss / 100.0
        remaining = revenue - at_risk
        st.markdown("#### Your scenario")
        m1, m2, m3 = st.columns(3)
        m1.metric("Revenue before assumed loss", f"₹{revenue:,.0f}")
        m2.metric("Revenue at risk (scenario)", f"₹{at_risk:,.0f}")
        m3.metric("Revenue after assumed loss", f"₹{remaining:,.0f}")
        st.markdown("#### Compare user-entered management costs")
        st.bar_chart({"Entered cost (₹)": {"Option A": option_a, "Option B": option_b}})
        st.write(f"Option A: **₹{option_a:,.0f}** · Option B: **₹{option_b:,.0f}** · Difference: **₹{abs(option_a-option_b):,.0f}**")
        st.caption("Options are labels for your own estimates, not endorsements of chemical or organic products. Include labor and application costs. A cheaper option is not necessarily effective or appropriate.")
        st.warning("You cannot infer the benefit of treatment by subtracting costs from the hypothetical loss: actual effectiveness, disease confirmation, crop stage and local conditions are unknown. Consult a qualified local agricultural specialist before treatment decisions.")
        report = (f"AgroLens Farm Economics Scenario\nCrop: {crop_fin}\nArea: {area} acres\nExpected yield: {base_yield} quintals/acre\nPrice: INR {sale_price}/quintal\nHypothetical loss: {assumed_loss}%\nRevenue before assumed loss: INR {revenue:,.2f}\nRevenue at risk: INR {at_risk:,.2f}\nRevenue after assumed loss: INR {remaining:,.2f}\nOption A cost: INR {option_a:,.2f}\nOption B cost: INR {option_b:,.2f}\n\nEducational scenario only. Not a yield-loss prediction, severity estimate or treatment recommendation.\n")
        st.download_button("⬇️ Download scenario (TXT)", data=report, file_name="AgroLens_Farm_Economics_Scenario.txt", mime="text/plain", key="econ_download")

else:
    st.title("📚 Learn about AgroLens")
    st.write("A practical crop-screening tool for farmers and a transparent machine-learning project for students and teachers.")
    tab_faq,tab_how,tab_project=st.tabs(["❓ Frequently asked questions","⚙️ How it works","🎓 Project details"])
    with tab_faq:
        faqs=[
            ("Can I take a photo instead of uploading one?","Yes. Open **Scan Plant**, select **Take a photo**, and allow your browser to use the camera. You can also choose **Upload photos** for pictures already saved on your device."),
            ("Is the disease diagnosis confirmed?","No. AgroLens estimates which supported condition an image most resembles. A local agricultural expert may be needed to confirm the cause."),
            ("Which crops does AgroLens support?","Corn, Potato, Rice, and Wheat. It currently recognizes 14 crop-condition categories, including healthy leaves."),
            ("What kind of photo works best?","Use even natural light, keep the leaf sharp, and show the affected area clearly. A close-up plus a wider view can help document symptoms."),
            ("What if the result is wrong or uncertain?","Take another photo, compare visible symptoms, and consult an expert. Some errors are highly confident, so a high score does not guarantee correctness."),
            ("Can AgroLens tell me which pesticide to use?","No. It does not prescribe pesticides or chemical dosages. Consult local agricultural guidance before any treatment."),
            ("What does the model score mean?","It shows how strongly the model favors one of the supported conditions for the crop you selected. It is not a calibrated probability that the diagnosis is correct."),
            ("Can I check more than one leaf?","Yes. Upload up to five photos of the same crop. AgroLens evaluates each separately and tells you whether predictions agree."),
            ("Can I download a report?","Yes. After scanning, enter optional field observations and generate a detailed PDF report to discuss with an agricultural expert."),
            ("Are my previous scans saved forever?","No. The current version stores results and care-plan progress only in the active Streamlit session. Download reports or CSV history if you need copies."),
            ("Does the chatbot use ChatGPT or the internet?","No. Crop Companion is a working offline, rule-based helper using built-in disease information and your recent scan results."),
        ]
        for q,a in faqs:
            with st.expander(q):
                st.markdown(a)
    with tab_how:
        st.markdown("### From a leaf photo to useful guidance")
        for num,title,desc in [
            ("01","Choose the crop","Pick Corn, Potato, Rice, or Wheat so AgroLens compares the appropriate categories."),
            ("02","Capture or upload","Use your device camera or select up to five photos from your gallery."),
            ("03","Prepare the image","The photo is resized and normalized using the same image transformations used for model evaluation."),
            ("04","Run the neural network","A fine-tuned MobileNetV2 processes the image and produces scores for 14 crop-condition classes."),
            ("05","Review the assessment","AgroLens displays the top condition, other supported possibilities, and important limitations."),
            ("06","Follow up","Create a care checklist, ask the offline companion, and download a report for expert review."),
        ]:
            st.markdown(f'<div class="step-card"><div class="eyebrow">STEP {num}</div><h3>{title}</h3><p>{desc}</p></div>',unsafe_allow_html=True)
    with tab_project:
        st.markdown("### Behind the AI — teacher's view")
        a,b,c=st.columns(3)
        a.metric("Supported crops","4")
        b.metric("Classification categories","14")
        c.metric("Original V1 test accuracy","93.1%")
        st.write("**Architecture:** MobileNetV2 image classifier with a replaced classification head, fine-tuned for crop conditions.")
        st.write("**Dataset split:** 7,000 training images, 2,000 validation images, and 1,000 test images.")
        st.table({"Experiment":["V1 · Production model","V2 · Extra rice images","V3 · Fine-tuning + augmentation"],"Original held-out test accuracy":["93.1%","92.7%","91.6%"]})
        st.markdown("### Why real-world testing matters")
        st.warning("The original model performed well on its held-out dataset but struggled on unfamiliar web photographs. In a small informal test, it classified 0 of 5 distinct Wheat Yellow Rust photos correctly, repeatedly suggesting Brown Rust. These photos were manually collected and do not establish overall real-world accuracy.")
        st.write("**Known limitations:** Rice Brown Spot and Leaf Blast can be confused; crop selection restricts output classes; high scores can be wrong; the model does not estimate disease severity or replace field diagnosis.")
        st.write("**Privacy:** This version does not automatically upload scans to a remote database. Session data is temporary, and downloaded files are saved only when you choose to download them.")
        st.caption("AgroLens is an educational crop-screening project, not a certified agricultural diagnostic system.")

st.markdown('<div class="footer-new">🌿 AgroLens · Understand your crop · Plan your next steps · Educational AI screening</div>',unsafe_allow_html=True)

# Navigation at the bottom in normal document flow; no fixed overlay.
# Fixed bottom dock uses actual Streamlit buttons, not non-functional HTML links.
with st.container(key="agrolens_bottom_dock"):
    dock_cols = st.columns([1, 1, 1.15, 1.25, 1.05, 0.8], gap="small")
    for col, (label, destination) in zip(dock_cols, NAV):
        with col:
            active = st.session_state.page == destination
            if st.button(label, key="dock_" + destination,
                         type="primary" if active else "secondary",
                         use_container_width=True):
                if not active:
                    navigate(destination)


