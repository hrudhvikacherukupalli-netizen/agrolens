import textwrap
import csv
import io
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


# ============================================================
# AGROLENS PRO — DASHBOARD AND SMART CROP ASSESSMENT
# ============================================================

st.markdown("""
<style>
.block-container {max-width: 1220px; padding-top: 1.4rem;}
.hero-panel {background:linear-gradient(120deg,#1b3b2a,#11231a);border:1px solid #3b6248;
 border-radius:22px;padding:30px 34px;margin:12px 0 24px;}
.hero-kicker {color:#95d7a8;font-size:12px;font-weight:750;letter-spacing:2px;}
.hero-heading {color:#f0f7f2;font-size:39px;font-weight:800;margin:8px 0;line-height:1.14;}
.hero-description {color:#b4c7b9;font-size:15px;max-width:750px;line-height:1.6;}
.soft-panel {background:#17231c;border:1px solid #304b39;border-radius:17px;padding:18px;margin:10px 0;}
.small-muted {color:#9bad9f;font-size:13px;}
.result-strong {color:#edf8ef;font-size:23px;font-weight:800;}
.pill {display:inline-block;background:#244a32;border:1px solid #457653;color:#c5f0ce;
 border-radius:999px;padding:6px 12px;font-size:12px;font-weight:700;}
[data-testid="stTabs"] button {font-weight:700;}
[data-testid="stSidebar"] {background:#111d16;}
</style>
""", unsafe_allow_html=True)

try:
    model, class_names, transform, device = load_model()
except Exception as error:
    st.error("The trained V1 model could not be loaded.")
    st.code(str(error))
    st.stop()

if "assessments" not in st.session_state:
    st.session_state.assessments = []

with st.sidebar:
    st.markdown("## 🌿 AgroLens")
    st.caption("PLANT HEALTH INTELLIGENCE")
    st.divider()
    page = st.radio("Workspace", ["🏠 Overview", "🔬 Crop Analyzer", "📋 Assessment History", "ℹ️ About"], label_visibility="collapsed")
    st.divider()
    st.caption("MODEL · MobileNetV2 V1")
    st.caption("14 conditions · 4 crops")
    st.caption("93.1% accuracy on 1,000 held-out test images")
    st.info("Screening support only. Confirm important decisions with an agricultural expert.")


def assess_image(image, crop):
    label, confidence, alternatives = predict(image, model, transform, class_names, device, crop)
    runner_up = alternatives[0][1] if alternatives else 0.0
    gap = confidence - runner_up
    # Heuristic only; not a calibrated confidence or medical/agronomic risk score.
    uncertain = confidence < 70 or gap < 20
    return {"label": label, "confidence": confidence, "alternatives": alternatives,
            "gap": gap, "uncertain": uncertain}


def display_result(result):
    label = result["label"]
    confidence = result["confidence"]
    status = "Needs review" if result["uncertain"] else "Clearer model preference"
    st.markdown(f'<div class="soft-panel"><div class="small-muted">MOST LIKELY CONDITION</div>'
                f'<div class="result-strong">{escape(readable_name(label))}</div>'
                f'<div class="pill">{confidence:.1f}% model score · {status}</div></div>',
                unsafe_allow_html=True)
    if result["uncertain"]:
        st.warning("⚠️ Uncertain assessment: the top score is low or competing predictions are close. "
                   "Try another clear photo and consider expert confirmation.")
    else:
        st.info("The model prefers this condition, but a high score does not guarantee a correct diagnosis.")
    st.markdown("**Top prediction scores**")
    st.progress(min(1.0, confidence / 100), text=f"{readable_name(label)} · {confidence:.1f}%")
    for alt_label, alt_score in result["alternatives"]:
        st.progress(min(1.0, alt_score / 100), text=f"{readable_name(alt_label)} · {alt_score:.1f}%")
    info = DISEASE_INFO.get(label)
    if info:
        with st.expander("🌱 About this condition and practical next steps", expanded=True):
            st.write(info["summary"])
            for tip in info["suggestions"]:
                st.markdown(f"- {tip}")


def report_text(crop, results, overall):
    lines = ["AGROLENS — CROP HEALTH ASSESSMENT", "Generated: " + datetime.now().strftime("%Y-%m-%d %H:%M"),
             "Crop selected: " + crop, "Images analyzed: " + str(len(results)),
             "", "SUMMARY", overall, "", "INDIVIDUAL IMAGES"]
    for item in results:
        r = item["result"]
        lines.append(f'{item["filename"]}: {readable_name(r["label"])} | {r["confidence"]:.1f}% | ' +
                     ("REVIEW NEEDED" if r["uncertain"] else "Clearer model preference"))
        for alt_label, score in r["alternatives"]:
            lines.append(f"  Alternative: {readable_name(alt_label)} ({score:.1f}%)")
    lines += ["", "IMPORTANT", "Scores are model outputs, not calibrated probabilities or guarantees.",
              "Multi-image agreement does not prove correctness. AgroLens is a screening aid, not a definitive diagnosis.",
              "Seek local agricultural advice before treatment decisions."]
    return "\n".join(lines)


if page == "🏠 Overview":
    st.markdown("""<div class="hero-panel"><div class="hero-kicker">AGROLENS · INTELLIGENT CROP CARE</div>
    <div class="hero-heading">Know your crop.<br>Understand the uncertainty.</div>
    <div class="hero-description">Analyze plant leaf photos, compare multiple observations, and get practical next steps — all in one clean workspace.</div></div>""", unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    a.metric("Supported crops", "4")
    b.metric("Conditions", "14")
    c.metric("Test accuracy · V1", "93.1%")
    d.metric("Images assessed this session", sum(len(x["results"]) for x in st.session_state.assessments))
    st.markdown("### What makes AgroLens different")
    x, y, z = st.columns(3)
    with x:
        st.markdown("#### 🔎 Multi-image review")
        st.write("Analyze several photos from the same crop in one assessment.")
    with y:
        st.markdown("#### ⚠️ Honest uncertainty")
        st.write("Flag low scores, close alternatives, and inconsistent image predictions.")
    with z:
        st.markdown("#### 🌱 Actionable guidance")
        st.write("See condition-specific monitoring tips and export a shareable summary.")
    st.caption("Go to Crop Analyzer in the left menu to start an assessment.")

elif page == "🔬 Crop Analyzer":
    st.markdown("# 🔬 Crop Analyzer")
    st.write("Upload up to five photos of the **same crop**. AgroLens checks each image independently and compares the findings.")
    crop = st.selectbox("Select crop shown in every photo", ["Corn", "Potato", "Rice", "Wheat"])
    files = st.file_uploader("Upload leaf photos", type=["jpg", "jpeg", "png", "webp"],
                             accept_multiple_files=True,
                             help="For best results, use clear, well-lit photos. Maximum five images per assessment.")
    if files and len(files) > 5:
        st.warning("Please select at most five images.")
    analyze = st.button("🔬 Analyze crop", type="primary", disabled=not files or len(files) > 5)
    if analyze:
        results = []
        with st.spinner("Analyzing images..."):
            for file in files:
                try:
                    img = Image.open(io.BytesIO(file.getvalue())).convert("RGB")
                    outcome = assess_image(img, crop)
                    results.append({"filename": file.name, "image": img, "result": outcome})
                except Exception as error:
                    st.error(f"Could not process {file.name}: {error}")
        if results:
            labels = [r["result"]["label"] for r in results]
            counts = {label: labels.count(label) for label in set(labels)}
            top_count = max(counts.values())
            leaders = [label for label, count in counts.items() if count == top_count]
            agreement = len(leaders) == 1 and top_count == len(results)
            flagged = sum(r["result"]["uncertain"] for r in results)
            if len(results) == 1:
                overall = "Single-image assessment. Add more photos for a comparison."
            elif agreement:
                overall = f"All {len(results)} images received the same top label: {readable_name(leaders[0])}. Agreement does not confirm accuracy."
            else:
                overall = "Images produced differing top predictions. Do not treat this as a confirmed diagnosis; inspect the leaves and consider expert advice."
            if flagged:
                overall += f" {flagged} of {len(results)} image(s) triggered an uncertainty warning."
            st.session_state.assessments.append({"time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "crop": crop, "results": [{"filename": r["filename"], "result": r["result"]} for r in results],
                "summary": overall})
            st.session_state.latest = {"crop": crop, "results": results, "summary": overall}

    if "latest" in st.session_state:
        latest = st.session_state.latest
        st.divider()
        st.markdown("## Assessment results")
        st.info(latest["summary"])
        for idx, item in enumerate(latest["results"], 1):
            st.markdown(f"### Image {idx} · {item['filename']}")
            left, right = st.columns([1, 1.5], gap="large")
            with left:
                st.image(item["image"], use_container_width=True)
            with right:
                display_result(item["result"])
        st.download_button("⬇️ Download assessment summary (.txt)",
                           data=report_text(latest["crop"], latest["results"], latest["summary"]),
                           file_name="AgroLens_Assessment.txt", mime="text/plain")
        st.caption("Session assessments are stored only while this app session remains active.")

elif page == "📋 Assessment History":
    st.markdown("# 📋 Assessment History")
    st.caption("History is temporary and stored in this browser session, not a database.")
    if not st.session_state.assessments:
        st.info("No assessments yet. Open Crop Analyzer to analyze your first leaf image.")
    else:
        for idx, item in enumerate(reversed(st.session_state.assessments), 1):
            with st.expander(f"{idx}. {item['crop']} · {item['time']} · {len(item['results'])} image(s)"):
                st.write(item["summary"])
                for entry in item["results"]:
                    st.write(f"**{entry['filename']}** — {readable_name(entry['result']['label'])} ({entry['result']['confidence']:.1f}%)")
        if st.button("Clear session history"):
            st.session_state.assessments = []
            st.rerun()

else:
    st.markdown("# ℹ️ About AgroLens")
    st.write("AgroLens is a student-built AI-assisted crop health screening application using PyTorch, MobileNetV2 and Streamlit.")
    st.markdown("### Model evaluation")
    st.table({"Model": ["V1 · Main model", "V2 · Additional rice images", "V3 · Fine-tuning and augmentation"],
              "Held-out test accuracy": ["93.1%", "92.7%", "91.6%"]})
    st.write("The test dataset contains 1,000 images. The original dataset contains 10,000 images across 14 classes.")
    st.warning("Known limitation: visually similar rice conditions, especially Rice Brown Spot and Rice Leaf Blast, are often confused. "
               "The selected crop filters the model's possible output classes; choosing the wrong crop can lead to misleading results.")
    st.write("Uncertainty warnings use simple score and margin thresholds. They have not been calibrated or validated as reliability guarantees.")

st.divider()
st.caption("AgroLens · AI-assisted plant health screening · Built with Streamlit + PyTorch · For educational use")
