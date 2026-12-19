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

with st.sidebar:
    st.markdown("# 🌿 AgroLens")
    st.caption("YOUR CROP CARE COMPANION")
    st.divider()
    st.radio("Explore", ["Home", "Scan Plant", "Crop Companion", "About AgroLens"], key="page")
    st.divider()
    st.markdown("**Growing healthier crops, one leaf at a time.**")
    st.caption("A student-built plant health screening tool.")


def assessment(image, crop):
    label, confidence, alternatives = predict(image, model, transform, class_names, device, crop)
    gap = confidence - (alternatives[0][1] if alternatives else 0)
    return {"label":label,"confidence":confidence,"alternatives":alternatives,
            "uncertain":confidence < 70 or gap < 20}


def show_result(result):
    label=result["label"]
    st.markdown(f'<div class="result-tile"><div class="small">MOST LIKELY CONDITION</div><div class="big">{escape(readable_name(label))}</div><p style="color:#526d5a">Model score: <b>{result["confidence"]:.1f}%</b></p></div>',unsafe_allow_html=True)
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


def companion_answer(question):
    """Offline, context-aware guidance. No external language model or API."""
    q = question.lower().strip()
    latest = st.session_state.latest
    crop = st.session_state.get("advisor_crop", "Rice")
    if any(x in q for x in ["compare", "disagree", "different results", "agreement"]):
        if not latest:
            return "Scan two or more photos of the same crop first. I'll help interpret whether their predictions agree."
        results = latest["results"]
        names = [readable_name(x["result"]["label"]) for x in results]
        distinct = len(set(names))
        return (f"I reviewed **{len(results)} images** from your last {latest['crop']} assessment. "
                f"There {'is' if distinct == 1 else 'are'} **{distinct} distinct top prediction(s)**. "
                + latest["summary"] + "\n\nAgreement alone is not proof of a correct diagnosis.")
    if any(x in q for x in ["confidence", "uncertain", "sure", "trust", "reliable"]):
        if not latest:
            return "Model scores rank possible conditions; they are not guaranteed probabilities of a correct diagnosis. Scan a plant to see uncertainty warnings."
        items = latest["results"]
        uncertain = sum(x["result"]["uncertain"] for x in items)
        return f"**{uncertain} of {len(items)}** photos in your latest scan triggered uncertainty checks. Low scores or close alternatives suggest taking clearer photos and checking more leaves. A high score can still be wrong."
    if any(x in q for x in ["last scan", "my result", "prediction", "what did", "detected", "explain result"]):
        if not latest:
            return "No recent scan yet. Open **Scan Plant**, choose the crop and upload a clear photo."
        parts = [f"- **{escape(x['filename'])}**: {readable_name(x['result']['label'])} ({x['result']['confidence']:.1f}% model score)" for x in latest["results"]]
        return "**Your most recent assessment:**\n" + "\n".join(parts) + "\n\n" + latest["summary"] + "\n\nThese are screening estimates, not confirmed diagnoses."
    if any(x in q for x in ["photo", "picture", "image", "scan", "upload", "blurry"]):
        return "**For a better leaf photo:**\n- Use natural, even daylight.\n- Keep the affected area sharp and in focus.\n- Photograph both a close-up and the whole leaf.\n- Avoid strong shadows or busy backgrounds.\n- Compare several leaves from the **same crop**."
    if any(x in q for x in ["urgent", "spreading", "severe", "quickly"]):
        return "If symptoms are spreading quickly, inspect several plants and record when symptoms began. Avoid making treatment decisions from a photo alone. Contact a local agricultural extension officer or crop specialist promptly."
    matches=[]
    for key,info in DISEASE_INFO.items():
        condition=key.split("___",1)[1].replace("_"," ").lower()
        full=readable_name(key).lower()
        if full in q or (condition in q and (key.startswith(crop+"___") or crop.lower() in q)):
            matches.append((key,info))
    if not matches and latest and any(x in q for x in ["care", "prevent", "treat", "advice", "help", "what should i do"]):
        label=latest["results"][0]["result"]["label"]
        matches=[(label,DISEASE_INFO[label])]
    if matches:
        key,info=matches[0]
        return f"**{readable_name(key)}**\n\n{info['summary']}\n\n**Suggested next steps:**\n" + "\n".join("- "+x for x in info["suggestions"][:4]) + "\n\nFor treatment decisions, consult a local agricultural expert."
    if any(x in q for x in ["hello", "hi", "hey"]):
        return "Hello! 🌿 I can explain your last scan, compare images, clarify uncertainty, and provide crop-specific care guidance. You can also try the **Guided Crop Check** below."
    return f"I can help with **{crop}** crop care, recent scan results, photo tips, and uncertainty. Try **'Explain my last scan'**, **'Compare my images'**, or ask about a specific condition such as **'{crop} healthy'**. You can also use the Guided Crop Check below."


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


if st.session_state.page == "Home":
    st.markdown("""<div class="hero-new"><div class="eyebrow">WELCOME TO AGROLENS</div><h1>Healthier crops<br>start with a closer look.</h1><p>Snap a leaf. Explore possible plant conditions. Get thoughtful next steps to care for your crop.</p></div>""",unsafe_allow_html=True)
    st.button("📷 Scan a plant now",type="primary",use_container_width=True,
              on_click=lambda: st.session_state.update(page="Scan Plant"))
    st.markdown("### Everything your crop needs, in one place")
    a,b,c=st.columns(3,gap="large")
    with a: st.markdown('<div class="tile"><div style="font-size:32px">📷</div><h3>Scan a leaf</h3><p>Upload a photo and explore the most likely plant condition.</p></div>',unsafe_allow_html=True)
    with b: st.markdown('<div class="tile"><div style="font-size:32px">🌾</div><h3>Compare observations</h3><p>Check several images of the same crop to spot conflicting predictions.</p></div>',unsafe_allow_html=True)
    with c: st.markdown('<div class="tile"><div style="font-size:32px">💬</div><h3>Ask your companion</h3><p>Explore your scan, compare results, and build a crop-care observation checklist.</p></div>',unsafe_allow_html=True)
    st.markdown("### 🌿 Crops we support")
    cols=st.columns(4)
    for col,(emoji,name) in zip(cols,[("🌽","Corn"),("🥔","Potato"),("🌾","Rice"),("🌿","Wheat")]):
        with col: st.markdown(f'<div class="tile" style="min-height:110px;text-align:center"><div style="font-size:35px">{emoji}</div><h3>{name}</h3></div>',unsafe_allow_html=True)
    st.caption("AgroLens is a screening assistant. It cannot replace an agricultural expert.")

elif st.session_state.page == "Scan Plant":
    st.title("📷 Scan your plant")
    st.write("Select a crop and upload up to five clear photos of **the same crop**. Each image is assessed separately.")
    crop=st.selectbox("Which crop are you checking?",["Corn","Potato","Rice","Wheat"])
    files=st.file_uploader("Add leaf photos",type=["png","jpg","jpeg","webp"],accept_multiple_files=True)
    st.caption("Tip: Selecting the wrong crop limits the possible predictions and may produce misleading results.")
    if files and len(files)>5: st.warning("Please choose no more than five images.")
    if st.button("✨ Analyze my crop",type="primary",disabled=not files or len(files)>5):
        results=[]
        with st.spinner("Looking closely at your leaves..."):
            for f in files:
                try:
                    im=Image.open(io.BytesIO(f.getvalue())).convert("RGB")
                    results.append({"filename":f.name,"image":im,"result":assessment(im,crop)})
                except Exception as err:
                    st.error(f"Could not read {f.name}: {err}")
        if results:
            labels=[r["result"]["label"] for r in results]
            if len(results)==1: summary="One photo assessed. Add more photos of the same crop to compare observations."
            elif len(set(labels))==1: summary="All photos received the same top prediction. Agreement does not prove the prediction is correct."
            else: summary="Photos received different predictions. Review the leaves and consider expert advice."
            n=sum(r["result"]["uncertain"] for r in results)
            if n: summary+=f" {n} photo(s) also triggered an uncertainty warning."
            st.session_state.expert_pdf=None
            st.session_state.latest={"crop":crop,"results":results,"summary":summary}
            st.session_state.assessments.append({"time":datetime.now().strftime("%d %b %Y %H:%M"),"crop":crop,"summary":summary,"results":[{"filename":x["filename"],"result":x["result"]} for x in results]})
    latest=st.session_state.latest
    if latest:
        st.markdown("## Your crop assessment")
        st.info(latest["summary"])
        for i,item in enumerate(latest["results"],1):
            st.markdown(f"### Leaf {i} · {item['filename']}")
            left,right=st.columns([1,1.2],gap="large")
            with left: st.image(item["image"],use_container_width=True)
            with right: show_result(item["result"])
        st.markdown("### 📄 Expert-ready crop health report")
        st.write("Create a detailed PDF with your leaf photos, possible conditions, model scores, uncertainty flags, and crop-care notes. Add field observations for an expert to review.")
        with st.form("expert_report_details"):
            a,b=st.columns(2)
            with a:
                extent=st.selectbox("What have you observed?",["Not sure","One leaf affected","Several leaves on one plant","Several plants affected","Symptoms spreading across the field"])
                onset=st.text_input("When did you first notice symptoms? (optional)",placeholder="e.g. 3 days ago")
            with b:
                location=st.text_input("Field / location reference (optional)",placeholder="e.g. North plot")
                notes=st.text_area("Additional observations (optional)",placeholder="e.g. recent rainfall, changes in leaf appearance")
            generate=st.form_submit_button("📄 Prepare expert report",type="primary")
        if generate:
            try:
                st.session_state.expert_pdf=expert_report_pdf(latest,{"extent":extent,"onset":onset,"location":location,"notes":notes})
                st.success("Your expert report is ready.")
            except ImportError:
                st.error('PDF library missing. Run: py -m pip install reportlab')
            except Exception as error:
                st.error(f"Could not generate PDF: {error}")
        if st.session_state.get("expert_pdf"):
            st.download_button("⬇️ Download detailed expert report (PDF)",st.session_state.expert_pdf,file_name="AgroLens_Expert_Crop_Report.pdf",mime="application/pdf")
        st.caption("Your results are stored temporarily for this browser session.")

elif st.session_state.page == "Crop Companion":
    st.markdown("""<div class="hero-new" style="padding:30px 35px"><div class="eyebrow">YOUR PERSONAL CROP ASSISTANT</div><h1 style="font-size:38px">🌿 Crop Companion</h1><p>Ask questions, understand your scan, and create a practical field observation checklist.</p></div>""",unsafe_allow_html=True)
    st.caption("Offline, context-aware assistant using built-in crop information — not a generative AI chatbot.")
    tab_chat,tab_check,tab_history=st.tabs(["💬 Ask Companion","🩺 Guided Crop Check","🕘 Scan History"])
    with tab_chat:
        st.selectbox("Crop to ask about",["Rice","Corn","Potato","Wheat"],key="advisor_crop")
        suggestions=["Explain my last scan","Compare my images","Can I trust the confidence score?","How do I take a better leaf photo?"]
        cols=st.columns(2)
        picked=None
        for i,option in enumerate(suggestions):
            with cols[i%2]:
                if st.button(option,use_container_width=True,key=f"suggest_{i}"): picked=option
        for entry in st.session_state.chat:
            with st.chat_message(entry["role"]): st.markdown(entry["content"])
        typed=st.chat_input("Ask about your crop or scan results...")
        question=typed or picked
        if question:
            st.session_state.chat.append({"role":"user","content":question})
            st.session_state.chat.append({"role":"assistant","content":companion_answer(question)})
            st.rerun()
        if st.session_state.chat:
            if st.button("Clear conversation"):
                st.session_state.chat=[]
                st.rerun()
    with tab_check:
        st.markdown("### Build your crop observation plan")
        st.write("Answer four simple questions. AgroLens will create a checklist based on what you observe — **without pretending to diagnose from symptoms alone**.")
        with st.form("guided_crop_check"):
            c1,c2=st.columns(2)
            with c1:
                check_crop=st.selectbox("Which crop?",["Rice","Corn","Potato","Wheat"],key="check_crop")
                symptom=st.selectbox("What do you notice?",["Spots or lesions","Yellowing or discoloration","Wilting or drooping","Other visible change"])
            with c2:
                spread=st.selectbox("How widespread?",["One leaf affected","Several plants affected","Spreading quickly","Not sure"])
                stage=st.selectbox("Plant growth stage",["Young plant","Growing leaves","Flowering / grain stage","Not sure"])
            submitted=st.form_submit_button("🌱 Create my care checklist",type="primary",use_container_width=True)
        if submitted:
            st.session_state.guided_plan=guided_check(check_crop,symptom,spread,stage)
        if st.session_state.get("guided_plan"):
            st.markdown(st.session_state.guided_plan)
            try:
                st.download_button("⬇️ Download observation checklist (PDF)",checklist_pdf(st.session_state.guided_plan),file_name="AgroLens_Crop_Checklist.pdf",mime="application/pdf")
            except ImportError:
                st.error('PDF library missing. Run: py -m pip install reportlab')
    with tab_history:
        st.markdown("### Recent scans in this session")
        if not st.session_state.assessments:
            st.info("No scans yet. Use Scan Plant first, then return here to review them.")
        else:
            for a in reversed(st.session_state.assessments[-10:]):
                with st.expander(f'{a["crop"]} · {a["time"]}'):
                    st.write(a["summary"])
                    for r in a["results"]:
                        st.write(f'{r["filename"]} — {readable_name(r["result"]["label"])}')

else:
    st.title("🌿 About AgroLens")
    st.write("AgroLens is a student-built application for AI-assisted crop health screening. It uses a pretrained MobileNetV2 image classifier adapted to recognize 14 conditions across Corn, Potato, Rice, and Wheat.")
    st.markdown("### How it works")
    st.write("1. Choose a crop.  2. Upload clear leaf photos.  3. Review possible conditions and follow-up guidance.")
    st.markdown("### Project and model evaluation")
    a,b,c=st.columns(3)
    a.metric("Crops","4")
    b.metric("Conditions","14")
    c.metric("V1 test accuracy","93.1%")
    st.write("The dataset contains 10,000 images: 7,000 training, 2,000 validation, and 1,000 test images.")
    st.table({"Experiment":["V1 · Main app model","V2 · Extra rice images","V3 · Fine-tuning + augmentation"],"Held-out test accuracy":["93.1%","92.7%","91.6%"]})
    st.markdown("### Known limitations")
    st.warning("Rice Brown Spot and Rice Leaf Blast are sometimes confused. Model scores are not calibrated guarantees. The crop selector restricts possible outputs, so choosing the wrong crop can mislead results. Multi-image agreement does not establish correctness.")
    st.markdown("### About the Crop Companion")
    st.write("Crop Companion is an offline, rule-based assistant with recent-scan explanations, image comparison, uncertainty guidance, and a guided crop observation checklist. It does not use a generative language model or search the internet.")
    st.caption("This project is for educational screening, not definitive diagnosis or chemical treatment recommendations.")

st.markdown('<div class="footer-new">🌿 AgroLens · Care for every leaf · Educational plant health screening</div>',unsafe_allow_html=True)
