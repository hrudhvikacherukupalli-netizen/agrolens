import textwrap
import csv
import io
import re
from xml.sax.saxutils import escape as xml_escape
from datetime import datetime
from html import escape

import streamlit as st
import agrolens_ui as ui
import agrolens_workspace as ws
import torch
import torch.nn as nn

from PIL import Image, ImageOps
from torchvision import models
from torchvision.models import MobileNet_V2_Weights


# ============================================================
# PAGE SETTINGS
# ============================================================

st.set_page_config(
    page_title="AgroLens",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CLEAN CSS
# ============================================================




# ============================================================
# MODEL
# ============================================================

from agrolens_model_engine import (
    SUPPORTED_CROPS,
    CROP_ICONS,
    TOTAL_CLASSES,
    predict_crop,
    readable_name,
)

from agrolens_disease_library import (
    DISEASE_INFO,
    CROP_ALIASES,
    HINDI_DISEASE_ALIASES,
    get_crop_conditions,
    validate_library,
)

validate_library()

CROP_LIMITATIONS = {
    "Corn": (
        "Common Rust and other corn leaf diseases may be "
        "confused on unfamiliar photographs."
    ),
    "Potato": (
        "Early Blight, Late Blight and healthy foliage "
        "can still be confused in field photographs."
    ),
    "Apple": (
        "External-photo testing showed particular weakness "
        "for Black Rot and Cedar Apple Rust. A high Apple "
        "Scab score does not rule out these conditions."
    ),
    "Tomato": (
        "External-photo testing showed limited reliability "
        "for several tomato conditions, particularly Target "
        "Spot, Yellow Leaf Curl Virus and Spider Mite damage."
    ),
}

# AGROLENS GARDEN — FOUR-PAGE FARMER-FIRST EXPERIENCE



# Models are loaded on demand by the model engine.

ws.restore()

if "assessments" not in st.session_state:
    st.session_state.assessments = []
if "latest" not in st.session_state:
    st.session_state.latest = None
if "chat" not in st.session_state:
    st.session_state.chat = []
if "page" not in st.session_state:
    st.session_state.page = "Home"


NAV = [
    ("Overview", "Home"),
    ("Crop Intelligence", "Scan Plant"),
    ("Care Plan", "My Care Plan"),
    ("Crop Companion", "Crop Companion"),
    ("Farmer's Toolkit", "Farmer's Toolkit"),
    ("My Farm", "My Farm"),
    ("Field Outlook", "Field Outlook"),
    ("Disease Atlas", "Disease Atlas"),
    ("Insights", "Insights"),
    ("Learn & About", "Learn & About"),
]


def navigate(destination):
    ws.save()
    st.session_state.page = destination
    st.rerun()


# Keep the native Streamlit theme dark during initial integration.
# Full native-widget light theme compatibility will be tested later.

ui.apply_theme(st.session_state.get("workspace_theme", "Dark"))


with st.sidebar:

    ui.brand()
    st.selectbox("Appearance", ["Dark", "Light"], key="workspace_theme", on_change=ws.save)

    st.caption("WORKSPACE")

    with st.container(key="agrolens_navigation"):

        for label, destination in NAV:

            active = st.session_state.page == destination

            if st.button(
                label,
                key="workspace_nav_" + destination,
                type="primary" if active else "secondary",
                use_container_width=True,
            ):
                if not active:
                    navigate(destination)

    st.divider()

    st.caption("SUPPORTED CROPS")

    st.write("Corn · Potato · Apple · Tomato")

    st.caption(
        "21 crop-condition classes. "
        "Educational screening, not a confirmed diagnosis."
    )


# Compact heading for the main workspace.

st.caption(
    "AGROLENS 2.0  /  "
    + next(
        (
            label.upper()
            for label, destination in NAV
            if destination == st.session_state.page
        ),
        "WORKSPACE",
    )
)


def assessment(image, crop):
    return predict_crop(image, crop)


def show_result(result):
    label=result["label"]
    ui.result_card(readable_name(label), result["confidence"])
    if result["uncertain"]:
        st.warning("⚠️ This result needs a second look. The model has a low top score or close alternatives. Try another photo and consider expert advice.")
    else:
        st.info("The model favors this condition. Even a high score cannot guarantee a correct diagnosis.")
    st.markdown("**Top model predictions**")
    ws.prediction_chart(result, readable_name)
    st.progress(result["confidence"]/100,text=f'{readable_name(label)} · {result["confidence"]:.1f}%')
    for alt,score in result["alternatives"]:
        st.progress(score/100,text=f'{readable_name(alt)} · {score:.1f}%')
    info=DISEASE_INFO.get(label)
    if info:
        st.markdown("### 🌱 What you can do")
        st.write(info["summary"])
        st.caption(
            info["category"] + " | " + info["pathogen"]
        )
        with st.expander("Symptoms to check"):
            for symptom in info["symptoms"]:
                st.markdown("- " + symptom)
            st.markdown("**Favorable conditions**")
            for factor in info["favorable_conditions"]:
                st.markdown("- " + factor)
            st.info(info["follow_up"])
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
# Crop and disease aliases are imported from the library.

def crop_from_question(question):
    q = question.casefold()
    for crop, aliases in CROP_ALIASES.items():
        if any(re.search(r"(?<![\w])" + re.escape(a) + r"(?![\w])", q) for a in aliases):
            return crop
    return None


def hindi_local_answer(question, crop, chosen, latest):

    q = question.casefold()

    key = next(
        (
            label
            for label, names in HINDI_DISEASE_ALIASES.items()
            if label.startswith(crop + "___")
            and any(name in q for name in names)
        ),
        None,
    )

    if not key and chosen in DISEASE_INFO:
        if DISEASE_INFO[chosen]["crop"] == crop:
            key = chosen

    if not key and latest and latest["crop"] == crop:
        if latest["results"]:
            key = latest["results"][0]["result"]["label"]

    heading = DISEASE_INFO[key]["title"] if key else crop

    return (
        f"**{heading}**\n\n"
        "अभी ऑनलाइन अनुवाद उपलब्ध नहीं है। "
        "यह सामान्य ऑफलाइन कृषि मार्गदर्शन है।\n\n"
        "- प्रभावित पत्तियों की साफ तस्वीर लें।\n"
        "- आसपास के पौधों में भी लक्षण देखें।\n"
        "- रोग के फैलाव और मौसम की जानकारी लिखें।\n"
        "- बिना पुष्टि के उपचार का निर्णय न लें।\n"
        "- स्थानीय कृषि विशेषज्ञ से सलाह लें।\n\n"
        "रोग की विस्तृत जानकारी के लिए अंग्रेज़ी में पूछें "
        "या इंटरनेट उपलब्ध होने पर फिर प्रयास करें।"
    )


def answer_in_language(question, language_code):

    crop = (
        crop_from_question(question)
        or st.session_state.get("advisor_crop", "Corn")
    )

    latest = st.session_state.get("latest")

    chosen = st.session_state.get(
        "advisor_condition",
        "Choose a condition",
    )

    if language_code == "en":
        answer = companion_answer(question)
        return question, answer, answer, None

    try:
        english_question = translate_crop_text(
            question, language_code, "en"
        )

        english_answer = companion_answer(
            english_question
        )

    except Exception as err:

        if language_code == "hi":
            answer = hindi_local_answer(
                question, crop, chosen, latest
            )
            return (
                question,
                answer,
                None,
                "Using limited offline Hindi guidance.",
            )

        return (
            question,
            None,
            None,
            "Translation unavailable. Please try English "
            "or retry later. "
            f"({type(err).__name__})",
        )

    try:
        translated_answer = translate_crop_text(
            english_answer, "en", language_code
        )

        return (
            question,
            translated_answer,
            english_answer,
            None,
        )

    except Exception as err:
        return (
            question,
            english_answer,
            english_answer,
            "Reply translation unavailable. "
            "Showing the English answer. "
            f"({type(err).__name__})",
        )


def companion_answer(question):
    """Conservative offline FAQ assistant, grounded in selected crop/condition and scan."""
    q = re.sub(r"\s+", " ", question.lower()).strip()
    crop = crop_from_question(question) or st.session_state.get("advisor_crop", "Corn")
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
                "External-photo testing showed that the models can make confident mistakes, particularly for several Apple and Tomato conditions. "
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

    if has(
        "difference between", "difference",
        "distinguish", "versus", " vs "
    ):
        matches = [
            label for label in crop_labels
            if label.split("___", 1)[1]
            .replace("_", " ").lower() in q
        ]

        if len(matches) >= 2:
            descriptions = []

            for label in matches[:2]:
                info = DISEASE_INFO[label]
                descriptions.append(
                    "**" + info["title"] + "**\n"
                    + info["summary"] + "\n"
                    + "\n".join(
                        "- " + symptom
                        for symptom in info["symptoms"]
                    )
                )

            return (
                "\n\n".join(descriptions)
                + "\n\nSymptoms can overlap. "
                "Seek expert confirmation."
            )


    if key and has("symptom", "sign", "look like", "what is", "explain", "cause", "meaning", "about", "identify"):
        info = DISEASE_INFO[key]
        symptoms = "\n".join(
            "- " + symptom
            for symptom in info["symptoms"]
        )
        return (
            f"**{info['title']}**\n\n"
            + info["summary"]
            + "\n\n**Characteristic symptoms**\n"
            + symptoms
            + "\n\n" + info["follow_up"]
            + "\n\nGeneral information, not a diagnosis."
        )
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
        return "AgroLens supports **Corn, Potato, Apple, and Tomato**, with **21 crop-condition classes** in total. It cannot identify every possible plant problem."
    if has("how does", "how it works", "model", "mobilenet"):
        return "AgroLens uses **MobileNetV2 and EfficientNet-B0** models covering 21 crop-condition classes. You choose the crop, supply a photo, and the app ranks conditions for that crop. See **Learn & About** for evaluation and limitations."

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
    for label in dict.fromkeys(labels):
        info = DISEASE_INFO.get(label)
        if info:
            tasks.append(info["follow_up"])
    tasks = list(dict.fromkeys(tasks))

    return [{"task": t, "done": False} for t in tasks]


def start_care_plan():
    latest = st.session_state.latest
    if latest:
        for key in list(st.session_state):
            if key.startswith("care_") and key[5:].isdigit():
                del st.session_state[key]
        st.session_state.care_tasks = build_care_tasks(latest)
        st.session_state.care_source = latest["crop"] + " · " + datetime.now().strftime("%d %b %Y %H:%M")
        st.session_state.page = "My Care Plan"
        ws.save()


def render_recent():
    if not st.session_state.assessments:
        st.info("No scans recorded yet. Scan a crop to get started.")
        return
    for a in reversed(st.session_state.assessments[-8:]):
        with st.expander(f'{a["crop"]} · {a["time"]}'):
            st.write(a["summary"])
            for item in a["results"]:
                st.write(f'{item["filename"]} — {readable_name(item["result"]["label"])}')



if st.session_state.page == "Home":

    ui.workspace_hero()

    left, right, _ = st.columns([1.4, 1.4, 1])

    with left:
        if st.button(
            "New crop assessment",
            type="primary",
            use_container_width=True,
            key="hero_scan",
        ):
            navigate("Scan Plant")

    with right:
        if st.button(
            "Ask AgroLens",
            use_container_width=True,
            key="hero_voice",
        ):
            navigate("Crop Companion")

    ui.section_header(
        "Workspace overview",
        "Your crop intelligence tools and current activity.",
    )

    a, b, c, d = st.columns(4)

    a.metric("Supported crops", len(SUPPORTED_CROPS))
    b.metric("Conditions screened", TOTAL_CLASSES)
    c.metric("Saved scans", len(st.session_state.assessments))

    tasks = st.session_state.care_tasks

    completed = sum(bool(task["done"]) for task in tasks)

    d.metric(
        "Care tasks completed",
        f"{completed}/{len(tasks)}",
    )

    ui.section_header(
        "Your workspace",
        "Explore crop health, organize observations and access guidance.",
    )

    features = [
        (
            "Crop Intelligence",
            "Upload leaf photographs or use your camera "
            "to explore AI crop assessments.",
            "scan",
            "Scan Plant",
        ),
        (
            "Care Plan",
            "Turn your latest assessment into an "
            "observation checklist and track your tasks.",
            "calendar",
            "My Care Plan",
        ),
        (
            "Crop Companion",
            "Ask crop questions through text or voice "
            "in supported languages.",
            "chat",
            "Crop Companion",
        ),
        (
            "Farmer's Toolkit",
            "Explore diseases, compare symptoms, "
            "check weather, plan crops and farm costs.",
            "tools",
            "Farmer's Toolkit",
        ),
    ]

    for start in range(0, len(features), 2):

        columns = st.columns(2, gap="large")

        for column, feature in zip(
            columns,
            features[start:start + 2],
        ):
            title, description, icon_name, destination = feature

            with column:

                ui.feature_card(
                    title,
                    description,
                    icon_name,
                )

                if st.button(
                    "Open " + title,
                    key="feature_" + destination,
                    use_container_width=True,
                ):
                    navigate(destination)

    ui.section_header(
        "Field decision tools",
        "Investigate symptoms and compare farm scenarios.",
    )

    tool_a, tool_b = st.columns(2, gap="large")

    with tool_a:

        ui.feature_card(
            "Disease or deficiency?",
            "Explore possible nutrient, environmental "
            "and disease-related symptom clues.",
            "search",
        )

        if st.button(
            "Open Problem Checker",
            key="home_diff",
            use_container_width=True,
        ):
            navigate("Farmer's Toolkit")

    with tool_b:

        ui.feature_card(
            "Farm Economics Lab",
            "Compare your costs and explore "
            "hypothetical revenue scenarios.",
            "chart",
        )

        if st.button(
            "Open Economics Lab",
            key="home_econ",
            use_container_width=True,
        ):
            navigate("Farmer's Toolkit")

    ui.section_header(
        "Supported crops",
        "Four crop-specific classification systems.",
    )

    for column, crop in zip(
        st.columns(4),
        SUPPORTED_CROPS,
    ):
        with column:

            ui.feature_card(
                crop,
                str(len(get_crop_conditions(crop)))
                + " supported conditions",
                "farm",
            )

    ui.section_header(
        "Recent assessments",
        "Activity saved on this computer.",
    )

    render_recent()

    st.info(
        "AgroLens provides educational AI screening, "
        "not a confirmed diagnosis. "
        "Even high model scores can be wrong."
    )


elif st.session_state.page == "Scan Plant":
    ui.page_header("Crop Intelligence", "Choose a crop and analyze leaf photographs.", "AI ASSESSMENT")
    st.write("**1. Choose your crop.  2. Take or upload a photo.  3. View your assessment and care plan.**")
    crop=st.selectbox("Which crop are you checking?",list(SUPPORTED_CROPS))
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
                    im=ImageOps.exif_transpose(Image.open(io.BytesIO(f.getvalue()))).convert("RGB")
                    ws.photo_check(im)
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
            ws.save()
            st.success("Assessment ready. Scroll down to see your results.")
    latest=st.session_state.latest
    if latest:
        st.markdown("## Your latest assessment")
        st.caption("Showing the latest scan in this browser session. A new scan replaces this display.")
        st.info(latest["summary"])
        st.warning(
            "**Known model limitation:** "
            + CROP_LIMITATIONS[latest["crop"]]
            + " Seek expert confirmation before treatment."
        )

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
    ui.page_header("My Care Plan", "Organize your observations and monitor crop changes.", "CROP MANAGEMENT")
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
    st.caption("Care-plan progress is saved locally on this computer.")

elif st.session_state.page == "Crop Companion":
    ui.page_header("Crop Companion", "Ask about symptoms, scan results, photo tips and next steps.", "AGRICULTURAL GUIDANCE")
    st.info("The crop-answer engine uses built-in knowledge and recent scan context. Optional voice transcription, translation and spoken replies use online services and require internet access. This is not a confirmed diagnosis service.")
    tab_chat,tab_check,tab_history=st.tabs(["💬 Chat","🩺 Guided crop check","🕘 Recent scans"])
    with tab_chat:
        latest_scan = st.session_state.get("latest")
        crop_options = list(SUPPORTED_CROPS)
        if "advisor_crop" not in st.session_state:
            st.session_state.advisor_crop = latest_scan["crop"] if latest_scan else "Corn"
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
                check_crop=st.selectbox("Which crop?",list(SUPPORTED_CROPS),key="check_crop")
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
        library_crop = st.selectbox("Choose a crop", list(SUPPORTED_CROPS), key="library_crop")
        library_labels = [key for key in DISEASE_INFO if key.startswith(library_crop + "___")]
        library_names = {readable_name(key).split(" — ", 1)[-1]: key for key in library_labels}
        library_choice = st.selectbox("Condition", list(library_names), key="library_condition")
        chosen_key = library_names[library_choice]
        chosen_info = DISEASE_INFO[chosen_key]
        st.markdown("### " + chosen_info["title"])
        st.write(chosen_info["summary"])
        st.caption(
            chosen_info["category"]
            + " | "
            + chosen_info["pathogen"]
        )
        st.markdown("**Characteristic symptoms**")
        for symptom in chosen_info["symptoms"]:
            st.markdown("- " + symptom)
        st.markdown("**Favorable conditions**")
        for factor in chosen_info["favorable_conditions"]:
            st.markdown("- " + factor)
        st.info(chosen_info["follow_up"])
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
            st.caption(
                "Symptoms may overlap. "
                + CROP_LIMITATIONS[library_crop]
            )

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
        st.write("Record a crop, planting date, and field tasks. Progress is saved locally on this computer.")
        if "planner_tasks" not in st.session_state:
            st.session_state.planner_tasks = []
        with st.form("planner_add_task", clear_on_submit=True):
            pcrop = st.selectbox("Crop", list(SUPPORTED_CROPS), key="planner_crop")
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
                ws.save()
                st.rerun()
        else:
            st.info("No field tasks yet. Add your first task above.")
        st.caption("This planner does not prescribe crop-specific watering, fertilizing, or pesticide schedules. Consult local agricultural guidance for those decisions.")


    with tab_differential:
        st.subheader("🔬 Disease or nutrient stress?")
        st.write("Yellowing, spotting and poor growth can have multiple causes. Answer a few observation questions to see **possibilities to investigate**, not a diagnosis.")
        st.warning("This is an educational rule-based guide, NOT an AI deficiency classifier. The 21-category classification system has not been trained to recognize nutrient deficiencies or environmental stress.")
        dcrop = st.selectbox("Crop you are observing", list(SUPPORTED_CROPS), key="diff_crop")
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
                if dcrop == "Corn":
                    possibilities.append(
                        "**Corn rust comparison:** "
                        "Common Rust may produce raised "
                        "reddish-brown pustules. "
                        "Other rust diseases can look similar."
                    )
                elif dcrop == "Apple":
                    possibilities.append(
                        "**Apple rust comparison:** "
                        "Cedar Apple Rust can cause "
                        "yellow-orange spots. Inspect both "
                        "leaf surfaces and seek confirmation."
                    )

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
        crop_fin = st.selectbox("Crop", list(SUPPORTED_CROPS), key="econ_crop")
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

elif st.session_state.page in ("My Farm", "Field Outlook", "Disease Atlas", "Insights"):
    ws.render(st.session_state.page, SUPPORTED_CROPS, DISEASE_INFO, readable_name)

else:
    st.title("📚 Learn about AgroLens")
    st.write("A practical crop-screening tool for farmers and a transparent machine-learning project for students and teachers.")
    tab_faq,tab_how,tab_project=st.tabs(["❓ Frequently asked questions","⚙️ How it works","🎓 Project details"])
    with tab_faq:
        faqs=[
            ("Can I take a photo instead of uploading one?","Yes. Open **Scan Plant**, select **Take a photo**, and allow your browser to use the camera. You can also choose **Upload photos** for pictures already saved on your device."),
            ("Is the disease diagnosis confirmed?","No. AgroLens estimates which supported condition an image most resembles. A local agricultural expert may be needed to confirm the cause."),
            ("Which crops does AgroLens support?","Corn, Potato, Apple, and Tomato. It currently recognizes 21 crop-condition categories, including healthy leaves."),
            ("What kind of photo works best?","Use even natural light, keep the leaf sharp, and show the affected area clearly. A close-up plus a wider view can help document symptoms."),
            ("What if the result is wrong or uncertain?","Take another photo, compare visible symptoms, and consult an expert. Some errors are highly confident, so a high score does not guarantee correctness."),
            ("Can AgroLens tell me which pesticide to use?","No. It does not prescribe pesticides or chemical dosages. Consult local agricultural guidance before any treatment."),
            ("What does the model score mean?","It shows how strongly the model favors one of the supported conditions for the crop you selected. It is not a calibrated probability that the diagnosis is correct."),
            ("Can I check more than one leaf?","Yes. Upload up to five photos of the same crop. AgroLens evaluates each separately and tells you whether predictions agree."),
            ("Can I download a report?","Yes. After scanning, enter optional field observations and generate a detailed PDF report to discuss with an agricultural expert."),
            ("Are my previous scans saved forever?","Scan summaries and care-plan progress are saved locally. Original photos and the latest report remain session-only. Export records for backup."),
            ("Does the chatbot use ChatGPT or the internet?","No. Crop Companion is a working offline, rule-based helper using built-in disease information and your recent scan results."),
        ]
        for q,a in faqs:
            with st.expander(q):
                st.markdown(a)
    with tab_how:
        st.markdown("### From a leaf photo to useful guidance")
        for num,title,desc in [
            ("01","Choose the crop","Pick Corn, Potato, Apple, or Tomato so AgroLens compares the appropriate categories."),
            ("02","Capture or upload","Use your device camera or select up to five photos from your gallery."),
            ("03","Prepare the image","The photo is resized and normalized using the same image transformations used for model evaluation."),
            ("04","Run the neural network","The selected MobileNetV2 or EfficientNet-B0 model processes the image and ranks conditions for that crop."),
            ("05","Review the assessment","AgroLens displays the top condition, other supported possibilities, and important limitations."),
            ("06","Follow up","Create a care checklist, ask the offline companion, and download a report for expert review."),
        ]:
            ui.feature_card(title, desc, "info")
    with tab_project:
        st.markdown("### Behind the AI — teacher's view")
        a,b,c=st.columns(3)
        a.metric("Supported crops","4")
        b.metric(
            "Classification categories", str(TOTAL_CLASSES)
        )
        c.metric("Model checkpoints", "4")

        st.write(
            "**Architecture:** MobileNetV2 for Corn; "
            "EfficientNet-B0 for Potato, Apple and Tomato."
        )

        st.write(
            "**Dataset sources:** Original crop dataset, "
            "PlantVillage, PlantDoc and additional potato "
            "field imagery."
        )

        st.markdown("### Selected production models")

        st.table({
            "Crop": [
                "Corn", "Potato", "Apple", "Tomato"
            ],
            "Checkpoint": [
                "Original", "V3", "V1", "V1"
            ],
            "Categories": [4, 3, 4, 10],
            "Architecture": [
                "MobileNetV2",
                "EfficientNet-B0",
                "EfficientNet-B0",
                "EfficientNet-B0",
            ],
        })

        st.markdown("### External-photo screening")

        st.table({
            "Crop": [
                "Corn", "Potato", "Apple", "Tomato"
            ],
            "Correct / total": [
                "12 / 18",
                "13 / 20",
                "10 / 17",
                "18 / 54",
            ],
            "Agreement with assigned labels": [
                "66.67%",
                "65.00%",
                "58.82%",
                "33.33%",
            ],
            "Visually plausible subset": [
                "69.23% (9/13)",
                "81.25% (13/16)",
                "46.15% (6/13)",
                "39.47% (15/38)",
            ],
        })

        st.caption(
            "Small manually collected external-photo sets. "
            "Duplicate screening was performed, but source "
            "labels were not independently verified. "
            "These are exploratory screening results, "
            "not certified diagnostic accuracy."
        )

        st.markdown("### Controlled dataset test results")

        st.table({
            "Model": [
                "Potato V3",
                "Apple V1",
                "Tomato V1",
            ],
            "Correct / total": [
                "1115 / 1115",
                "316 / 317",
                "1808 / 1813",
            ],
            "Test accuracy": [
                "100.00%",
                "99.68%",
                "99.72%",
            ],
        })

        st.caption(
            "These models used different datasets and test "
            "splits. Controlled dataset accuracy should not "
            "be interpreted as real-world diagnostic accuracy."
        )

        st.markdown("### Known limitations")

        for crop in SUPPORTED_CROPS:
            st.write(
                "**" + crop + ":** "
                + CROP_LIMITATIONS[crop]
            )

        st.warning(
            "High model scores can be wrong. The system "
            "cannot recognize every plant condition, verify "
            "the selected crop, estimate disease severity "
            "or replace professional field diagnosis."
        )


        st.write("**Privacy:** This version does not automatically upload scans to a remote database. Scan summaries, farm records and tasks are saved in a local SQLite database. Photos and chat remain session-only. Online weather, speech and translation features send relevant requests to external services.")
        st.caption("AgroLens is an educational crop-screening project, not a certified agricultural diagnostic system.")

ws.save()
ui.footer()

# Navigation at the bottom in normal document flow; no fixed overlay.
# Fixed bottom dock uses actual Streamlit buttons, not non-functional HTML links.
st.caption("QUICK NAVIGATION")
with st.container(key="agrolens_bottom_dock"):
    dock_cols = st.columns([1, 1, 1.15, 1.25, 1.05, 0.8], gap="small")
    for col, (label, destination) in zip(dock_cols, [entry for entry in NAV if entry[1] not in ("My Farm", "Field Outlook", "Disease Atlas", "Insights")]):
        with col:
            active = st.session_state.page == destination
            if st.button(label, key="dock_" + destination,
                         type="primary" if active else "secondary",
                         use_container_width=True):
                if not active:
                    navigate(destination)


