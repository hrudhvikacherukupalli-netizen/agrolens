
from pathlib import Path
import ast
import hashlib
import re

from agrolens_disease_library import validate_library
from agrolens_model_engine import SUPPORTED_CROPS, TOTAL_CLASSES


ROOT = Path(__file__).resolve().parent

APP = ROOT / "AgroLens_Final_app.py"

BACKUP = ROOT / "AgroLens_Final_app_before_integration.py"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def integrate():

    print("=" * 60)
    print("AGROLENS FINAL APPLICATION INTEGRATION")
    print("=" * 60)

    if not APP.is_file() or not BACKUP.is_file():
        raise FileNotFoundError(
            "Application or backup is missing."
        )

    if BACKUP.stat().st_size != 101697:
        raise ValueError(
            "Unexpected backup size. Integration stopped."
        )

    backup_hash = sha256(BACKUP)

    validate_library()

    source = BACKUP.read_text(encoding="utf-8-sig")

    changes = []

    def replace(old, new):

        nonlocal source

        count = source.count(old)

        if count == 0:
            raise ValueError(
                f"Required source text not found:\n{old[:180]}"
            )

        source = source.replace(old, new)

        changes.append(
            f"Updated {count} occurrence(s): {old[:65]}"
        )

    def replace_section(start, end, new):

        nonlocal source

        first = source.index(start)
        last = source.index(end, first + len(start))

        source = (
            source[:first]
            + new
            + "\n\n"
            + source[last:]
        )

        changes.append(f"Replaced section: {start[:65]}")

    def replace_function(name, new):

        nonlocal source

        tree = ast.parse(source)

        node = next(
            (
                item for item in tree.body
                if isinstance(item, ast.FunctionDef)
                and item.name == name
            ),
            None,
        )

        if node is None:
            raise ValueError(
                f"Function not found: {name}"
            )

        lines = source.splitlines(keepends=True)

        start = node.lineno - 1

        if node.decorator_list:
            start = min(
                x.lineno for x in node.decorator_list
            ) - 1

        lines[start:node.end_lineno] = [
            new.strip() + "\n"
        ]

        source = "".join(lines)

        changes.append(f"Updated function: {name}")

    # ========================================================
    # 1. CONNECT MODEL ENGINE AND DISEASE LIBRARY
    # ========================================================

    replace_section(
        'MODEL_PATH = "plant_disease_model.pth"',
        "# AGROLENS GARDEN",
        '''from agrolens_model_engine import (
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
}'''
    )

    replace_section(
        "@st.cache_resource\ndef get_app_model():",
        'if "assessments" not in st.session_state:',
        "# Models are loaded on demand by the model engine."
    )

    replace_function(
        "assessment",
        '''
def assessment(image, crop):
    return predict_crop(image, crop)
'''
    )

    # ========================================================
    # 2. UPDATE CROP SELECTORS AND HOMEPAGE
    # ========================================================

    for old in (
        '["Corn","Potato","Rice","Wheat"]',
        '["Rice","Corn","Potato","Wheat"]',
        '["Corn", "Potato", "Rice", "Wheat"]',
        '["Rice", "Corn", "Potato", "Wheat"]',
        '["Wheat", "Rice", "Corn", "Potato"]',
    ):
        if old in source:
            replace(old, "list(SUPPORTED_CROPS)")

    replace(
        '[("🌽","Corn"),("🥔","Potato"),'
        '("🌾","Rice"),("🌿","Wheat")]',
        '[(CROP_ICONS[crop], crop) '
        'for crop in SUPPORTED_CROPS]'
    )

    replace(
        'b.metric("Conditions screened","14")',
        'b.metric("Conditions screened", str(TOTAL_CLASSES))'
    )

    # ========================================================
    # 3. UPDATE SCANNER AND RESULT INFORMATION
    # ========================================================

    replace(
        'Image.open(io.BytesIO(f.getvalue())).convert("RGB")',
        'ImageOps.exif_transpose('
        'Image.open(io.BytesIO(f.getvalue()))).convert("RGB")'
    )

    replace(
        "from PIL import Image",
        "from PIL import Image, ImageOps"
    )

    replace(
        'st.write(info["summary"])\n'
        '        for tip in info["suggestions"]:',
        '''st.write(info["summary"])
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
        for tip in info["suggestions"]:'''
    )

    replace_section(
        '        if latest["crop"]=="Wheat"',
        '        for i,item in enumerate(latest["results"],1):',
        '''        st.warning(
            "**Known model limitation:** "
            + CROP_LIMITATIONS[latest["crop"]]
            + " Seek expert confirmation before treatment."
        )'''
    )

    # ========================================================
    # 4. MULTILINGUAL CROP COMPANION
    # ========================================================

    replace_section(
        "CROP_ALIASES = {",
        "def crop_from_question(question):",
        "# Crop and disease aliases are imported from the library."
    )

    replace_function(
        "hindi_local_answer",
        '''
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
        f"**{heading}**\\n\\n"
        "अभी ऑनलाइन अनुवाद उपलब्ध नहीं है। "
        "यह सामान्य ऑफलाइन कृषि मार्गदर्शन है।\\n\\n"
        "- प्रभावित पत्तियों की साफ तस्वीर लें।\\n"
        "- आसपास के पौधों में भी लक्षण देखें।\\n"
        "- रोग के फैलाव और मौसम की जानकारी लिखें।\\n"
        "- बिना पुष्टि के उपचार का निर्णय न लें।\\n"
        "- स्थानीय कृषि विशेषज्ञ से सलाह लें।\\n\\n"
        "रोग की विस्तृत जानकारी के लिए अंग्रेज़ी में पूछें "
        "या इंटरनेट उपलब्ध होने पर फिर प्रयास करें।"
    )
'''
    )

    replace_function(
        "answer_in_language",
        '''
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
'''
    )

    replace(
        'st.session_state.get("advisor_crop", "Rice")',
        'st.session_state.get("advisor_crop", "Corn")'
    )

    replace(
        'latest_scan["crop"] if latest_scan else "Rice"',
        'latest_scan["crop"] if latest_scan else "Corn"'
    )

    replace(
        'The model scored **93.1%** on its original test set '
        'but has made confident mistakes on unfamiliar photos, '
        'especially Wheat Yellow Rust.',
        'External-photo testing showed that the models can '
        'make confident mistakes, particularly for several '
        'Apple and Tomato conditions.'
    )

    replace_section(
        '    if has("yellow rust", "stripe rust")',
        '    if key and has("symptom",',
        '''    if has(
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
                    "**" + info["title"] + "**\\\\n"
                    + info["summary"] + "\\\\n"
                    + "\\\\n".join(
                        "- " + symptom
                        for symptom in info["symptoms"]
                    )
                )

            return (
                "\\\\n\\\\n".join(descriptions)
                + "\\\\n\\\\nSymptoms can overlap. "
                "Seek expert confirmation."
            )
'''.replace("\\\\n", "\\n")
    )

    replace(
        '''return f"**{info['title']}**\\n\\n{info['summary']}\\n\\nThis description is general information, not confirmation of your plant's condition."''',
        '''symptoms = "\\n".join(
            "- " + symptom
            for symptom in info["symptoms"]
        )
        return (
            f"**{info['title']}**\\n\\n"
            + info["summary"]
            + "\\n\\n**Characteristic symptoms**\\n"
            + symptoms
            + "\\n\\n" + info["follow_up"]
            + "\\n\\nGeneral information, not a diagnosis."
        )'''
    )

    replace(
        "Corn, Potato, Rice, and Wheat",
        "Corn, Potato, Apple, and Tomato"
    )

    replace(
        "**14 crop-condition classes**",
        "**21 crop-condition classes**"
    )

    replace(
        "AgroLens uses a **MobileNetV2** image classifier "
        "trained for 14 crop-condition classes.",
        "AgroLens uses **MobileNetV2 and EfficientNet-B0** "
        "models covering 21 crop-condition classes."
    )

    # ========================================================
    # 5. CARE PLAN
    # ========================================================

    replace_section(
        '    if crop == "Wheat" and "Wheat___Brown_Rust"',
        '    return [{"task": t, "done": False}',
        '''    for label in dict.fromkeys(labels):
        info = DISEASE_INFO.get(label)
        if info:
            tasks.append(info["follow_up"])
    tasks = list(dict.fromkeys(tasks))'''
    )

    # ========================================================
    # 6. FARMER TOOLKIT
    # ========================================================

    replace(
        'st.write(chosen_info["summary"])',
        '''st.write(chosen_info["summary"])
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
        st.info(chosen_info["follow_up"])'''
    )

    replace_section(
        '            if library_crop == "Wheat"',
        '        if st.button("💬 Ask Crop Companion',
        '''            st.caption(
                "Symptoms may overlap. "
                + CROP_LIMITATIONS[library_crop]
            )'''
    )

    replace(
        "The 14-class image model has not been trained",
        "The 21-category classification system "
        "has not been trained"
    )

    replace_section(
        '                if dcrop == "Wheat":',
        '            elif pattern == "General yellowing":',
        '''                if dcrop == "Corn":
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
                    )'''
    )

    # ========================================================
    # 7. ABOUT PAGE AND EVALUATION RESULTS
    # ========================================================

    replace(
        "14 crop-condition categories",
        "21 crop-condition categories"
    )

    replace(
        "Pick Corn, Potato, Rice, or Wheat",
        "Pick Corn, Potato, Apple, or Tomato"
    )

    replace(
        "A fine-tuned MobileNetV2 processes the image "
        "and produces scores for 14 crop-condition classes.",
        "The selected MobileNetV2 or EfficientNet-B0 model "
        "processes the image and ranks conditions for that crop."
    )

    replace_section(
        '        b.metric("Classification categories","14")',
        '        st.write("**Privacy:**',
        '''        b.metric(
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
'''
    )

    # ========================================================
    # 8. VALIDATE THE INTEGRATED SOURCE
    # ========================================================

    tree = ast.parse(source)

    compile(
        source,
        str(APP),
        "exec",
    )

    outdated = [
        "Rice___",
        "Wheat___",
        '"Rice"',
        '"Wheat"',
        "14 crop-condition",
        "14-class",
        "93.1%",
    ]

    remaining = [
        term for term in outdated
        if term in source
    ]

    if remaining:
        raise ValueError(
            f"Outdated references remain: {remaining}"
        )

    functions = {
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }

    required_functions = {
        "assessment",
        "show_result",
        "companion_answer",
        "answer_in_language",
        "guided_check",
        "build_care_tasks",
        "expert_report_pdf",
        "checklist_pdf",
        "navigate",
    }

    missing = required_functions - functions

    if missing:
        raise ValueError(
            f"Missing application features: {sorted(missing)}"
        )

    if sha256(BACKUP) != backup_hash:
        raise RuntimeError(
            "Backup integrity check failed."
        )

    # Write only after all static checks have passed.

    temporary = ROOT / "AgroLens_Final_app.integration.tmp"

    temporary.write_text(
        source,
        encoding="utf-8",
    )

    temporary.replace(APP)

    print("\nINTEGRATION CHANGES")
    print("-" * 60)

    for change in changes:
        print("PASS:", change)

    print("\nFINAL VALIDATION")
    print("-" * 60)

    print("Model engine connection: PASS")
    print("Disease library connection: PASS")
    print("Python syntax validation: PASS")
    print("Outdated reference check: PASS")
    print("Required function preservation: PASS")
    print("Backup integrity: PASS")

    print(f"Supported crops: {len(SUPPORTED_CROPS)}")
    print(f"Classification categories: {TOTAL_CLASSES}")
    print(f"Integrated file size: {APP.stat().st_size} bytes")

    print("\n" + "=" * 60)
    print("AGROLENS STATIC INTEGRATION: SUCCESS")
    print("=" * 60)

    print(
        "Interactive Streamlit testing is still required."
    )


if __name__ == "__main__":
    integrate()
