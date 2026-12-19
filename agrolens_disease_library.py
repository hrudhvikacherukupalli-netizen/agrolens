
# ============================================================
# AGROLENS - CROP HEALTH KNOWLEDGE LIBRARY
# ============================================================

from agrolens_model_engine import (
    ALL_CLASSES,
    SUPPORTED_CROPS,
    EXPECTED_CLASSES,
)


def condition(
    title,
    crop,
    category,
    pathogen,
    summary,
    symptoms,
    favorable_conditions,
    suggestions,
    follow_up,
):
    return {
        "title": title,
        "crop": crop,
        "category": category,
        "pathogen": pathogen,
        "summary": summary,
        "symptoms": symptoms,
        "favorable_conditions": favorable_conditions,
        "suggestions": suggestions,
        "follow_up": follow_up,
    }


def healthy_condition(crop):

    return condition(
        title=f"Healthy {crop}",
        crop=crop,
        category="Healthy",
        pathogen="Not applicable",
        summary=(
            f"The image appears consistent with healthy "
            f"{crop.lower()} foliage among the supported "
            "classification categories. This does not "
            "rule out every possible plant health problem."
        ),
        symptoms=[
            "Generally consistent leaf coloration.",
            "No obvious characteristic disease lesions.",
            "No clearly visible major tissue damage.",
        ],
        favorable_conditions=[
            "Suitable soil moisture.",
            "Balanced plant nutrition.",
            "Appropriate growing conditions.",
        ],
        suggestions=[
            "Continue regular crop monitoring.",
            "Maintain appropriate irrigation and nutrition.",
            "Inspect new growth for unusual symptoms.",
            "Use healthy planting material.",
            "Maintain good field sanitation.",
        ],
        follow_up=(
            "Continue routine monitoring. Investigate "
            "persistent symptoms even if the AI predicts healthy."
        ),
    )


DISEASE_INFO = {

    # ========================================================
    # CORN - 4 CATEGORIES
    # ========================================================

    "Corn___Common_Rust": condition(
        title="Corn Common Rust",
        crop="Corn",
        category="Fungal disease",
        pathogen="Puccinia sorghi",
        summary=(
            "A fungal disease characterized by scattered "
            "reddish-brown rust pustules on corn leaves."
        ),
        symptoms=[
            "Small reddish-brown raised pustules.",
            "Pustules may occur on both leaf surfaces.",
            "Yellowing around affected areas.",
            "Severe infections may reduce green leaf area.",
        ],
        favorable_conditions=[
            "Cool to moderate temperatures.",
            "High humidity.",
            "Frequent dew and leaf wetness.",
        ],
        suggestions=[
            "Monitor leaves for new rust pustules.",
            "Choose resistant varieties where available.",
            "Maintain balanced crop nutrition.",
            "Record changes in affected leaf area.",
            "Consult a local crop specialist if symptoms spread.",
        ],
        follow_up=(
            "Compare raised rust pustules with flat "
            "leaf lesions and other corn diseases."
        ),
    ),

    "Corn___Gray_Leaf_Spot": condition(
        title="Corn Gray Leaf Spot",
        crop="Corn",
        category="Fungal disease",
        pathogen="Cercospora species",
        summary=(
            "A fungal disease producing elongated, "
            "rectangular gray or tan lesions that are "
            "often restricted by leaf veins."
        ),
        symptoms=[
            "Rectangular gray or tan lesions.",
            "Lesions commonly run parallel to leaf veins.",
            "Early symptoms may appear on lower leaves.",
            "Lesions may merge as disease progresses.",
        ],
        favorable_conditions=[
            "Warm and humid weather.",
            "Extended periods of leaf wetness.",
            "Infected corn residue.",
        ],
        suggestions=[
            "Use resistant or tolerant corn varieties.",
            "Practice suitable crop rotation.",
            "Manage infected crop residue appropriately.",
            "Monitor lower leaves and disease progression.",
            "Seek agricultural advice for significant outbreaks.",
        ],
        follow_up=(
            "Inspect lesion shape and whether the "
            "lesions are bounded by leaf veins."
        ),
    ),

    "Corn___Healthy": healthy_condition("Corn"),

    "Corn___Northern_Leaf_Blight": condition(
        title="Corn Northern Leaf Blight",
        crop="Corn",
        category="Fungal disease",
        pathogen="Exserohilum turcicum",
        summary=(
            "A fungal disease associated with long, "
            "cigar-shaped gray-green or tan lesions "
            "on corn leaves."
        ),
        symptoms=[
            "Elongated cigar-shaped lesions.",
            "Gray-green lesions during early development.",
            "Tan or brown mature lesions.",
            "Multiple lesions may merge.",
        ],
        favorable_conditions=[
            "Moderate temperatures.",
            "High humidity and prolonged leaf wetness.",
            "Infected crop residue.",
        ],
        suggestions=[
            "Use resistant corn varieties where available.",
            "Practice appropriate crop rotation.",
            "Manage infected crop residue.",
            "Monitor fields during humid weather.",
            "Consult an agricultural specialist if disease spreads.",
        ],
        follow_up=(
            "Compare elongated lesions with the rectangular "
            "lesions commonly associated with Gray Leaf Spot."
        ),
    ),

    # ========================================================
    # POTATO - 3 CATEGORIES
    # ========================================================

    "Potato___Early_Blight": condition(
        title="Potato Early Blight",
        crop="Potato",
        category="Fungal disease",
        pathogen="Alternaria solani and related species",
        summary=(
            "A fungal disease commonly associated with "
            "dark leaf spots containing concentric rings."
        ),
        symptoms=[
            "Dark brown or black leaf lesions.",
            "Concentric target-like rings.",
            "Yellowing around affected areas.",
            "Symptoms often begin on older leaves.",
        ],
        favorable_conditions=[
            "Warm temperatures.",
            "Alternating wet and dry periods.",
            "Plant stress and aging foliage.",
        ],
        suggestions=[
            "Maintain balanced plant nutrition.",
            "Avoid unnecessary plant stress.",
            "Reduce prolonged leaf wetness where practical.",
            "Practice suitable crop rotation.",
            "Seek expert confirmation before treatment decisions.",
        ],
        follow_up=(
            "Inspect older leaves for concentric rings "
            "and compare symptoms with Late Blight."
        ),
    ),

    "Potato___Healthy": healthy_condition("Potato"),

    "Potato___Late_Blight": condition(
        title="Potato Late Blight",
        crop="Potato",
        category="Oomycete disease",
        pathogen="Phytophthora infestans",
        summary=(
            "A potentially serious disease that can spread "
            "rapidly during cool, moist conditions."
        ),
        symptoms=[
            "Irregular dark or water-soaked lesions.",
            "Rapid browning of affected foliage.",
            "Pale green margins around some lesions.",
            "Whitish growth may appear beneath leaves in humid weather.",
        ],
        favorable_conditions=[
            "Cool and moist weather.",
            "High humidity.",
            "Prolonged leaf wetness.",
        ],
        suggestions=[
            "Inspect nearby plants for similar symptoms.",
            "Avoid unnecessary prolonged leaf wetness.",
            "Use healthy planting material.",
            "Record how quickly symptoms are spreading.",
            "Seek local agricultural advice promptly if suspected.",
        ],
        follow_up=(
            "Prompt expert confirmation is important because "
            "Late Blight can progress rapidly."
        ),
    ),

    # ========================================================
    # APPLE - 4 CATEGORIES
    # ========================================================

    "Apple___Apple_Scab": condition(
        title="Apple Scab",
        crop="Apple",
        category="Fungal disease",
        pathogen="Venturia inaequalis",
        summary=(
            "A fungal disease that causes olive-green "
            "to dark lesions on apple leaves and fruit."
        ),
        symptoms=[
            "Olive-green or dark velvety leaf spots.",
            "Irregularly shaped lesions.",
            "Leaf distortion in some infections.",
            "Dark scabby lesions may occur on fruit.",
        ],
        favorable_conditions=[
            "Cool and wet spring conditions.",
            "Prolonged leaf wetness.",
            "Infected fallen leaves.",
        ],
        suggestions=[
            "Monitor new leaves and developing fruit.",
            "Manage fallen infected leaves appropriately.",
            "Maintain suitable canopy airflow.",
            "Choose resistant apple varieties where available.",
            "Consult an orchard specialist if symptoms persist.",
        ],
        follow_up=(
            "Compare olive-colored scab lesions with "
            "Black Rot and Cedar Apple Rust symptoms."
        ),
    ),

    "Apple___Black_Rot": condition(
        title="Apple Black Rot",
        crop="Apple",
        category="Fungal disease",
        pathogen="Diplodia seriata",
        summary=(
            "A fungal disease that can affect apple "
            "leaves, fruit and woody tissues. Leaf symptoms "
            "are commonly called frogeye leaf spot."
        ),
        symptoms=[
            "Circular leaf spots with purple or dark margins.",
            "Tan or brown centers in mature spots.",
            "Dark fruit rot may develop.",
            "Branch cankers may also be present.",
        ],
        favorable_conditions=[
            "Warm and wet conditions.",
            "Infected dead wood.",
            "Infected or mummified fruit.",
        ],
        suggestions=[
            "Inspect leaves, fruit and branches.",
            "Manage infected plant debris appropriately.",
            "Arrange suitable orchard sanitation.",
            "Maintain good tree health and airflow.",
            "Seek expert confirmation before selecting treatment.",
        ],
        follow_up=(
            "Check for frogeye-shaped spots and other tree "
            "symptoms. AgroLens may confuse Black Rot with Apple Scab."
        ),
    ),

    "Apple___Cedar_Apple_Rust": condition(
        title="Apple Cedar Apple Rust",
        crop="Apple",
        category="Fungal disease",
        pathogen="Gymnosporangium juniperi-virginianae",
        summary=(
            "A rust disease involving apple and certain "
            "juniper hosts, often producing bright "
            "yellow-orange leaf spots."
        ),
        symptoms=[
            "Bright yellow or orange leaf spots.",
            "Small dark structures within some lesions.",
            "Raised structures may develop beneath leaves.",
            "Fruit symptoms may occur in some infections.",
        ],
        favorable_conditions=[
            "Moist spring weather.",
            "Suitable alternate juniper hosts.",
            "Periods of leaf wetness.",
        ],
        suggestions=[
            "Inspect both surfaces of affected leaves.",
            "Photograph orange lesions clearly.",
            "Use resistant apple varieties where suitable.",
            "Monitor nearby potential alternate hosts.",
            "Consult an orchard specialist for confirmation.",
        ],
        follow_up=(
            "Compare orange rust lesions with other leaf "
            "spots. The current model has limited demonstrated "
            "reliability for this condition on unfamiliar photos."
        ),
    ),

    "Apple___Healthy": healthy_condition("Apple"),

    # ========================================================
    # TOMATO - 10 CATEGORIES
    # ========================================================

    "Tomato___Bacterial_Spot": condition(
        title="Tomato Bacterial Spot",
        crop="Tomato",
        category="Bacterial disease",
        pathogen="Xanthomonas species",
        summary=(
            "A bacterial disease producing small dark "
            "lesions on tomato leaves and sometimes fruit."
        ),
        symptoms=[
            "Small dark or water-soaked spots.",
            "Irregular brown or black lesions.",
            "Yellowing around some lesions.",
            "Raised or scabby fruit spots may occur.",
        ],
        favorable_conditions=[
            "Warm and wet weather.",
            "Rain splash and overhead irrigation.",
            "Infected planting material.",
        ],
        suggestions=[
            "Use healthy seeds and transplants.",
            "Avoid unnecessary handling of wet plants.",
            "Reduce prolonged leaf wetness where practical.",
            "Maintain good sanitation.",
            "Seek expert confirmation because leaf spots can look similar.",
        ],
        follow_up=(
            "Compare symptoms with Septoria Leaf Spot "
            "and other bacterial or fungal conditions."
        ),
    ),

    "Tomato___Early_Blight": condition(
        title="Tomato Early Blight",
        crop="Tomato",
        category="Fungal disease",
        pathogen="Alternaria species",
        summary=(
            "A fungal disease commonly associated with "
            "brown target-like lesions on older tomato leaves."
        ),
        symptoms=[
            "Brown spots with concentric rings.",
            "Yellowing around lesions.",
            "Symptoms commonly begin on older leaves.",
            "Affected leaves may dry prematurely.",
        ],
        favorable_conditions=[
            "Warm temperatures.",
            "High humidity and leaf wetness.",
            "Infected crop debris and plant stress.",
        ],
        suggestions=[
            "Maintain balanced nutrition and irrigation.",
            "Provide suitable spacing and airflow.",
            "Practice crop rotation.",
            "Manage infected crop residue appropriately.",
            "Consult an expert if symptoms continue spreading.",
        ],
        follow_up=(
            "Inspect the concentric rings and compare "
            "the lesions with Target Spot and Septoria."
        ),
    ),

    "Tomato___Healthy": healthy_condition("Tomato"),

    "Tomato___Late_Blight": condition(
        title="Tomato Late Blight",
        crop="Tomato",
        category="Oomycete disease",
        pathogen="Phytophthora infestans",
        summary=(
            "A potentially destructive disease that can "
            "spread rapidly across tomato foliage and fruit."
        ),
        symptoms=[
            "Irregular water-soaked leaf lesions.",
            "Dark brown or black affected areas.",
            "Whitish growth in humid conditions.",
            "Firm brown fruit lesions may occur.",
        ],
        favorable_conditions=[
            "Cool and moist conditions.",
            "High humidity.",
            "Extended periods of leaf wetness.",
        ],
        suggestions=[
            "Inspect nearby plants promptly.",
            "Record the speed of symptom progression.",
            "Avoid unnecessary prolonged leaf wetness.",
            "Use healthy planting material.",
            "Contact a local agricultural expert promptly.",
        ],
        follow_up=(
            "Rapidly expanding symptoms require prompt "
            "expert assessment."
        ),
    ),

    "Tomato___Leaf_Mold": condition(
        title="Tomato Leaf Mold",
        crop="Tomato",
        category="Fungal disease",
        pathogen="Passalora fulva",
        summary=(
            "A fungal disease commonly associated with "
            "yellow patches above and olive-colored "
            "mold growth beneath tomato leaves."
        ),
        symptoms=[
            "Pale green or yellow upper-leaf patches.",
            "Olive-green or brown growth beneath leaves.",
            "Symptoms often begin on older foliage.",
            "Affected leaves may curl or dry.",
        ],
        favorable_conditions=[
            "High relative humidity.",
            "Poor ventilation.",
            "Humid greenhouse conditions.",
        ],
        suggestions=[
            "Improve ventilation where practical.",
            "Maintain appropriate plant spacing.",
            "Avoid unnecessary leaf wetness.",
            "Inspect lower leaf surfaces.",
            "Use resistant varieties where available.",
        ],
        follow_up=(
            "Photograph both leaf surfaces to help "
            "distinguish Leaf Mold from other conditions."
        ),
    ),

    "Tomato___Mosaic_Virus": condition(
        title="Tomato Mosaic Virus",
        crop="Tomato",
        category="Viral disease",
        pathogen="Tomato mosaic virus (ToMV)",
        summary=(
            "A viral condition associated with irregular "
            "light and dark green patterns, leaf distortion "
            "and sometimes reduced plant growth."
        ),
        symptoms=[
            "Mottled light and dark green leaf patterns.",
            "Distorted or narrowed leaves.",
            "Reduced plant growth in some infections.",
            "Uneven leaf coloration.",
        ],
        favorable_conditions=[
            "Infected planting material.",
            "Contact with contaminated tools or hands.",
            "Mechanical transmission between plants.",
        ],
        suggestions=[
            "Use healthy seeds and transplants.",
            "Maintain tool and hand hygiene.",
            "Avoid unnecessary contact between plants.",
            "Seek expert confirmation of suspected infection.",
            "Do not assume fungicides can cure viral infections.",
        ],
        follow_up=(
            "Compare mosaic patterns with nutrient disorders "
            "and other viruses. Laboratory testing may be needed."
        ),
    ),

    "Tomato___Septoria_Leaf_Spot": condition(
        title="Tomato Septoria Leaf Spot",
        crop="Tomato",
        category="Fungal disease",
        pathogen="Septoria lycopersici",
        summary=(
            "A fungal disease characterized by numerous "
            "small circular spots with pale centers "
            "and darker margins."
        ),
        symptoms=[
            "Numerous small circular leaf spots.",
            "Gray or tan lesion centers.",
            "Dark brown lesion margins.",
            "Tiny dark structures may occur within spots.",
        ],
        favorable_conditions=[
            "Warm and humid conditions.",
            "Rain splash and leaf wetness.",
            "Infected plant debris.",
        ],
        suggestions=[
            "Inspect lower and older leaves.",
            "Reduce soil splash onto foliage where practical.",
            "Maintain appropriate spacing and airflow.",
            "Practice suitable crop rotation.",
            "Seek confirmation if lesions resemble other leaf spots.",
        ],
        follow_up=(
            "Compare small pale-centered lesions with "
            "Bacterial Spot and Early Blight."
        ),
    ),

    "Tomato___Spider_Mites": condition(
        title="Tomato Spider Mite Damage",
        crop="Tomato",
        category="Pest infestation",
        pathogen="Tetranychus species (spider mites)",
        summary=(
            "Feeding damage caused by tiny mites rather "
            "than an infectious plant disease."
        ),
        symptoms=[
            "Fine pale or yellow stippling on leaves.",
            "Bronzing or drying of affected foliage.",
            "Fine webbing in some infestations.",
            "Tiny mites may be visible beneath leaves.",
        ],
        favorable_conditions=[
            "Hot and dry weather.",
            "Dusty growing conditions.",
            "Plant stress.",
        ],
        suggestions=[
            "Inspect leaf undersides carefully.",
            "Use magnification to check for mites.",
            "Maintain suitable plant hydration.",
            "Monitor nearby plants for similar damage.",
            "Seek advice about appropriate integrated pest management.",
        ],
        follow_up=(
            "Confirm the presence of mites before making "
            "pest-management decisions. Leaf discoloration alone "
            "is not sufficient."
        ),
    ),

    "Tomato___Target_Spot": condition(
        title="Tomato Target Spot",
        crop="Tomato",
        category="Fungal disease",
        pathogen="Corynespora cassiicola",
        summary=(
            "A fungal disease that can produce circular "
            "brown lesions with concentric patterns."
        ),
        symptoms=[
            "Circular brown leaf lesions.",
            "Concentric rings in some lesions.",
            "Yellowing around affected areas.",
            "Lesions may enlarge and merge.",
        ],
        favorable_conditions=[
            "Warm and humid weather.",
            "Extended leaf wetness.",
            "Dense foliage and poor airflow.",
        ],
        suggestions=[
            "Maintain suitable plant spacing.",
            "Improve airflow where practical.",
            "Reduce prolonged leaf wetness.",
            "Manage infected crop residue appropriately.",
            "Consult an expert to distinguish similar leaf diseases.",
        ],
        follow_up=(
            "Target Spot can resemble Early Blight and "
            "other leaf spot diseases. The current classifier "
            "has limited demonstrated reliability for this condition."
        ),
    ),

    "Tomato___Yellow_Leaf_Curl_Virus": condition(
        title="Tomato Yellow Leaf Curl Virus",
        crop="Tomato",
        category="Viral disease",
        pathogen="Tomato yellow leaf curl virus (TYLCV)",
        summary=(
            "A viral disease commonly transmitted by "
            "whiteflies and associated with yellowing, "
            "upward leaf curling and stunted growth."
        ),
        symptoms=[
            "Upward curling of young leaves.",
            "Yellowing along leaf margins.",
            "Small or distorted new leaves.",
            "Stunted growth and reduced fruit production.",
        ],
        favorable_conditions=[
            "Presence of whitefly vectors.",
            "Infected host plants.",
            "Conditions supporting whitefly populations.",
        ],
        suggestions=[
            "Use healthy transplants.",
            "Choose resistant varieties where available.",
            "Monitor plants for whiteflies.",
            "Inspect young leaves and overall plant growth.",
            "Consult an agricultural expert for integrated management.",
            "Do not assume fungicides can cure viral infections.",
        ],
        follow_up=(
            "Compare leaf curling with environmental stress "
            "and other viral conditions. The current model "
            "has limited demonstrated reliability for TYLCV."
        ),
    ),
}


# ============================================================
# MULTILINGUAL CROP ALIASES
# ============================================================

CROP_ALIASES = {
    "Corn": (
        "corn", "maize", "मक्का", "मकई",
        "ಜೋಳ", "ಮೆಕ್ಕೆಜೋಳ",
        "மக்காச்சோளம்", "మొక్కజొన్న",
    ),

    "Potato": (
        "potato", "आलू", "ಆಲೂಗಡ್ಡೆ",
        "உருளைக்கிழங்கு", "బంగాళాదుంప",
    ),

    "Apple": (
        "apple", "सेब", "ಸೇಬು",
        "ஆப்பிள்", "ఆపిల్",
    ),

    "Tomato": (
        "tomato", "टमाटर", "ಟೊಮೇಟೊ",
        "தக்காளி", "టమాటా",
    ),
}


HINDI_DISEASE_ALIASES = {
    "Corn___Common_Rust": (
        "सामान्य रतुआ",
        "कॉमन रस्ट",
    ),

    "Corn___Gray_Leaf_Spot": (
        "ग्रे लीफ स्पॉट",
        "धूसर पत्ती धब्बा",
    ),

    "Corn___Northern_Leaf_Blight": (
        "नॉर्दर्न लीफ ब्लाइट",
    ),

    "Potato___Early_Blight": (
        "अगेती झुलसा",
        "अर्ली ब्लाइट",
    ),

    "Potato___Late_Blight": (
        "पछेती झुलसा",
        "लेट ब्लाइट",
    ),

    "Apple___Apple_Scab": (
        "सेब स्कैब",
        "एप्पल स्कैब",
    ),

    "Apple___Black_Rot": (
        "काला सड़न",
        "ब्लैक रॉट",
    ),

    "Apple___Cedar_Apple_Rust": (
        "सीडर एप्पल रस्ट",
        "सेब का रतुआ",
    ),

    "Tomato___Bacterial_Spot": (
        "बैक्टीरियल स्पॉट",
        "जीवाणु धब्बा",
    ),

    "Tomato___Early_Blight": (
        "अगेती झुलसा",
        "अर्ली ब्लाइट",
    ),

    "Tomato___Late_Blight": (
        "पछेती झुलसा",
        "लेट ब्लाइट",
    ),

    "Tomato___Leaf_Mold": (
        "लीफ मोल्ड",
        "पत्ती फफूंद",
    ),

    "Tomato___Mosaic_Virus": (
        "मोजेक वायरस",
        "मोज़ेक वायरस",
    ),

    "Tomato___Septoria_Leaf_Spot": (
        "सेप्टोरिया",
        "सेप्टोरिया लीफ स्पॉट",
    ),

    "Tomato___Spider_Mites": (
        "स्पाइडर माइट",
        "मकड़ी घुन",
    ),

    "Tomato___Target_Spot": (
        "टारगेट स्पॉट",
    ),

    "Tomato___Yellow_Leaf_Curl_Virus": (
        "पीली पत्ती मुड़ना",
        "येलो लीफ कर्ल",
        "पत्ती मरोड़ वायरस",
    ),
}


# ============================================================
# LIBRARY HELPERS
# ============================================================

def get_crop_conditions(crop):

    if crop not in SUPPORTED_CROPS:
        return []

    return [
        label
        for label in EXPECTED_CLASSES[crop]
        if label in DISEASE_INFO
    ]


def get_condition_info(label):

    return DISEASE_INFO.get(label)


def get_category_counts():

    counts = {
        "Fungal disease": 0,
        "Oomycete disease": 0,
        "Bacterial disease": 0,
        "Viral disease": 0,
        "Pest infestation": 0,
        "Healthy": 0,
    }

    for info in DISEASE_INFO.values():
        counts[info["category"]] += 1

    return counts


# ============================================================
# LIBRARY VALIDATION
# ============================================================

def validate_library():

    expected = set(ALL_CLASSES)
    actual = set(DISEASE_INFO)

    missing = expected - actual
    unexpected = actual - expected

    if missing or unexpected:

        raise ValueError(
            f"Missing entries: {sorted(missing)}\n"
            f"Unexpected entries: {sorted(unexpected)}"
        )

    required_fields = {
        "title",
        "crop",
        "category",
        "pathogen",
        "summary",
        "symptoms",
        "favorable_conditions",
        "suggestions",
        "follow_up",
    }

    for label, info in DISEASE_INFO.items():

        if required_fields - set(info):
            raise ValueError(
                f"Incomplete entry: {label}"
            )

        expected_crop = label.split("___")[0]

        if info["crop"] != expected_crop:
            raise ValueError(
                f"Crop mismatch: {label}"
            )

        for field in required_fields:

            if not info[field]:
                raise ValueError(
                    f"Empty field {field}: {label}"
                )

    for label in HINDI_DISEASE_ALIASES:

        if label not in DISEASE_INFO:
            raise ValueError(
                f"Invalid Hindi alias: {label}"
            )

    if set(CROP_ALIASES) != set(SUPPORTED_CROPS):
        raise ValueError("Crop alias mismatch.")

    return True


def run_self_test():

    print("=" * 60)
    print("AGROLENS DISEASE LIBRARY SELF-TEST")
    print("=" * 60)

    validate_library()

    for crop in SUPPORTED_CROPS:

        labels = get_crop_conditions(crop)

        print(f"\n{crop}: {len(labels)} categories")

        for label in labels:

            info = DISEASE_INFO[label]

            print(
                f"  - {info['title']} "
                f"[{info['category']}]"
            )

    print("\n" + "-" * 60)
    print("CONDITION TYPE BREAKDOWN")
    print("-" * 60)

    for category, count in get_category_counts().items():

        print(f"{category}: {count}")

    print("\nClass coverage: PASS")
    print("Required fields: PASS")
    print("Crop consistency: PASS")
    print("Multilingual alias validation: PASS")

    print("\n" + "=" * 60)

    print(
        f"DISEASE LIBRARY TEST: "
        f"{len(DISEASE_INFO)}/21 ENTRIES PASSED"
    )

    print("=" * 60)


if __name__ == "__main__":
    run_self_test()
