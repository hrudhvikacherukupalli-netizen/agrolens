
"""
AgroLens 2.0 - Visual refinement.

Presentation-only update.
Preserves existing application and agricultural functionality.
"""

import ast
import hashlib
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent

UI = ROOT / "agrolens_ui.py"
BACKUP = ROOT / "agrolens_ui_before_refinement.py"
APP = ROOT / "AgroLens_2_0.py"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


REFINEMENT = '''

# ============================================================
# AGROLENS 2.0 - REFINED VISUAL COMPONENTS
# ============================================================

import base64
import re


_original_icon = icon
_original_apply_theme = apply_theme
_original_feature_card = feature_card
_original_render_html = render_html


def svg_image(svg, css_class="ag-svg-image"):
    """Embed local SVG artwork as an image."""

    if "xmlns=" not in svg:
        svg = svg.replace(
            "<svg",
            '<svg xmlns="http://www.w3.org/2000/svg"',
            1,
        )

    svg = svg.replace("currentColor", "#B8DF85")

    encoded = base64.b64encode(
        svg.encode("utf-8")
    ).decode("ascii")

    return (
        f'<img class="{css_class}" '
        f'src="data:image/svg+xml;base64,{encoded}" '
        'alt="" aria-hidden="true">'
    )


def render_html(markup):
    """Convert inline SVG to embedded images before rendering."""

    markup = re.sub(
        r"<svg\\\\b.*?</svg>",
        lambda match: svg_image(match.group(0)),
        markup,
        flags=re.DOTALL,
    )

    _original_render_html(markup)


# ------------------------------------------------------------
# DISTINCT CROP ILLUSTRATIONS
# ------------------------------------------------------------

CROP_ART = {

    "Corn": """
        <path d="M48 77V18"
              stroke="#72985A" stroke-width="4"
              fill="none"/>

        <path d="M48 63Q12 48 15 24
                 Q45 30 48 63"
              fill="#55945E"/>

        <path d="M48 72Q80 50 82 26
                 Q53 34 48 72"
              fill="#76AC64"/>

        <ellipse cx="49" cy="39"
                 rx="12" ry="25"
                 fill="#E7BD62"/>

        <g stroke="#B98C39"
           stroke-width="1.4" opacity=".8">
            <path d="M43 18v42M49 15v48M55 18v42"/>
            <path d="M38 27h22M37 35h24
                     M37 43h24M39 51h20"/>
        </g>
    """,

    "Potato": """
        <path d="M48 58V16"
              stroke="#72985A" stroke-width="3"
              fill="none"/>

        <ellipse cx="34" cy="23"
                 rx="17" ry="8"
                 transform="rotate(30 34 23)"
                 fill="#76AC64"/>

        <ellipse cx="62" cy="28"
                 rx="17" ry="8"
                 transform="rotate(-30 62 28)"
                 fill="#55945E"/>

        <ellipse cx="31" cy="65"
                 rx="22" ry="15"
                 transform="rotate(-15 31 65)"
                 fill="#CDA575"/>

        <ellipse cx="64" cy="63"
                 rx="22" ry="16"
                 transform="rotate(20 64 63)"
                 fill="#DDB98B"/>

        <g fill="#97704B">
            <circle cx="23" cy="62" r="2"/>
            <circle cx="37" cy="70" r="2"/>
            <circle cx="57" cy="57" r="2"/>
            <circle cx="71" cy="68" r="2"/>
        </g>
    """,

    "Apple": """
        <path d="M48 27Q45 15 52 8"
              stroke="#9E7854"
              stroke-width="4"
              fill="none"/>

        <path d="M50 19Q59 3 78 12
                 Q68 28 50 19"
              fill="#76AC64"/>

        <path d="M48 30
                 C16 10 6 49 25 72
                 C34 83 42 79 48 76
                 C60 84 72 80 81 62
                 C97 25 65 15 48 30Z"
              fill="#D16F63"/>

        <path d="M29 37Q19 48 29 61"
              stroke="#F1B0A0"
              stroke-width="4"
              stroke-linecap="round"
              fill="none"/>
    """,

    "Tomato": """
        <circle cx="48" cy="52"
                r="31"
                fill="#D97560"/>

        <path d="M48 24
                 L37 13L40 28
                 L23 29L40 38
                 L48 30L57 39
                 L73 28L56 27L60 14Z"
              fill="#76AC64"/>

        <path d="M48 25V8"
              stroke="#76AC64"
              stroke-width="4"
              stroke-linecap="round"/>

        <path d="M27 43Q19 55 29 66"
              stroke="#F1B09C"
              stroke-width="4"
              stroke-linecap="round"
              fill="none"/>
    """,
}


def crop_art(crop):

    artwork = CROP_ART.get(crop)

    if artwork is None:
        return svg_image(icon("farm", 42))

    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" '
        'viewBox="0 0 96 96">'
        + artwork
        + "</svg>"
    )

    return svg_image(svg, "ag-crop-art")


def feature_card(title, description, icon_name="leaf"):

    if title not in CROP_ART:
        _original_feature_card(
            title,
            description,
            icon_name,
        )
        return

    render_html(
        f"""
        <div class="ag-crop-card">
            {crop_art(title)}
            <div class="ag-crop-name">
                {escape(str(title))}
            </div>
            <div class="ag-crop-description">
                {escape(str(description))}
            </div>
        </div>
        """
    )


# ------------------------------------------------------------
# REFINED BRAND MARK
# ------------------------------------------------------------

def brand():

    logo = """
    <svg xmlns="http://www.w3.org/2000/svg"
         viewBox="0 0 48 48">

        <path d="M35 10
                 C19 10 11 18 11 30
                 C11 36 17 39 23 36
                 C32 31 35 20 35 10Z"
              fill="none"
              stroke="#183522"
              stroke-width="2.6"/>

        <path d="M12 37L28 20"
              stroke="#183522"
              stroke-width="2.6"
              stroke-linecap="round"/>

        <path d="M6 15V6H15
                 M33 6H42V15
                 M42 33V42H33
                 M15 42H6V33"
              fill="none"
              stroke="#183522"
              stroke-width="1.8"
              stroke-linecap="round"/>

    </svg>
    """

    render_html(
        f"""
        <div class="ag-brand">
            <div class="ag-brand-icon">
                {svg_image(logo)}
            </div>
            <div>
                <div class="ag-brand-name">
                    AgroLens
                </div>
                <div class="ag-brand-caption">
                    CROP INTELLIGENCE
                </div>
            </div>
        </div>
        """
    )


# ------------------------------------------------------------
# VISUAL REFINEMENT STYLES
# ------------------------------------------------------------

REFINEMENT_CSS = """
<style>

.ag-svg-image {
    display: block;
    object-fit: contain;
    width: 24px;
    height: 24px;
}

.ag-brand-icon .ag-svg-image {
    width: 34px;
    height: 34px;
}

.ag-brand {
    padding: 4px 0 15px;
}

.ag-brand-name {
    font-size: 26px;
    font-weight: 750;
}

.ag-hero {
    min-height: 245px;
    padding: 28px 32px;
    grid-template-columns: 1.5fr 1fr;
    margin-bottom: 10px;
}

.ag-hero-art .ag-svg-image {
    width: 100%;
    max-width: 265px;
    height: auto;
    aspect-ratio: 300 / 280;
}

.ag-hero h1 {
    font-size: clamp(32px, 4vw, 49px);
    margin-bottom: 12px;
}

.ag-section {
    margin: 19px 0 8px;
}

.ag-section p,
.ag-card p,
.ag-page-header p {
    font-size: 14px;
}

.ag-card {
    min-height: 145px;
    padding: 18px;
    margin: 2px 0;
}

.ag-card-icon {
    width: 38px;
    height: 38px;
    margin-bottom: 10px;
}

.ag-card h3 {
    margin-bottom: 5px;
}

.ag-crop-card {
    background: var(--ag-surface);
    border: 1px solid var(--ag-border);
    border-radius: 14px;
    padding: 17px;
    min-height: 170px;
    text-align: center;
}

.ag-crop-art {
    width: 78px;
    height: 78px;
    object-fit: contain;
    display: block;
    margin: 0 auto 10px;
}

.ag-crop-name {
    color: var(--ag-text);
    font-size: 18px;
    font-weight: 700;
}

.ag-crop-description {
    color: var(--ag-muted);
    font-size: 13px;
    margin-top: 5px;
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: var(--ag-muted) !important;
    opacity: 1 !important;
}

[data-testid="stSidebar"] {
    min-width: 245px;
}

[data-testid="stSidebar"] .stButton button {
    display: flex !important;
    justify-content: flex-start !important;
    text-align: left !important;
    padding-left: 16px !important;
    min-height: 42px;
}

[data-testid="stSidebar"] .stButton button
[data-testid="stMarkdownContainer"] {
    width: 100%;
    text-align: left !important;
}

[data-testid="stSidebar"] .stButton button p {
    text-align: left !important;
    font-size: 14px;
}

[data-testid="stSidebar"]
.stButton button[kind="secondary"] {
    border-color: transparent !important;
    background: transparent !important;
}

[data-testid="stSidebar"]
.stButton button[kind="secondary"]:hover {
    background: var(--ag-surface-alt) !important;
}

[data-testid="stMetric"] {
    min-height: 100px;
    padding: 17px;
}

[data-testid="stAlert"] p {
    color: var(--ag-text) !important;
}

@media (max-width: 760px) {

    .ag-hero {
        grid-template-columns: 1fr;
        padding: 22px;
        min-height: 0;
    }

    .ag-hero-art {
        display: none;
    }

    .ag-crop-card {
        min-height: 145px;
    }

    .ag-crop-art {
        width: 60px;
        height: 60px;
    }

}

</style>
"""


def apply_theme(theme="Dark"):

    palette = _original_apply_theme(theme)

    st.markdown(
        REFINEMENT_CSS,
        unsafe_allow_html=True,
    )

    return palette

'''


def main():

    print("=" * 60)
    print("AGROLENS VISUAL REFINEMENT")
    print("=" * 60)

    for path in (UI, BACKUP, APP):
        if not path.is_file():
            raise FileNotFoundError(path)

    if sha256(UI) != sha256(BACKUP):
        raise RuntimeError(
            "UI source differs from backup."
        )

    print("Protected backup verified: PASS")

    app_hash = sha256(APP)

    original = BACKUP.read_text(
        encoding="utf-8-sig"
    )

    tree = ast.parse(original)

    functions = {
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }

    required = {
        "icon",
        "render_html",
        "apply_theme",
        "brand",
        "feature_card",
        "workspace_hero",
    }

    if not required.issubset(functions):
        raise RuntimeError(
            f"Missing functions: {required - functions}"
        )

    marker = 'if __name__ == "__main__":'

    if original.count(marker) != 1:
        raise RuntimeError(
            "Self-test marker mismatch."
        )

    source = original.replace(
        marker,
        REFINEMENT + "\\n\\n" + marker,
        1,
    )

    compile(source, str(UI), "exec")

    print("Refined source syntax: PASS")

    new_functions = {
        node.name
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
    }

    if not functions.issubset(new_functions):
        raise RuntimeError(
            "Original UI functions missing."
        )

    print("Original UI function inventory: PASS")

    if sha256(APP) != app_hash:
        raise RuntimeError(
            "Main application changed unexpectedly."
        )

    print("Main application unchanged: PASS")

    temporary = UI.with_suffix(".refinement.tmp")

    try:

        temporary.write_text(
            source,
            encoding="utf-8",
        )

        compile(
            temporary.read_text(encoding="utf-8"),
            str(UI),
            "exec",
        )

        os.replace(temporary, UI)

    finally:

        if temporary.exists():
            temporary.unlink()

    print("Embedded SVG image renderer: ADDED")
    print("AgroLens brand mark: ADDED")
    print("Distinct crop illustrations: 4 ADDED")
    print("Sidebar alignment refinement: ADDED")
    print("Compact layout refinement: ADDED")

    print()
    print("=" * 60)
    print("AGROLENS VISUAL REFINEMENT: PASS")
    print("=" * 60)
    print("Main application and models untouched.")
    print("Browser verification still required.")


if __name__ == "__main__":
    main()
