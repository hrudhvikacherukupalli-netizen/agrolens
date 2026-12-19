
"""
AgroLens 2.0
Reusable visual design system.

This module handles presentation only.
It does not perform inference or modify farm records.
"""

from html import escape


import streamlit as st


def render_html(markup):
    """Render HTML directly, without Markdown interpretation."""

    if hasattr(st, "html"):
        st.html(markup)
    else:
        compact = " ".join(
            line.strip()
            for line in markup.splitlines()
            if line.strip()
        )

        st.markdown(
            compact,
            unsafe_allow_html=True,
        )




# ============================================================
# DESIGN TOKENS
# ============================================================

THEMES = {
    "Dark": {
        "background": "#101713",
        "surface": "#19231D",
        "surface_alt": "#202D24",
        "border": "#35443A",
        "text": "#F2F5EF",
        "muted": "#A5B5A9",
        "accent": "#B8DF85",
        "accent_hover": "#C9EDA0",
        "accent_text": "#142015",
        "success": "#86C99B",
        "warning": "#E7BC72",
        "danger": "#E69A94",
        "shadow": "rgba(0,0,0,0.18)",
    },
    "Light": {
        "background": "#F5F6F0",
        "surface": "#FFFFFF",
        "surface_alt": "#EAF0E6",
        "border": "#D6DFD3",
        "text": "#1D3024",
        "muted": "#566B5C",
        "accent": "#286744",
        "accent_hover": "#347D54",
        "accent_text": "#FFFFFF",
        "success": "#28754A",
        "warning": "#926014",
        "danger": "#A53F39",
        "shadow": "rgba(28,48,36,0.07)",
    },
}


# ============================================================
# ORIGINAL SVG ICON LIBRARY
# ============================================================

ICONS = {
    "leaf": (
        '<path d="M20 4C10 4 4 9 4 16'
        'a5 5 0 0 0 5 5C17 21 20 13 20 4Z"/>'
        '<path d="M4 21 15 10"/>'
    ),

    "overview": (
        '<rect x="3" y="3" width="7" height="7" rx="1.5"/>'
        '<rect x="14" y="3" width="7" height="7" rx="1.5"/>'
        '<rect x="3" y="14" width="7" height="7" rx="1.5"/>'
        '<rect x="14" y="14" width="7" height="7" rx="1.5"/>'
    ),

    "scan": (
        '<path d="M8 3H3v5M16 3h5v5'
        'M21 16v5h-5M8 21H3v-5"/>'
        '<circle cx="12" cy="12" r="4"/>'
    ),

    "farm": (
        '<path d="M3 21h18M12 21V9"/>'
        '<path d="M12 14C5 14 3 10 3 5'
        'c6 0 9 3 9 9Z"/>'
        '<path d="M12 10c0-5 4-7 9-7'
        '0 5-3 7-9 7Z"/>'
    ),

    "weather": (
        '<circle cx="8" cy="7" r="3"/>'
        '<path d="M8 1v1M2 7H1M3 2l1 1'
        'M13 2l-1 1"/>'
        '<path d="M7 20h12a4 4 0 0 0 0-8'
        'h-1a6 6 0 0 0-11 2'
        'a3 3 0 0 0 0 6Z"/>'
    ),

    "book": (
        '<path d="M12 5C8 2 4 3 2 4v16'
        'c4-2 7-1 10 1'
        '3-2 6-3 10-1V4'
        'c-2-1-6-2-10 1Z"/>'
        '<path d="M12 5v16"/>'
    ),

    "chat": (
        '<path d="M21 11a9 9 0 0 1-9 9'
        'H4l2-4a9 9 0 1 1 15-5Z"/>'
        '<path d="M8 11h8M8 15h5"/>'
    ),

    "tools": (
        '<rect x="3" y="7" width="18" height="14" rx="2"/>'
        '<path d="M8 7V3h8v4M3 13h18'
        'M10 12v3h4v-3"/>'
    ),

    "chart": (
        '<path d="M3 3v18h18"/>'
        '<path d="M7 17v-5M12 17V7M17 17V4"/>'
    ),

    "calendar": (
        '<rect x="3" y="5" width="18" height="16" rx="2"/>'
        '<path d="M7 3v4M17 3v4M3 10h18"/>'
        '<path d="m8 15 3 3 5-5"/>'
    ),

    "camera": (
        '<path d="M3 7h4l2-3h6l2 3h4v14H3Z"/>'
        '<circle cx="12" cy="13" r="4"/>'
    ),

    "upload": (
        '<path d="M12 16V3m-5 5 5-5 5 5"/>'
        '<path d="M3 16v5h18v-5"/>'
    ),

    "download": (
        '<path d="M12 3v13m-5-5 5 5 5-5"/>'
        '<path d="M3 17v4h18v-4"/>'
    ),

    "shield": (
        '<path d="m12 3 9 4v5'
        'c0 5-5 8-9 10-4-2-9-5-9-10V7Z"/>'
        '<path d="m8 12 3 3 5-6"/>'
    ),

    "info": (
        '<circle cx="12" cy="12" r="9"/>'
        '<path d="M12 11v6M12 7h.01"/>'
    ),

    "settings": (
        '<circle cx="12" cy="12" r="4"/>'
        '<path d="M12 2v3M12 19v3'
        'M2 12h3M19 12h3'
        'M5 5l2 2M17 17l2 2'
        'M19 5l-2 2M7 17l-2 2"/>'
    ),

    "check": '<path d="m4 12 5 5L20 6"/>',

    "arrow": '<path d="M3 12h18m-7-7 7 7-7 7"/>',

    "history": (
        '<path d="M3 3v6h6"/>'
        '<path d="M3 9a9 9 0 1 1 1 9"/>'
        '<path d="M12 7v6l4 2"/>'
    ),

    "image": (
        '<rect x="3" y="3" width="18" height="18" rx="2"/>'
        '<circle cx="8" cy="8" r="2"/>'
        '<path d="m3 17 6-5 4 4 4-6 4 5"/>'
    ),

    "mic": (
        '<rect x="9" y="2" width="6" height="13" rx="3"/>'
        '<path d="M5 10v2a7 7 0 0 0 14 0v-2'
        'M12 19v3M8 22h8"/>'
    ),

    "database": (
        '<ellipse cx="12" cy="5" rx="8" ry="3"/>'
        '<path d="M4 5v14c0 4 16 4 16 0V5'
        'M4 12c0 4 16 4 16 0"/>'
    ),

    "search": (
        '<circle cx="10" cy="10" r="6"/>'
        '<path d="m15 15 6 6"/>'
    ),
}


def icon(name, size=22):
    """Return an SVG from the fixed local icon library."""

    path = ICONS.get(name, ICONS["leaf"])
    size = max(12, min(96, int(size)))

    return (
        f'<svg width="{size}" height="{size}" '
        'viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.7" '
        'stroke-linecap="round" stroke-linejoin="round" '
        'aria-hidden="true">'
        f'{path}</svg>'
    )


# ============================================================
# GLOBAL STYLESHEET
# ============================================================

BASE_CSS = """
<style>

.stApp {
    background: var(--ag-bg) !important;
    color: var(--ag-text) !important;
    font-family: Inter, "Segoe UI", Arial, sans-serif;
}

[data-testid="stHeader"] {
    background: var(--ag-bg) !important;
}

[data-testid="stMainBlockContainer"],
.block-container {
    max-width: 1440px !important;
    padding: 1.8rem clamp(18px, 3vw, 48px) 3rem !important;
    margin-left: auto !important;
    margin-right: auto !important;
}

[data-testid="stSidebar"] {
    background: var(--ag-surface) !important;
    border-right: 1px solid var(--ag-border);
}

[data-testid="stSidebarContent"] {
    padding-top: 1rem;
}

.stMarkdown,
.stMarkdown p,
.stMarkdown li,
.stMarkdown h1,
.stMarkdown h2,
.stMarkdown h3,
.stMarkdown h4,
[data-testid="stWidgetLabel"] p {
    color: var(--ag-text) !important;
}

.stMarkdown p,
.stMarkdown li {
    line-height: 1.65;
}

.stMarkdown h1 {
    font-size: clamp(28px, 3vw, 42px);
    letter-spacing: -1.4px;
    font-weight: 750;
}

.stMarkdown h2 {
    font-size: clamp(22px, 2.4vw, 30px);
    letter-spacing: -0.7px;
}

.stMarkdown h3 {
    font-size: 19px;
    letter-spacing: -0.3px;
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: var(--ag-muted) !important;
}

hr {
    border-color: var(--ag-border) !important;
}

/* Buttons */

.stButton > button,
.stDownloadButton > button,
[data-testid="stFormSubmitButton"] button {
    min-height: 43px;
    border-radius: 9px !important;
    padding: 0.6rem 1rem !important;
    font-weight: 650 !important;
    transition:
        background 150ms ease,
        border-color 150ms ease,
        transform 150ms ease;
}

.stButton > button[kind="primary"],
[data-testid="stFormSubmitButton"] button[kind="primary"] {
    background: var(--ag-accent) !important;
    color: var(--ag-accent-text) !important;
    border: 1px solid var(--ag-accent) !important;
}

.stButton > button[kind="primary"] p {
    color: var(--ag-accent-text) !important;
}

.stButton > button[kind="primary"]:hover {
    background: var(--ag-accent-hover) !important;
}

.stButton > button[kind="secondary"],
.stDownloadButton > button {
    background: var(--ag-surface) !important;
    border: 1px solid var(--ag-border) !important;
    color: var(--ag-text) !important;
}

.stButton > button[kind="secondary"]:hover,
.stDownloadButton > button:hover {
    border-color: var(--ag-accent) !important;
    background: var(--ag-surface-alt) !important;
}

button:disabled {
    opacity: 0.48 !important;
    cursor: not-allowed !important;
}

button:focus-visible,
input:focus-visible,
textarea:focus-visible,
a:focus-visible {
    outline: 2px solid var(--ag-accent) !important;
    outline-offset: 3px;
}

/* Native Streamlit surfaces */

[data-testid="stMetric"],
[data-testid="stForm"],
[data-testid="stExpander"],
[data-testid="stChatMessage"] {
    background: var(--ag-surface) !important;
    border: 1px solid var(--ag-border) !important;
    border-radius: 14px !important;
}

[data-testid="stMetric"] {
    padding: 20px;
    min-height: 112px;
}

[data-testid="stMetricLabel"] p {
    color: var(--ag-muted) !important;
    font-size: 13px !important;
}

[data-testid="stMetricValue"] {
    color: var(--ag-text) !important;
    font-weight: 700;
}

[data-testid="stForm"] {
    padding: 20px;
}

[data-testid="stFileUploader"] {
    background: var(--ag-surface) !important;
    border: 1px dashed var(--ag-border) !important;
    border-radius: 14px;
    padding: 12px;
}

[data-testid="stFileUploaderDropzone"] {
    background: var(--ag-surface-alt) !important;
    border-radius: 10px;
}

[data-testid="stFileUploaderDropzone"] * {
    color: var(--ag-text) !important;
}

[data-baseweb="select"] > div,
[data-baseweb="input"],
[data-baseweb="textarea"] {
    background: var(--ag-surface) !important;
    border-color: var(--ag-border) !important;
    color: var(--ag-text) !important;
    border-radius: 9px !important;
}

[data-baseweb="select"] input,
[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea {
    color: var(--ag-text) !important;
}

[data-testid="stTabs"] button {
    font-weight: 600;
}

[data-testid="stAlert"] {
    border-radius: 10px;
}

[data-testid="stImage"] img {
    border-radius: 12px;
}

[data-testid="stDataFrame"] {
    border-radius: 10px;
    overflow: hidden;
}

/* Branding */

.ag-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 0 24px;
}

.ag-brand-icon {
    display: grid;
    place-items: center;
    width: 43px;
    height: 43px;
    border-radius: 12px;
    background: var(--ag-accent);
    color: var(--ag-accent-text);
    flex-shrink: 0;
}

.ag-brand-name {
    font-size: 25px;
    font-weight: 800;
    letter-spacing: -1.2px;
    color: var(--ag-text);
}

.ag-brand-caption {
    font-size: 9px;
    font-weight: 650;
    letter-spacing: 1.7px;
    color: var(--ag-muted);
    margin-top: 2px;
}

/* Page headings */

.ag-page-header {
    margin: 8px 0 26px;
}

.ag-eyebrow {
    font-size: 10px;
    font-weight: 750;
    letter-spacing: 1.8px;
    text-transform: uppercase;
    color: var(--ag-accent);
    margin-bottom: 9px;
}

.ag-page-header h1 {
    color: var(--ag-text) !important;
    font-size: clamp(30px, 4vw, 44px);
    font-weight: 750;
    line-height: 1.15;
    letter-spacing: -1.6px;
    margin: 0 0 10px;
}

.ag-page-header p {
    color: var(--ag-muted) !important;
    max-width: 760px;
    font-size: 15px;
    line-height: 1.65;
    margin: 0;
}

.ag-section {
    margin: 28px 0 14px;
}

.ag-section h2 {
    font-size: 23px;
    letter-spacing: -0.6px;
    margin: 0 0 5px;
    color: var(--ag-text) !important;
}

.ag-section p {
    font-size: 13px;
    color: var(--ag-muted) !important;
    margin: 0;
}

/* Feature cards */

.ag-card {
    background: var(--ag-surface);
    border: 1px solid var(--ag-border);
    border-radius: 15px;
    padding: 22px;
    min-height: 170px;
    margin: 4px 0;
    box-shadow: 0 4px 14px var(--ag-shadow);
    transition: border-color 160ms ease;
}

.ag-card:hover {
    border-color: var(--ag-accent);
}

.ag-card-icon {
    display: grid;
    place-items: center;
    width: 42px;
    height: 42px;
    border-radius: 11px;
    background: var(--ag-surface-alt);
    color: var(--ag-accent);
    margin-bottom: 15px;
}

.ag-card h3 {
    font-size: 18px;
    font-weight: 700;
    color: var(--ag-text) !important;
    margin: 0 0 7px;
}

.ag-card p {
    font-size: 13px;
    color: var(--ag-muted) !important;
    line-height: 1.6;
    margin: 0;
}

/* Main workspace banner */

.ag-hero {
    position: relative;
    overflow: hidden;
    display: grid;
    grid-template-columns: 1.5fr 1fr;
    align-items: center;
    min-height: 280px;
    background: #183C29;
    border: 1px solid #40634A;
    border-radius: 20px;
    padding: 36px;
    margin: 8px 0 20px;
}

.ag-hero-copy {
    position: relative;
    z-index: 1;
}

.ag-hero h1 {
    color: #F2F5EF !important;
    font-size: clamp(32px, 4vw, 52px);
    letter-spacing: -1.8px;
    line-height: 1.12;
    margin: 12px 0 16px;
}

.ag-hero h1 em {
    font-style: normal;
    color: #B8DF85;
}

.ag-hero p {
    color: #CADDCF !important;
    font-size: 15px;
    line-height: 1.7;
    max-width: 520px;
}

.ag-hero .ag-eyebrow {
    color: #B8DF85;
}

.ag-hero-art {
    color: #B8DF85;
    opacity: 0.85;
    display: grid;
    place-items: center;
}

.ag-hero-art svg {
    width: 100%;
    max-width: 280px;
    height: auto;
}

/* Results */

.ag-result {
    background: var(--ag-surface);
    border: 1px solid var(--ag-border);
    border-left: 4px solid var(--ag-accent);
    border-radius: 13px;
    padding: 22px;
    margin: 8px 0 16px;
}

.ag-result-name {
    font-size: 25px;
    font-weight: 750;
    color: var(--ag-text);
    letter-spacing: -0.6px;
    margin: 8px 0;
}

.ag-result-score {
    font-size: 32px;
    font-weight: 750;
    color: var(--ag-accent);
}

.ag-result-label {
    font-size: 12px;
    color: var(--ag-muted);
}

/* Footer */

.ag-footer {
    border-top: 1px solid var(--ag-border);
    margin-top: 42px;
    padding-top: 18px;
    color: var(--ag-muted);
    font-size: 11px;
    line-height: 1.7;
}

/* Sidebar navigation */

.st-key-agrolens_navigation .stButton button {
    justify-content: flex-start !important;
    text-align: left !important;
    min-height: 43px;
    margin: 1px 0;
}

.st-key-agrolens_navigation
.stButton button[kind="secondary"] {
    background: transparent !important;
    border-color: transparent !important;
}

.st-key-agrolens_navigation
.stButton button[kind="secondary"]:hover {
    background: var(--ag-surface-alt) !important;
    border-color: var(--ag-border) !important;
}

/* Responsive behavior */

@media (max-width: 760px) {
    .ag-hero {
        grid-template-columns: 1fr;
        padding: 24px;
        min-height: 0;
    }

    .ag-hero-art {
        display: none;
    }

    .ag-card {
        min-height: 135px;
        padding: 17px;
    }

    .ag-page-header {
        margin-bottom: 18px;
    }

    [data-testid="stMetric"] {
        padding: 14px;
        min-height: 90px;
    }
}

@media (prefers-reduced-motion: reduce) {
    .stButton button,
    .ag-card {
        transition: none !important;
        animation: none !important;
    }
}

</style>
"""


# ============================================================
# THEME APPLICATION
# ============================================================

def apply_theme(theme="Dark"):
    """Apply the selected design tokens and stylesheet."""

    palette = THEMES.get(theme, THEMES["Dark"])

    mapping = {
        "bg": "background",
        "surface": "surface",
        "surface-alt": "surface_alt",
        "border": "border",
        "text": "text",
        "muted": "muted",
        "accent": "accent",
        "accent-hover": "accent_hover",
        "accent-text": "accent_text",
        "success": "success",
        "warning": "warning",
        "danger": "danger",
        "shadow": "shadow",
    }

    variables = "\n".join(
        f"--ag-{css_name}: {palette[key]};"
        for css_name, key in mapping.items()
    )

    st.markdown(
        "<style>:root{" + variables + "}</style>",
        unsafe_allow_html=True,
    )

    st.markdown(BASE_CSS, unsafe_allow_html=True)

    return palette


# ============================================================
# REUSABLE UI COMPONENTS
# ============================================================

def brand():
    render_html(f'\n        <div class="ag-brand">\n            <div class="ag-brand-icon">\n                {icon('leaf', 27)}\n            </div>\n            <div>\n                <div class="ag-brand-name">AgroLens</div>\n                <div class="ag-brand-caption">\n                    CROP INTELLIGENCE\n                </div>\n            </div>\n        </div>\n        ')


def page_header(title, description="", eyebrow="WORKSPACE"):
    render_html(f'\n        <div class="ag-page-header">\n            <div class="ag-eyebrow">\n                {escape(str(eyebrow))}\n            </div>\n            <h1>{escape(str(title))}</h1>\n            <p>{escape(str(description))}</p>\n        </div>\n        ')


def section_header(title, description=""):
    render_html(f'\n        <div class="ag-section">\n            <h2>{escape(str(title))}</h2>\n            <p>{escape(str(description))}</p>\n        </div>\n        ')


def feature_card(title, description, icon_name="leaf"):
    render_html(f'\n        <div class="ag-card">\n            <div class="ag-card-icon">\n                {icon(icon_name, 23)}\n            </div>\n            <h3>{escape(str(title))}</h3>\n            <p>{escape(str(description))}</p>\n        </div>\n        ')


def workspace_hero():
    botanical_art = """
    <svg viewBox="0 0 300 280"
         xmlns="http://www.w3.org/2000/svg"
         fill="none" aria-hidden="true">

        <circle cx="150" cy="140" r="118"
                stroke="currentColor" opacity=".13"/>

        <circle cx="150" cy="140" r="92"
                stroke="currentColor"
                stroke-dasharray="4 7" opacity=".22"/>

        <path d="M115 246
                 C145 195 160 135 175 44"
              stroke="#C8E5A9"
              stroke-width="3"
              stroke-linecap="round"/>

        <path d="M161 119
                 C112 122 65 92 60 40
                 C118 40 155 70 161 119Z"
              fill="#8CBF79"
              fill-opacity=".25"
              stroke="#B8DF85"
              stroke-width="1.5"/>

        <path d="M151 161
                 C195 158 245 116 249 68
                 C192 77 156 113 151 161Z"
              fill="#B8DF85"
              fill-opacity=".22"
              stroke="#B8DF85"
              stroke-width="1.5"/>

        <path d="M133 205
                 C82 200 40 164 37 118
                 C92 123 130 159 133 205Z"
              fill="#8CBF79"
              fill-opacity=".2"
              stroke="#B8DF85"
              stroke-width="1.5"/>

        <path d="M161 119 77 55
                 M151 161 232 84
                 M133 205 52 135"
              stroke="#B8DF85"
              stroke-width="1.4"
              opacity=".7"/>

        <path d="M40 35h22M40 35v22
                 M260 35h-22M260 35v22
                 M40 245h22M40 245v-22
                 M260 245h-22M260 245v-22"
              stroke="#D8EDBE"
              stroke-width="2"
              opacity=".55"/>

        <circle cx="161" cy="119" r="4"
                fill="#D8EDBE"/>

        <circle cx="151" cy="161" r="4"
                fill="#D8EDBE"/>

    </svg>
    """

    render_html(f'\n        <section class="ag-hero">\n            <div class="ag-hero-copy">\n                <div class="ag-eyebrow">\n                    INTELLIGENCE FOR EVERY LEAF\n                </div>\n\n                <h1>\n                    Clarity for<br>\n                    <em>every crop.</em>\n                </h1>\n\n                <p>\n                    Understand crop symptoms, explore AI\n                    assessments and organize your next steps\n                    in one agricultural workspace.\n                </p>\n            </div>\n\n            <div class="ag-hero-art">\n                {botanical_art}\n            </div>\n        </section>\n        ')


def result_card(condition, confidence):
    score = float(confidence)

    render_html(f'\n        <div class="ag-result">\n            <div class="ag-eyebrow">\n                TOP MODEL PREDICTION\n            </div>\n\n            <div class="ag-result-name">\n                {escape(str(condition))}\n            </div>\n\n            <div class="ag-result-score">\n                {score:.1f}%\n            </div>\n\n            <div class="ag-result-label">\n                Model score, not diagnostic certainty\n            </div>\n        </div>\n        ')


def footer():
    render_html('\n        <div class="ag-footer">\n            <strong>AgroLens 2.0</strong>\n            &nbsp; | &nbsp; Crop intelligence workspace\n            <br>\n            Educational AI screening and agricultural\n            decision support. Results are not confirmed\n            diagnoses.\n        </div>\n        ')


# ============================================================
# DESIGN SYSTEM SELF-TEST
# ============================================================

def run_self_test():
    required_tokens = set(THEMES["Dark"])

    for name, palette in THEMES.items():
        assert set(palette) == required_tokens
        print(f"{name} theme tokens: PASS")

    for name in ICONS:
        svg = icon(name)
        assert svg.startswith("<svg")
        assert svg.endswith("</svg>")

    assert escape("<script>") == "&lt;script&gt;"

    print(f"SVG icons: {len(ICONS)} PASS")
    print("HTML text escaping: PASS")
    print("AGROLENS UI SELF-TEST: PASS")
    print("Browser rendering requires a separate test.")


if __name__ == "__main__":
    run_self_test()
