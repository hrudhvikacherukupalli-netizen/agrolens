
"""
AgroLens 2.0 - Controlled UI integration.

Preserves existing application logic and model files.
Uses a protected source backup.
"""

import ast
import hashlib
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent

APP = ROOT / "AgroLens_2_0.py"
BACKUP = ROOT / "AgroLens_2_0_before_redesign.py"
UI = ROOT / "agrolens_ui.py"

PROTECTED = [
    BACKUP,
    ROOT / "AgroLens_Final_app.py",
    ROOT / "agrolens_model_engine.py",
    ROOT / "agrolens_disease_library.py",
    ROOT / "plant_disease_model.pth",
    ROOT / "final_models_v3" / "Potato" / "best_model.pth",
    ROOT / "final_models_v1" / "Apple" / "best_model.pth",
    ROOT / "final_models_v1" / "Tomato" / "best_model.pth",
]


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def replace_once(source, old, new, description):
    count = source.count(old)

    if count != 1:
        raise RuntimeError(
            f"{description}: expected one match, found {count}"
        )

    print(f"{description}: PASS")

    return source.replace(old, new, 1)


def replace_region(source, start, end, replacement, description):
    if source.count(start) != 1:
        raise RuntimeError(
            f"{description}: start marker missing or ambiguous"
        )

    left = source.index(start)
    right = source.index(end, left + len(start))

    print(f"{description}: PASS")

    return source[:left] + replacement + source[right:]


def remove_old_css(source):
    """
    Remove standalone legacy stylesheet statements.

    Keep all application functions and interactive widgets.
    """

    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)

    regions = []

    for node in tree.body:

        if isinstance(node, ast.Assign):
            if any(
                isinstance(target, ast.Name)
                and target.id == "css"
                for target in node.targets
            ):
                regions.append(
                    (node.lineno - 1, node.end_lineno)
                )

        elif isinstance(node, ast.Expr):

            call = node.value

            if not isinstance(call, ast.Call):
                continue

            if not isinstance(call.func, ast.Attribute):
                continue

            if call.func.attr != "markdown":
                continue

            if not isinstance(call.func.value, ast.Name):
                continue

            if call.func.value.id != "st":
                continue

            if not call.args:
                continue

            argument = call.args[0]

            is_css_variable = (
                isinstance(argument, ast.Name)
                and argument.id == "css"
            )

            is_css_literal = (
                isinstance(argument, ast.Constant)
                and isinstance(argument.value, str)
                and argument.value.strip().startswith("<style>")
            )

            if is_css_variable or is_css_literal:
                regions.append(
                    (node.lineno - 1, node.end_lineno)
                )

    if len(regions) != 6:
        raise RuntimeError(
            f"Expected 6 legacy CSS statements, found {len(regions)}"
        )

    for start, end in sorted(regions, reverse=True):
        del lines[start:end]

    print("Legacy stylesheet consolidation: PASS")

    return "".join(lines)


def function_map(source):
    return {
        node.name: ast.dump(node, include_attributes=False)
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
    }


def page_map(source):
    """
    Collect page branches by their original destination names.
    """

    pages = {}

    for node in ast.parse(source).body:

        if not isinstance(node, ast.If):
            continue

        branch = node

        while isinstance(branch, ast.If):

            test = branch.test

            if (
                isinstance(test, ast.Compare)
                and ast.unparse(test.left)
                == "st.session_state.page"
                and len(test.comparators) == 1
                and isinstance(test.comparators[0], ast.Constant)
            ):
                name = test.comparators[0].value

                pages[name] = ast.dump(
                    ast.Module(
                        body=branch.body,
                        type_ignores=[],
                    ),
                    include_attributes=False,
                )

            if (
                len(branch.orelse) == 1
                and isinstance(branch.orelse[0], ast.If)
            ):
                branch = branch.orelse[0]
            else:
                break

    return pages


def replace_visual_line(source, marker, replacement):
    lines = source.splitlines(keepends=True)

    matches = [
        index
        for index, line in enumerate(lines)
        if marker in line
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Visual marker {marker!r}: "
            f"expected one match, found {len(matches)}"
        )

    index = matches[0]
    original = lines[index]

    indent = original[:len(original) - len(original.lstrip())]

    lines[index] = indent + replacement + "\n"

    print(f"Visual update: {marker}: PASS")

    return "".join(lines)


NAVIGATION = '''
NAV = [
    ("Overview", "Home"),
    ("Crop Intelligence", "Scan Plant"),
    ("Care Plan", "My Care Plan"),
    ("Crop Companion", "Crop Companion"),
    ("Farmer's Toolkit", "Farmer's Toolkit"),
    ("Learn & About", "Learn & About"),
]


def navigate(destination):
    st.session_state.page = destination
    st.rerun()


# Keep the native Streamlit theme dark during initial integration.
# Full native-widget light theme compatibility will be tested later.

ui.apply_theme("Dark")


with st.sidebar:

    ui.brand()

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


'''


HOME = '''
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
    c.metric("Session scans", len(st.session_state.assessments))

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
        "Activity from your current session.",
    )

    render_recent()

    st.info(
        "AgroLens provides educational AI screening, "
        "not a confirmed diagnosis. "
        "Even high model scores can be wrong."
    )


'''


def main():

    print("=" * 64)
    print("AGROLENS 2.0 - UI INTEGRATION")
    print("=" * 64)

    for path in [APP, BACKUP, UI, *PROTECTED]:
        if not path.is_file():
            raise FileNotFoundError(path)

    original_hash = sha256(BACKUP)

    if sha256(APP) != original_hash:
        raise RuntimeError(
            "Application differs from the protected backup. "
            "Integration aborted without overwriting anything."
        )

    print("Application and backup SHA-256 match: PASS")

    protected_hashes = {
        path: sha256(path)
        for path in PROTECTED
    }

    original = BACKUP.read_text(encoding="utf-8-sig")

    compile(original, str(BACKUP), "exec")

    compile(
        UI.read_text(encoding="utf-8-sig"),
        str(UI),
        "exec",
    )

    print("Original source and UI syntax: PASS")

    old_functions = function_map(original)
    old_pages = page_map(original)

    source = remove_old_css(original)

    source = replace_once(
        source,
        "import streamlit as st",
        "import streamlit as st\nimport agrolens_ui as ui",
        "Design system import",
    )

    source = replace_once(
        source,
        'initial_sidebar_state="collapsed"',
        'initial_sidebar_state="expanded"',
        "Sidebar initial state",
    )

    source = replace_region(
        source,
        "NAV = [",
        "def assessment(image, crop):",
        NAVIGATION,
        "Workspace navigation",
    )

    source = replace_region(
        source,
        'if st.session_state.page == "Home":',
        'elif st.session_state.page == "Scan Plant":',
        HOME,
        "Overview workspace",
    )

    source = replace_visual_line(
        source,
        'class="result-tile"',
        'ui.result_card(readable_name(label), result["confidence"])',
    )

    source = replace_once(
        source,
        'st.markdown("**Other possible conditions**")',
        'st.markdown("**Top model predictions**")',
        "Prediction heading correction",
    )

    source = replace_once(
        source,
        'st.title("📷 Check my crop")',
        'ui.page_header("Crop Intelligence", '
        '"Choose a crop and analyze leaf photographs.", '
        '"AI ASSESSMENT")',
        "Scanner page heading",
    )

    source = replace_once(
        source,
        'st.title("🗓️ My care plan")',
        'ui.page_header("My Care Plan", '
        '"Organize your observations and monitor crop changes.", '
        '"CROP MANAGEMENT")',
        "Care plan page heading",
    )

    source = replace_visual_line(
        source,
        'class="hero-new"',
        'ui.page_header("Crop Companion", '
        '"Ask about symptoms, scan results, photo tips '
        'and next steps.", "AGRICULTURAL GUIDANCE")',
    )

    source = replace_visual_line(
        source,
        'class="step-card"',
        'ui.feature_card(title, desc, "info")',
    )

    source = replace_visual_line(
        source,
        'class="footer-new"',
        'ui.footer()',
    )

    # Retain the existing bottom navigation as a secondary
    # navigation route, especially for smaller screens.

    source = replace_once(
        source,
        'with st.container(key="agrolens_bottom_dock"):',
        'st.caption("QUICK NAVIGATION")\n'
        'with st.container(key="agrolens_bottom_dock"):',
        "Secondary navigation retained",
    )

    # Validate every original function.
    # Only presentation functions may have changed.

    new_functions = function_map(source)

    allowed_function_changes = {
        "show_result",
        "navigate",
    }

    if set(old_functions) != set(new_functions):
        raise RuntimeError(
            "Original function inventory changed."
        )

    for name, old_function in old_functions.items():

        if name in allowed_function_changes:
            continue

        if old_function != new_functions[name]:
            raise RuntimeError(
                f"Unexpected change to function: {name}"
            )

    print(
        f"Function preservation: PASS "
        f"({len(old_functions)} functions retained)"
    )

    new_pages = page_map(source)

    if set(old_pages) != set(new_pages):
        raise RuntimeError(
            "Original page inventory changed."
        )

    print(
        f"Page preservation: PASS "
        f"({len(old_pages)} destinations retained)"
    )

    # The toolkit must remain exactly unchanged at AST level.

    toolkit = "Farmer's Toolkit"

    if old_pages[toolkit] != new_pages[toolkit]:
        raise RuntimeError(
            "Unexpected modification to Farmer's Toolkit."
        )

    print("Toolkit logic unchanged: PASS")

    # Confirm protected files were not modified.

    for path, digest in protected_hashes.items():
        if sha256(path) != digest:
            raise RuntimeError(
                f"Protected file changed: {path.name}"
            )

    print("Protected application and model files: PASS")

    compile(source, str(APP), "exec")

    print("Integrated application syntax: PASS")

    # Write only after every static validation succeeds.

    temporary = APP.with_suffix(".integration.tmp")

    try:
        temporary.write_text(source, encoding="utf-8")

        compile(
            temporary.read_text(encoding="utf-8"),
            str(APP),
            "exec",
        )

        os.replace(temporary, APP)

    finally:
        if temporary.exists():
            temporary.unlink()

    print()
    print("=" * 64)
    print("AGROLENS UI INTEGRATION: PASS")
    print("=" * 64)
    print(f"Updated: {APP.name}")
    print(f"Backup: {BACKUP.name}")
    print(f"New source size: {APP.stat().st_size} bytes")
    print("Existing model checkpoints unchanged.")
    print("Browser and feature regression tests still required.")


if __name__ == "__main__":
    main()
