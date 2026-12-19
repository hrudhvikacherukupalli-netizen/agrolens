
"""
AgroLens 2.0 - HTML rendering repair.

Repairs the presentation layer only.
Preserves application logic and model files.
"""

import ast
import hashlib
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent

UI = ROOT / "agrolens_ui.py"
BACKUP = ROOT / "agrolens_ui_before_render_fix.py"
APP = ROOT / "AgroLens_2_0.py"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():

    print("=" * 60)
    print("AGROLENS HTML RENDERING REPAIR")
    print("=" * 60)

    for path in (UI, BACKUP, APP):
        if not path.is_file():
            raise FileNotFoundError(path)

    if sha256(UI) != sha256(BACKUP):
        raise RuntimeError(
            "UI module differs from backup. Repair aborted."
        )

    print("Protected UI backup: PASS")

    app_hash = sha256(APP)

    source = BACKUP.read_text(encoding="utf-8-sig")

    compile(source, str(UI), "exec")

    marker = "import streamlit as st"

    if source.count(marker) != 1:
        raise RuntimeError("Streamlit import marker mismatch.")

    helper = '''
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

'''

    tree = ast.parse(source)

    lines = source.splitlines(keepends=True)

    targets = {
        "brand",
        "page_header",
        "section_header",
        "feature_card",
        "workspace_hero",
        "result_card",
        "footer",
    }

    replacements = []
    repaired = set()

    for node in tree.body:

        if not isinstance(node, ast.FunctionDef):
            continue

        if node.name not in targets:
            continue

        for child in ast.walk(node):

            if not isinstance(child, ast.Call):
                continue

            if ast.unparse(child.func) != "st.markdown":
                continue

            if len(child.args) != 1:
                raise RuntimeError(
                    f"Unexpected arguments in {node.name}"
                )

            markup = ast.unparse(child.args[0])

            start = child.lineno - 1
            end = child.end_lineno

            indent = " " * child.col_offset

            replacement = (
                indent
                + "render_html("
                + markup
                + ")\n"
            )

            replacements.append(
                (start, end, replacement)
            )

            repaired.add(node.name)

    if repaired != targets:
        raise RuntimeError(
            f"Missing components: {targets - repaired}"
        )

    if len(replacements) != len(targets):
        raise RuntimeError(
            "Unexpected number of HTML calls."
        )

    for start, end, replacement in sorted(
        replacements,
        reverse=True,
    ):
        lines[start:end] = [replacement]

    source = "".join(lines)

    source = source.replace(marker, helper, 1)

    # Validate repaired source.

    compile(source, str(UI), "exec")

    print("Repaired Python syntax: PASS")

    for name in sorted(repaired):
        print(f"{name}: HTML renderer updated")

    # Verify original functions remain available.

    original_functions = {
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }

    repaired_functions = {
        node.name
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
    }

    if repaired_functions != (
        original_functions | {"render_html"}
    ):
        raise RuntimeError(
            "Unexpected function inventory change."
        )

    print("UI component preservation: PASS")

    if sha256(APP) != app_hash:
        raise RuntimeError(
            "Main application unexpectedly changed."
        )

    print("Main application unchanged: PASS")

    temporary = UI.with_suffix(".repair.tmp")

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

    print()
    print("=" * 60)
    print("AGROLENS HTML RENDERING REPAIR: PASS")
    print("=" * 60)
    print(f"Components repaired: {len(repaired)}")
    print("Main application untouched.")
    print("Model checkpoints untouched.")
    print("Browser verification still required.")


if __name__ == "__main__":
    main()
