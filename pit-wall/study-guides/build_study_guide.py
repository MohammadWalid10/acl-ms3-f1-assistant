"""Build study/member-2-study-guide.pdf from study/member-2-study-guide.md (local only, not submitted).

Run from the repo root:  .venv/Scripts/python study/build_study_guide.py [input.md] [output.pdf]
It also draws the two SHAP charts the guide shows (with prediction.predict.shap_plot) into study/figures/.
Blockquotes in the Markdown become the amber "Trap" boxes.
"""
import os
import re
import sys

import markdown
from xhtml2pdf import pisa
from xhtml2pdf.config.resources import ResourceAccessPolicy

STUDY = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(STUDY)))  # the repo root (pit-wall/study-guides -> repo), so prediction/ can be imported

CSS = """
@font-face { font-family: Body; src: url('C:/Windows/Fonts/arial.ttf'); }
@font-face { font-family: Body; font-weight: bold; src: url('C:/Windows/Fonts/arialbd.ttf'); }
@font-face { font-family: Body; font-style: italic; src: url('C:/Windows/Fonts/ariali.ttf'); }
@font-face { font-family: Mono; src: url('C:/Windows/Fonts/cour.ttf'); }
@page { size: a4; margin: 1.5cm 1.6cm 1.7cm 1.6cm;
        @frame footer { -pdf-frame-content: footer; bottom: 0.7cm; margin-left: 1.6cm; margin-right: 1.6cm; height: 0.6cm; } }
body { font-family: Body; font-size: 9.5pt; line-height: 1.35; color: #191919; }
h1 { font-size: 18pt; margin-bottom: 4pt; }
h2 { font-size: 13pt; color: #1f3a5f; border-bottom: 1px solid #c2c2c2; padding-bottom: 2pt; margin-top: 16pt; -pdf-keep-with-next: true; }
h3 { font-size: 10.5pt; margin-top: 10pt; -pdf-keep-with-next: true; }
p { margin: 3pt 0 4pt 0; }
code { font-family: Mono; font-size: 8.5pt; background-color: #f2f2f2; }
pre { font-family: Mono; font-size: 7.8pt; background-color: #f4f4f4; border: 1px solid #e0e0e0; padding: 5pt; }
blockquote { background-color: #fff3d1; border-left: 4px solid #d99a00; padding: 4pt 7pt; margin: 6pt 0; }
table { border: 1px solid #c2c2c2; margin: 4pt 0; }
th { background-color: #eef2f7; font-weight: bold; }
td, th { padding: 2pt 3pt; font-size: 8.3pt; border: 0.5px solid #d6d6d6; vertical-align: top; }
img { width: 16cm; }
#footer { font-size: 7.5pt; color: #666666; text-align: right; }
"""


def draw_figures():
    from prediction.predict import explain_local, prefill, shap_plot
    os.makedirs(os.path.join(STUDY, "figures"), exist_ok=True)
    for name, driver_id, race_id in [("shap_norris_abu_dhabi_2024.png", 846, 1144),
                                     ("shap_verstappen_belgium_2023.png", 830, 1110)]:
        figure = shap_plot(explain_local(prefill(driver_id, race_id)["values"]))
        figure.savefig(os.path.join(STUDY, "figures", name), dpi=150)


def is_list_item(line):
    stripped = line.lstrip()
    return stripped.startswith("- ") or re.match(r"\d+\. ", stripped) is not None


def fix_lists(text):
    """Python-Markdown needs a blank line before a list, and 4 spaces before a nested item."""
    lines = []
    previous = ""
    in_code = False
    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        if not in_code and is_list_item(line):
            if line.startswith("  ") and not line.startswith("    "):
                line = "    " + line.lstrip()  # a nested item: 2 spaces become 4
            if previous.strip() != "" and not is_list_item(previous) and not previous.startswith("   "):
                lines.append("")  # a list must start after a blank line
        lines.append(line)
        previous = line
    return "\n".join(lines)


def local_file(uri, rel):
    """Images in the Markdown are written relative to study/."""
    return os.path.join(STUDY, uri)


def build(source, target):
    with open(source, encoding="utf-8") as f:
        text = f.read()
    title = text.splitlines()[0].lstrip("# ").strip()  # the document's first heading names every page
    html = markdown.markdown(fix_lists(text), extensions=["tables", "fenced_code"])
    page = (f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html}"
            f"<div id='footer'>{title} - page <pdf:pagenumber/></div></body></html>")
    with open(target, "wb") as f:
        # xhtml2pdf 0.2.29 reads local files only under one folder unless told otherwise: allow the guide's
        # folder (its figures) and the Windows fonts folder (Arial and Courier, read in place, never copied).
        policy = ResourceAccessPolicy(base_dir=STUDY, extra_roots=["C:/Windows/Fonts"])
        result = pisa.CreatePDF(page, dest=f, encoding="utf-8", link_callback=local_file, resource_policy=policy)
    print("errors:", result.err, "| saved", target)


if __name__ == "__main__":
    source = os.path.join(STUDY, "member-2-study-guide.md")
    target = os.path.join(STUDY, "member-2-study-guide.pdf")
    if len(sys.argv) >= 3:
        source, target = sys.argv[1], sys.argv[2]
    draw_figures()
    build(source, target)
