"""Build docs/report/report.pdf from docs/report/report.md (the MS1 report's method).

Markdown -> HTML with a print stylesheet (Georgia headings, Segoe UI text, Consolas code) -> headless Chrome
prints it -> a header (title) and footer (page X of N) are drawn on every page. Figures are shown at a fixed
print width from high-resolution files (screenshots at 2x, charts at 300 dpi, the diagram as SVG), so they stay
sharp. The contents list gets real page numbers: the PDF is printed once, the page of every heading is read
from it, and it is printed again with those numbers.

Usage: python build_report_pdf.py <repo root> <output pdf>
"""
import io
import re
import subprocess
import sys
from pathlib import Path

from markdown_it import MarkdownIt
from pypdf import PdfReader, PdfWriter
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

REPO = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
BUILD = Path(__file__).resolve().parent
REPORT_DIR = REPO / "docs" / "report"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

# Print width of each figure; the pixels behind it are 2-3x denser than the screen.
FIGURES = {
    "figures/architecture.png": ("figures/architecture.svg", "17cm", "plain"),
    "figures/app-chat.png": ("figures/app-chat.png", "15.5cm", "shot"),
    "figures/app-follow-up-trace.png": ("figures/app-follow-up-trace.png", "10.5cm", "shot"),
    "figures/app-trace-subgraph.png": ("figures/app-trace-subgraph.png", "10cm", "shot"),
    "figures/app-prediction-form.png": ("figures/app-prediction-form.png", "15.5cm", "shot"),
    "figures/app-prediction.png": ("figures/app-prediction.png", "12cm", "shot"),
    "figures/intent_confusion_rules.png": ("figures/intent_confusion_rules.png", "12.5cm", "plain"),
    "figures/intent_confusion_llm.png": ("figures/intent_confusion_llm.png", "12.5cm", "plain"),
}

CSS = """
@page { size: A4; margin: 2.1cm 2cm 2cm 2cm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 10pt; line-height: 1.45; color: #1f1f1f; }
h1 { font-family: Georgia, serif; font-weight: normal; font-size: 25pt; line-height: 1.2; margin: 0 0 8pt; }
h2 { font-family: Georgia, serif; font-weight: normal; font-size: 16.5pt; margin: 22pt 0 7pt;
     padding-bottom: 3pt; border-bottom: 1px solid #e2ddd4; break-after: avoid; }
h3 { font-size: 11.5pt; font-weight: 600; margin: 15pt 0 4pt; break-after: avoid; }
h2.first { break-before: page; margin-top: 0; }
p { margin: 5pt 0; }
p.meta { color: #5a564e; font-size: 9.5pt; margin: 0 0 14pt; padding-bottom: 10pt; border-bottom: 2px solid #1f1f1f; }
p.owner { color: #6b675f; font-size: 9pt; margin: 0 0 8pt; }
p.part { font-weight: 600; margin: 14pt 0 4pt; break-after: avoid; }
p.part em { font-style: normal; }
p.terms { font-family: Georgia, serif; font-size: 13pt; margin: 18pt 0 6pt; }
ul, ol { margin: 4pt 0; padding-left: 17pt; }
li { margin: 1.5pt 0; }
li p { margin: 2pt 0; }
table { border-collapse: collapse; width: 100%; font-size: 8.6pt; line-height: 1.35; margin: 8pt 0 10pt; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th, td { border: 1px solid #dcd8d0; padding: 3.5pt 5pt; text-align: left; vertical-align: top; overflow-wrap: break-word; }
th { background: #f4f1ec; font-weight: 600; color: #3d3a34; }
code { font-family: Consolas, monospace; font-size: 0.92em; background: #f4f1ec; padding: 0 2pt; border-radius: 2px; }
td code, th code { overflow-wrap: anywhere; }
code.id { white-space: nowrap; overflow-wrap: normal; }
table.reviews { table-layout: fixed; }
table.reviews th:nth-child(1) { width: 4%; } table.reviews th:nth-child(2) { width: 20%; }
table.reviews th:nth-child(3) { width: 22%; } table.reviews th:nth-child(4) { width: 27%; }
table.reviews th:nth-child(5) { width: 27%; }
hr { display: none; }
figure { margin: 10pt 0 12pt; break-inside: avoid; text-align: center; }
figure img { display: block; margin: 0 auto; height: auto; }
figure.shot img { border: 1px solid #d9d4ca; }
figcaption { font-size: 8.8pt; line-height: 1.35; color: #4e4a43; margin: 5pt auto 0; max-width: 15.5cm; }
figcaption b { color: #1f1f1f; }
.toc { margin: 6pt 0 10pt; }
.toc a { display: flex; align-items: baseline; color: #1f1f1f; text-decoration: none; }
.toc .l2 { font-size: 10.3pt; margin-top: 4.5pt; }
.toc .l3 { font-size: 9pt; color: #55514a; margin: 1pt 0 0 16pt; }
.toc .dots { flex: 1; border-bottom: 1px dotted #b3ada3; margin: 0 5pt 3pt; }
.toc .pg { min-width: 16pt; text-align: right; }
"""


def slug(text):
    text = re.sub(r"<[^>]+>", "", text).strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def plain(text):
    return re.sub(r"<[^>]+>", "", text).replace("&amp;", "&").replace("&quot;", '"').replace("&#39;", "'")


def figure(match):
    attrs, caption = match.group(1), match.group(2)
    src = re.search(r'src="([^"]+)"', attrs).group(1)
    alt = re.search(r'alt="([^"]*)"', attrs).group(1)
    file, width, kind = FIGURES[src]
    uri = (REPORT_DIR / file).as_uri()
    number, rest = re.match(r"(Figure \d+\.)(.*)", caption, re.S).groups()
    return (f'<figure class="{kind}"><img src="{uri}" alt="{alt}" style="width: {width}">'
            f'<figcaption><b>{number}</b>{rest}</figcaption></figure>')


def body_html(pages=None):
    text = (REPORT_DIR / "report.md").read_text(encoding="utf-8")
    html = MarkdownIt("commonmark").enable("table").render(text)

    headings = []

    def heading(match):
        level, inner = match.group(1), match.group(2)
        anchor = slug(inner)
        headings.append((int(level), plain(inner), anchor))
        extra = ' class="first"' if anchor == "1-system-architecture" else ""
        return f'<h{level} id="{anchor}"{extra}>{inner}</h{level}>'

    html = re.sub(r"<h([23])>(.*?)</h\1>", heading, html)
    # figures: an image paragraph followed by its italic caption paragraph
    html, count = re.subn(r'<p><img ([^>]*?) ?/?></p>\s*<p><em>(Figure \d+\..*?)</em></p>', figure, html, flags=re.S)
    assert count == len(FIGURES), count
    # code without spaces (names, paths) never breaks inside, except in a table cell just after _ / or .;
    # the review table gets fixed column shares
    html = re.sub(r"<code>([^<\s]+)</code>", r'<code class="id">\1</code>', html)

    def soft_breaks(match):
        return re.sub(r'(<code class="id">)(.*?)(</code>)',
                      lambda m: m.group(1) + re.sub(r"([_/.])", r"\1<wbr>", m.group(2)) + m.group(3), match.group(0))

    html = re.sub(r"<td>.*?</td>", soft_breaks, html, flags=re.S)
    html = html.replace("<table>\n<thead>\n<tr>\n<th>#</th>", '<table class="reviews">\n<thead>\n<tr>\n<th>#</th>', 1)
    assert 'class="reviews"' in html
    # the line under the title, the owner lines and the members' parts
    html = re.sub(r"(</h1>\s*)<p>(<strong>Course:</strong>)", r'\1<p class="meta">\2', html, count=1)
    html = re.sub(r"<p><em>(Owner: .*?)</em></p>", r'<p class="owner">\1</p>', html)
    html = re.sub(r"<p><em>(Member \d's part:?)</em>", r'<p class="part"><em>\1</em>', html)
    html = html.replace("<p><strong>Terms used in this report.</strong></p>", '<p class="terms">Terms used in this report</p>')
    # the contents: every section and subsection, with its page
    rows = []
    for k, (level, title, anchor) in enumerate(headings):
        page = str(pages[k]) if pages else "0"
        rows.append(f'<a class="l{level}" href="#{anchor}"><span class="t">{title}</span>'
                    f'<span class="dots"></span><span class="pg">{page}</span></a>')
    toc = '<h2 class="contents">Contents</h2><div class="toc">' + "".join(rows) + "</div>"
    html, count = re.subn(r"<p><strong>Contents</strong></p>\s*<ol>.*?</ol>", toc, html, count=1, flags=re.S)
    assert count == 1
    return html, headings


def print_pdf(html, name):
    title = plain(re.search(r"<h1>(.*?)</h1>", html).group(1))
    page = (f'<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>'
            f"<style>{CSS}</style></head><body>{html}</body></html>")
    source = BUILD / (name + ".html")
    source.write_text(page, encoding="utf-8")
    raw = BUILD / (name + ".pdf")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--generate-pdf-document-outline", f"--print-to-pdf={raw}", source.as_uri()],
                   check=True, capture_output=True, timeout=300)
    return raw, title


def norm(text):
    return "".join(ch for ch in text.lower() if ch.isalnum())


def heading_pages(pdf, headings):
    texts = [norm(p.extract_text() or "") for p in PdfReader(str(pdf)).pages]
    first = next(i for i, t in enumerate(texts) if norm("Owner: Member 4 (integration).") in t)  # section 1's page
    pages, at = [], first
    for _, title, _ in headings:
        key = norm(title)
        while key not in texts[at]:
            at += 1
        pages.append(at + 1)
    return pages


html, headings = body_html()
draft, _ = print_pdf(html, "draft")
pages = heading_pages(draft, headings)
html, _ = body_html(pages)
final, title = print_pdf(html, "final")
assert heading_pages(final, headings) == pages, "the contents numbers moved a heading"

# header and footer on every page, as in the MS1 report
pdfmetrics.registerFont(TTFont("SegoeUI", r"C:\Windows\Fonts\segoeui.ttf"))
writer = PdfWriter(clone_from=PdfReader(str(final)))
n = len(writer.pages)
for i, page in enumerate(writer.pages, 1):
    w, h = float(page.mediabox.width), float(page.mediabox.height)
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(w, h))
    c.setFont("SegoeUI", 7.5)
    c.setFillColor(HexColor("#6b675f"))
    if i > 1:
        c.drawString(2 * 72 / 2.54, h - 1.2 * 72 / 2.54, title)
    c.drawRightString(w - 2 * 72 / 2.54, 1.1 * 72 / 2.54, f"Page {i} of {n}")
    c.save()
    page.merge_page(PdfReader(buf).pages[0])
writer.add_metadata({"/Title": title, "/Author": "Team 53", "/Subject": "ACL Milestone 3, German University in Cairo",
                     "/Creator": "docs/report/report.md"})
with open(OUT, "wb") as f:
    writer.write(f)
print("written", OUT, n, "pages; contents pages:", pages)
