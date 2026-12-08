"""Build docs/report/report.pdf from docs/report/report.md with the team's study-guide builder.

Usage: python build_report_pdf.py <build_study_guide.py folder> <repo root> <output pdf>

It reuses build_study_guide.build (its CSS, list fixing and Arial/Courier fonts) and changes only:
- where images are read from: relative to docs/report/, inside the repo root;
- headings get anchors, so the contents list links work in the PDF;
- wide tables get a smaller font so no column is squeezed off the page.
"""
import os
import re
import sys

guide_dir, repo, target = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, guide_dir)
import build_study_guide as guide  # noqa: E402
import markdown as real_markdown  # noqa: E402

REPORT_DIR = os.path.join(repo, "docs", "report")
SOURCE = os.path.join(REPORT_DIR, "report.md")


def slug(text):
    """GitHub's heading anchor: lower case, punctuation dropped, spaces to hyphens."""
    text = re.sub(r"<[^>]+>", "", text).strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


TABLE_WIDTH = 500.0  # points: A4 width less the page margins
CELL_PAD = 9.0       # points: cell padding and borders
CODE_PT, TEXT_PT = 7.0, 7.8


def token_widths(cell):
    """Widths in points of the unbreakable pieces of one cell (code in Courier, text in Arial)."""
    cell = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", cell.strip())
    widths = []
    for k, part in enumerate(cell.split("`")):
        is_code = k % 2 == 1
        for token in part.replace("**", "").split():
            per_char = 0.6 * CODE_PT if is_code else 0.56 * TEXT_PT
            widths.append(len(token) * per_char)
    return widths


def column_widths(rows):
    """The CSS automatic table layout: every column at least its longest word, the rest shared by content."""
    n = max(len(r) for r in rows)
    low = [0.0] * n
    high = [0.0] * n
    for row in rows:
        for j, cell in enumerate(row):
            pieces = token_widths(cell)
            if not pieces:
                continue
            space = 0.28 * TEXT_PT
            low[j] = max(low[j], max(pieces) + CELL_PAD)
            high[j] = max(high[j], sum(pieces) + space * (len(pieces) - 1) + CELL_PAD)
    if sum(high) <= TABLE_WIDTH:
        widths = [h * TABLE_WIDTH / sum(high) for h in high]
    elif sum(low) >= TABLE_WIDTH:
        widths = low
    else:
        share = (TABLE_WIDTH - sum(low)) / (sum(high) - sum(low))
        widths = [lo + (hi - lo) * share for lo, hi in zip(low, high)]
    total = sum(widths)
    return [100.0 * w / total for w in widths]


def tables_in(text):
    tables, current = [], []
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            if not re.match(r"^\|[-| :]+\|$", line.strip()):
                current.append(line.strip().strip("|").split("|"))
        elif current:
            tables.append(current)
            current = []
    return tables


def to_html(text, extensions=None):
    html = real_markdown.markdown(text, extensions=extensions or [])

    # Column widths from the content, set on each table's header cells.
    widths = [column_widths(t) for t in tables_in(text)]
    parts = re.split(r"(<table>.*?</table>)", html, flags=re.S)
    k = 0
    for i, part in enumerate(parts):
        if part.startswith("<table>"):
            for w in widths[k]:
                part = part.replace("<th>", '<th width="%.1f%%">' % w, 1)
            parts[i] = part
            k += 1
    assert k == len(widths), (k, len(widths))
    html = "".join(parts)

    def anchor(match):
        level, inner = match.group(1), match.group(2)
        return '<h%s><a name="%s"></a>%s</h%s>' % (level, slug(inner), inner, level)

    html = re.sub(r"<h([23])>(.*?)</h\1>", anchor, html)
    # Figure sizes: the wide architecture diagram at full width, the two square matrices smaller.
    html = re.sub(r'<img (alt="System architecture")', r'<img class="wide" \1', html)
    html = re.sub(r'<img (alt="[^"]*confusion matrix")', r'<img class="matrix" \1', html)
    # Captions: the italic paragraph right after a figure, centred and smaller.
    html = re.sub(r"<p><em>(Figure \d+\..*?)</em></p>",
                  r'<p class="caption"><em>\1</em></p>', html)
    return html


class MarkdownShim:
    markdown = staticmethod(to_html)


guide.markdown = MarkdownShim
guide.STUDY = repo  # the resource policy's base folder: figures and eval/results are both inside it
guide.local_file = lambda uri, rel: os.path.normpath(os.path.join(REPORT_DIR, uri))
guide.CSS = guide.CSS + """
p.caption { font-size: 8.3pt; color: #444444; text-align: center; margin: 2pt 0 10pt 0; }
td, th { font-size: 7.8pt; }
td code, th code { font-size: 7pt; }
img.wide { width: 17.5cm; }
img.matrix { width: 11.5cm; }
"""
guide.build(SOURCE, target)
