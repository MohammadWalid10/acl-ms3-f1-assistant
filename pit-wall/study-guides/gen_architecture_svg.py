"""Write docs/report/figures/architecture.svg: the system architecture as a portrait vector drawing.

The same boxes, texts and arrows as the earlier Mermaid figure; laid out in two columns
(question path left, prediction path right) around the one knowledge graph, so it reads at page width.
Usage: python gen_arch.py <out.svg>
"""
import sys
from xml.sax.saxutils import escape

W, H = 900, 772
LINE = 16.5
STYLE = {
    "common": ("#f3f1ec", "#77736b"),
    "question": ("#eaf1fb", "#4a78b5"),
    "prediction": ("#fdf2e3", "#c4862b"),
    "store": ("#e7f4ea", "#3d8b4f"),
}
parts = []


def box(x, y, w, lines, kind):
    fill, stroke = STYLE[kind]
    h = 14 + LINE * len(lines)
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>')
    for k, line in enumerate(lines):
        weight = ' font-weight="700"' if k == 0 else ""
        parts.append(f'<text x="{x + w / 2}" y="{y + 19 + LINE * k}" text-anchor="middle"{weight}>{escape(line)}</text>')
    return {"x": x, "y": y, "w": w, "h": h, "cx": x + w / 2, "bottom": y + h, "right": x + w, "mid": y + h / 2}


def cylinder(x, y, w, lines, kind):
    fill, stroke = STYLE[kind]
    ry = 10
    h = 22 + LINE * len(lines) + ry
    body = (f'M{x},{y + ry} L{x},{y + h - ry} A{w / 2},{ry} 0 0 0 {x + w},{y + h - ry} '
            f'L{x + w},{y + ry} A{w / 2},{ry} 0 0 0 {x},{y + ry} Z')
    parts.append(f'<path d="{body}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>')
    parts.append(f'<ellipse cx="{x + w / 2}" cy="{y + ry}" rx="{w / 2}" ry="{ry}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>')
    for k, line in enumerate(lines):
        weight = ' font-weight="700"' if k == 0 else ""
        parts.append(f'<text x="{x + w / 2}" y="{y + 2 * ry + 17 + LINE * k}" text-anchor="middle"{weight}>{escape(line)}</text>')
    return {"x": x, "y": y, "w": w, "h": h, "cx": x + w / 2, "bottom": y + h, "right": x + w, "mid": y + h / 2}


def arrow(points, both=False):
    d = "M" + " L".join(f"{px},{py}" for px, py in points)
    start = ' marker-start="url(#head-start)"' if both else ""
    parts.append(f'<path d="{d}" fill="none" stroke="#56534d" stroke-width="1.4"{start} marker-end="url(#head)"/>')


def label(x, y, lines, anchor="start"):
    for k, line in enumerate(lines):
        parts.append(f'<text class="edge" x="{x}" y="{y + 13 * k}" text-anchor="{anchor}">{escape(line)}</text>')


LEFT, CENTER, RIGHT = 34, 380, 586
COL, MID = 280, 160

ask = box(354, 10, 220, ["Chat view", "the user's message"], "common")
pre = box(304, 82, 320, ["1 · Preprocessing", "intent: LLM classifier, rules if it fails",
                          "entities: drivers, teams, circuits,", "races, seasons and ranges",
                          "session: entity cache, follow-ups,", "clarifying questions"], "common")
row2 = pre["bottom"] + 70
ret = box(LEFT, row2, COL, ["2 · Retrieval", "13 parameterised Cypher templates",
                             "ids and years as $parameters,", "read-only, LIMIT or aggregation"], "question")
kg = cylinder(CENTER, row2 - 14, MID, ["One knowledge graph", "Milestone 2 schema,", "unchanged",
                                        "Neo4j: 51,113 nodes,", "163,510 relationships"], "store")
form = box(RIGHT, row2, COL, ["Prediction view", "form filled from the chat",
                               "(defaults in gray) or typed by hand;", "invalid rows refused"], "prediction")
row3 = ret["bottom"] + 60
llm = box(LEFT, row3, COL, ["3 · Language model", "grounded prompt: persona,",
                             "context (question, intent, entities,", "scope, rows), task; two chosen",
                             "models answer the same prompt"], "question")
model = box(RIGHT, row3, COL, ["Saved Milestone 1 model", "pre-race features, MS1 preprocessing,",
                                "threshold 0.171, never retrained;", "SHAP and LIME computed live"], "prediction")
row4 = llm["bottom"] + 60
out = box(LEFT, row4, COL, ["4 · Interface: chat view", "both answers labelled with the model id,",
                             "retrieval trace, entity cache;", "every turn logged"], "question")
expl = box(RIGHT, row4, COL, ["Explanation", "values, strongest pushes, global SHAP,",
                               "graph facts from earlier races", "→ language model"], "prediction")
shown = box(RIGHT, expl["bottom"] + 44, COL, ["Prediction view", "probability, class, actual finish;",
                                              "SHAP plot beside the explanation"], "prediction")

# column headings
parts.append(f'<text class="head" x="{LEFT}" y="{row2 - 12}">QUESTION PATH</text>')
parts.append(f'<text class="head" x="{RIGHT + COL}" y="{row2 - 12}" text-anchor="end">PREDICTION PATH</text>')

arrow([(ask["cx"], ask["bottom"]), (ask["cx"], pre["y"])])
arrow([(pre["x"] + 70, pre["bottom"]), (ret["cx"] + 30, ret["y"])])
label(ret["cx"] - 12, pre["bottom"] + 24, ["question intent", "+ entities"], "end")
arrow([(pre["right"] - 70, pre["bottom"]), (form["cx"] - 30, form["y"])])
label(form["cx"] + 10, pre["bottom"] + 24, ["podium_prediction:", "driver, race, given values"])
arrow([(ret["right"], ret["mid"]), (kg["x"], ret["mid"])], both=True)
label((ret["right"] + kg["x"]) / 2, ret["mid"] + 20, ["Cypher with", "parameters", "/ rows"], "middle")
arrow([(ret["cx"], ret["bottom"]), (llm["cx"], llm["y"])])
label(ret["cx"] + 9, ret["bottom"] + 24, ["rows (none: fixed message,", "no model call)"])
arrow([(llm["cx"], llm["bottom"]), (out["cx"], out["y"])])
label(llm["cx"] + 9, llm["bottom"] + 24, ["two answers (failure: API connection", "error + rows read out)"])
lane = 14
arrow([(pre["x"], pre["mid"]), (lane, pre["mid"]), (lane, out["mid"]), (out["x"], out["mid"])])
label((lane + pre["x"]) / 2, pre["mid"] - 8, ["out of scope: fixed refusal, no trace"], "middle")
arrow([(form["cx"], form["bottom"]), (model["cx"], model["y"])])
label(form["cx"] + 9, form["bottom"] + 34, ["19 values"])
arrow([(model["cx"], model["bottom"]), (expl["cx"], expl["y"])])
arrow([(kg["cx"], kg["bottom"]), (expl["x"], expl["mid"])])
label(kg["cx"] + 4, kg["bottom"] + 70, ["races before", "the scored one"], "end")
arrow([(expl["cx"], expl["bottom"]), (shown["cx"], shown["y"])])

height = shown["bottom"] + 12
svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" font-family="Segoe UI, Arial, sans-serif" font-size="12.5" fill="#222222">
<defs>
<marker id="head" viewBox="0 0 10 10" refX="9.5" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#56534d"/></marker>
<marker id="head-start" viewBox="0 0 10 10" refX="0.5" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M10,0 L0,5 L10,10 z" fill="#56534d"/></marker>
<style>text.edge {{ font-size: 11px; fill: #4a4740; font-style: italic; paint-order: stroke; stroke: #ffffff; stroke-width: 4px; stroke-linejoin: round; }} text.head {{ font-size: 10.5px; font-weight: 700; letter-spacing: 1px; fill: #7a766d; }}</style>
</defs>
<rect width="{W}" height="{height}" fill="#ffffff"/>
{chr(10).join(parts)}
</svg>
"""
open(sys.argv[1], "w", encoding="utf-8").write(svg)
print("written", sys.argv[1], W, "x", height)
