"""fallback.py - deterministic reading of the retrieved rows, used when the LLM call fails or no key is set.

No model is involved, so it cannot invent anything: it names each column and copies each value.
"""
from llm.contract import normalize_ctx


def _value(v):
    if isinstance(v, list):
        return ", ".join(_value(x) for x in v) if v else "(none)"
    if v is None:
        return "(no value)"
    return str(v)  # values are copied as stored (291.0 stays 291.0): the reading never reformats numbers


def _label(col):
    return col.replace("_", " ")


def read_rows(ctx, max_rows=25):
    c = normalize_ctx(ctx)
    rows = c["rows"][:max_rows]
    if not rows:
        return ""
    lines = ["From the knowledge graph:"]
    for row in rows:
        lines.append("- " + "; ".join(f"{_label(k)}: {_value(v)}" for k, v in row.items()))
    if len(c["rows"]) > max_rows:
        lines.append(f"(showing {max_rows} of the returned rows)")
    if c["scope"]:
        lines.append(f"Scope: {c['scope']}")
    return "\n".join(lines)
