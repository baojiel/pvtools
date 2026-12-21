"""Compact SVG thumbnails of a paper's degradation pathway graph.

Used by the PV Pathway map: hover tooltip (small) and the map detail panel (larger).
Layout: four columns (stressor → mechanism → failure → performance impact); nodes in
each column are ordered by connected component and then by the mean row of their
parents, which keeps edge crossings low. Returns an SVG data URI for html.Img.
"""
from collections import defaultdict
from html import escape
from urllib.parse import quote

COLORS = {
    "stressor": "#6D2E6B",
    "mechanism": "#A65DA3",
    "failure": "#4A8FD4",
    "performance_impact": "#1F3F8C",
}
COLS = ["stressor", "mechanism", "failure", "performance_impact"]
CAT_LABEL = {"stressor": "Stressor", "mechanism": "Mechanism",
             "failure": "Failure", "performance_impact": "Performance"}


def _as_list(x):
    return x.tolist() if hasattr(x, "tolist") else list(x or [])


def _norm(nodes):
    out = []
    for n in _as_list(nodes):
        cat = n.get("category")
        if cat not in COLORS:
            continue
        out.append({"id": int(n["id"]), "cat": cat,
                    "label": str(n.get("brief_term") or ""),
                    "children": [int(c) for c in _as_list(n.get("child_ids"))]})
    ids = {n["id"] for n in out}
    for n in out:
        n["children"] = [c for c in n["children"] if c in ids and c != n["id"]]
    return out


def _components(nodes):
    adj = defaultdict(set)
    for n in nodes:
        for c in n["children"]:
            adj[n["id"]].add(c); adj[c].add(n["id"])
    comp, k = {}, 0
    for n in nodes:
        if n["id"] in comp:
            continue
        stack = [n["id"]]
        while stack:
            x = stack.pop()
            if x in comp:
                continue
            comp[x] = k
            stack.extend(adj[x] - comp.keys())
        k += 1
    return comp, k


def _layout(nodes):
    """Order nodes inside each category column.

    Cross-column parents decide the order (barycentre); a node whose parent sits in
    the same column (M→M, F→F, P→P chains) is placed directly below that parent so
    the chain reads top-to-bottom.
    """
    comp, ncomp = _components(nodes)
    by_id = {n["id"]: n for n in nodes}
    parents = defaultdict(list)
    for n in nodes:
        for c in n["children"]:
            parents[c].append(n["id"])
    order = {}
    cols = {}
    for ci, cat in enumerate(COLS):
        col = [n for n in nodes if n["cat"] == cat]
        same = {n["id"]: [p for p in parents[n["id"]] if by_id[p]["cat"] == cat] for n in col}
        roots = [n for n in col if not same[n["id"]]]
        def key(n):
            ps = [order[p] for p in parents[n["id"]] if p in order]
            return (comp[n["id"]], sum(ps) / len(ps) if ps else 0, n["id"])
        roots.sort(key=key)
        seq, seen = [], set()
        def visit(n):
            if n["id"] in seen:
                return
            seen.add(n["id"]); seq.append(n)
            kids = [by_id[c] for c in n["children"] if by_id[c]["cat"] == cat]
            for k in sorted(kids, key=key):
                visit(k)
        for r in roots:
            visit(r)
        for n in col:          # cycles inside a column, if any
            visit(n)
        for r, n in enumerate(seq):
            order[n["id"]] = r
        cols[cat] = seq
    return cols, ncomp


def _trunc(s, n):
    s = s.strip()
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def pathway_svg(nodes, width=300, max_rows=None, font=9, header=True, max_lines=2):
    """Return an SVG string for the pathway graph."""
    nodes = _norm(nodes)
    if not nodes:
        return ""
    cols, _ = _layout(nodes)
    hidden = {}
    if max_rows:
        for c in COLS:
            hidden[c] = max(0, len(cols[c]) - max_rows)
            cols[c] = cols[c][:max_rows]
    shown = {n["id"] for c in COLS for n in cols[c]}
    nrows = max(1, max(len(v) for v in cols.values()))
    pad, gap = 6, 14
    top = 16 if header else pad
    colw = (width - 2 * pad - 3 * gap) / 4
    boxh, vgap = font * (0.7 + 1.1 * max_lines), font * 0.9
    more = max_rows and any(hidden.values())
    height = top + nrows * (boxh + vgap) + pad + (font * 1.4 if more else 0)
    chars = max(6, int((colw - 4) / (font * 0.56)))
    pos = {}
    parts = []
    for ci, cat in enumerate(COLS):
        x = pad + ci * (colw + gap)
        col = cols[cat]
        # vertically centre shorter columns
        off = (nrows - len(col)) * (boxh + vgap) / 2
        for r, n in enumerate(col):
            y = top + off + r * (boxh + vgap)
            pos[n["id"]] = (x, y)
        if header:
            parts.append(f'<text x="{x + colw / 2:.1f}" y="10" text-anchor="middle" '
                         f'font-size="{font - 1.5}" fill="#6b7280" font-weight="600">{CAT_LABEL[cat]}</text>')
    edges = []
    for n in nodes:
        if n["id"] not in shown:
            continue
        x1, y1 = pos[n["id"]]
        for c in n["children"]:
            if c not in shown:
                continue
            x2, y2 = pos[c]
            sx, sy = x1 + colw, y1 + boxh / 2
            ex, ey = x2, y2 + boxh / 2
            if x2 <= x1:  # same-column edge (M→M, F→F, P→P): vertical connector
                cx = x1 + colw / 2
                d = f"M{cx:.1f},{y1 + boxh:.1f} L{cx:.1f},{y2:.1f}"
            else:
                mx = (sx + ex) / 2
                d = f"M{sx:.1f},{sy:.1f} C{mx:.1f},{sy:.1f} {mx:.1f},{ey:.1f} {ex:.1f},{ey:.1f}"
            edges.append(f'<path d="{d}" fill="none" stroke="#9aa5b8" stroke-width="1" stroke-opacity="0.75"/>')
    boxes = []
    for cat in COLS:
        for n in cols[cat]:
            x, y = pos[n["id"]]
            label = _trunc(n["label"], chars * max_lines)
            # split into up to two lines
            words, lines, cur = [w if len(w) <= chars else w[:chars - 1] + "…" for w in label.split(" ")], [], ""
            for w in words:
                if len(cur) + len(w) + 1 > chars and cur:
                    lines.append(cur); cur = w
                else:
                    cur = (cur + " " + w).strip()
            lines.append(cur)
            if len(lines) > max_lines:
                lines = lines[:max_lines - 1] + [_trunc(" ".join(lines[max_lines - 1:]), chars)]
            lines = [escape(l) for l in lines]
            ty = y + boxh / 2 - (len(lines) - 1) * font * 0.55 + font * 0.35
            tspans = "".join(f'<tspan x="{x + colw / 2:.1f}" y="{ty + i * font * 1.1:.1f}">{l}</tspan>'
                             for i, l in enumerate(lines))
            boxes.append(
                f'<g><title>{escape(n["label"])}</title>'
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{colw:.1f}" height="{boxh:.1f}" rx="4" fill="{COLORS[cat]}"/>'
                f'<text text-anchor="middle" font-size="{font}" fill="white" font-weight="600">{tspans}</text></g>')
    if more:
        for ci, cat in enumerate(COLS):
            if hidden.get(cat):
                x = pad + ci * (colw + gap)
                parts.append(f'<text x="{x + colw / 2:.1f}" y="{height - pad + 1:.1f}" text-anchor="middle" '
                             f'font-size="{font - 1}" fill="#6b7280">+{hidden[cat]} more</text>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height:.0f}" '
            f'viewBox="0 0 {width} {height:.0f}" font-family="Inter, system-ui, -apple-system, Arial, sans-serif">'
            + "".join(parts) + "".join(edges) + "".join(boxes) + "</svg>")


def svg_data_uri(svg):
    return "data:image/svg+xml;charset=utf-8," + quote(svg) if svg else ""


def pathway_stats(nodes):
    nodes = _norm(nodes)
    _, ncomp = _components(nodes) if nodes else ({}, 0)
    cnt = {c: sum(1 for n in nodes if n["cat"] == c) for c in COLS}
    return cnt, ncomp


def build_thumbnails(data):
    """data: {eid: {'pathways_graph': nodes}} -> {eid: {'small': uri, 'large': uri, 'stats': ...}}"""
    out = {}
    for eid, d in data.items():
        g = d.get("pathways_graph")
        out[eid] = {
            "small": svg_data_uri(pathway_svg(g, width=300, max_rows=6, font=9)),
            "large": svg_data_uri(pathway_svg(g, width=330, font=9, max_lines=3)),
            "stats": pathway_stats(g),
        }
    return out
