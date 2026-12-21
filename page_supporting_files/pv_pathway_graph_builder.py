import os
import json
import networkx as nx

LEVEL_X = {
    "stressor": 100,
    "mechanism": 400,
    "failure": 700,
    "performance_loss": 1000
}

def split_into_pathways(nodes):
    id_map = {n["id"]: n for n in nodes}
    visited = set()
    pathways = []

    def dfs(node_id, group):
        if node_id in visited:
            return

        visited.add(node_id)
        group.add(node_id)

        node = id_map[node_id]

        # forward
        for child in node["child_ids"]:
            dfs(child, group)

        # reverse
        for n in nodes:
            if node_id in n["child_ids"]:
                dfs(n["id"], group)

    # ✅ THIS MUST BE OUTSIDE dfs
    for n in nodes:
        if n["id"] not in visited:
            group = set()
            dfs(n["id"], group)
            pathways.append(group)

    # ✅ filter small pathways
    pathways = [p for p in pathways if len(p) >= 2]

    return pathways

def _quotes(locs):
    """information_locations -> JSON-safe list of {quote, page, line, section}."""
    out = []
    for loc in (locs if locs is not None else []):
        try:
            q = str(loc.get("quote") or "").strip()
        except AttributeError:
            continue
        if not q:
            continue
        def num(v):
            try:
                return int(v)
            except (TypeError, ValueError):
                return None
        out.append({"quote": q, "page": num(loc.get("page")), "line": num(loc.get("line")),
                    "section": str(loc.get("section") or "")})
    return out



import re as _re


def _links(raw, selected_ids):
    """child_links (JSON string in the parquet) -> list of dicts for the detail panel, only links shown in this pathway"""
    if raw is None or (isinstance(raw, float)):
        return []
    try:
        L = json.loads(raw) if isinstance(raw, str) else list(raw)
    except (ValueError, TypeError):
        return []
    return [l for l in L if l.get("target") in selected_ids]
import textwrap as _tw

_LINE_CH = 15          # ~chars per line at 18px bold in a 168px text box
_DETAIL_MAX = 70       # specific part of a "Class: detail" label shown on the node


def node_label(term):
    """Short on-node label. v3 terms look like 'Class name (examples): paper-specific detail';
    show the class name without its parenthetical, then a trimmed detail on the next line."""
    t = str(term or "").strip()
    if ": " in t:
        head, detail = t.split(": ", 1)
        head = _re.sub(r"\s*\(.*?\)", "", head).strip() or head
        detail = detail.strip()
        if len(detail) > _DETAIL_MAX:
            detail = detail[:_DETAIL_MAX].rsplit(" ", 1)[0] + "…"
        return f"{head}:\n{detail}" if detail else head
    return t if len(t) <= 90 else t[:90].rsplit(" ", 1)[0] + "…"


def node_height(label, line_ch=_LINE_CH):
    lines = sum(max(1, len(_tw.wrap(part, line_ch))) for part in label.split("\n"))
    return max(60, 23 * lines + 22)


def build_elements(json_data, pathway_idx=0):
    """
    Build Cytoscape elements for a selected pathway
    """
    nodes = json_data["pathways_graph"]

    # split into pathways
    pathways = split_into_pathways(nodes)

    if not pathways:
        return [], 0

    # safety check
    if pathway_idx >= len(pathways):
        return [], len(pathways)

    selected_ids = pathways[pathway_idx]

    elements = []

    # horizontal layout by category
    category_x = {
        "stressor": 0,
        "mechanism": 1,
        "failure": 2,
        "performance_impact": 3
    }

    # track vertical spacing per category (better layout)
    y_counter = {
        "stressor": 0,
        "mechanism": 0,
        "failure": 0,
        "performance_impact": 0
    }

    # columns: category, plus one sub-column per same-category step (M->M, P->P), so chains read left to right
    sel = [n for n in nodes if n["id"] in selected_ids]
    by_id = {n["id"]: n for n in sel}
    sub = {n["id"]: 0 for n in sel}
    back = ("cascade", "thermal_feedback")
    for _ in range(20):
        changed = False
        for n in sel:
            kinds = list(n.get("child_kinds", [])) if n.get("child_kinds") is not None else []
            for j, c in enumerate(n["child_ids"]):
                if c in by_id and by_id[c]["category"] == n["category"] and (kinds[j] if j < len(kinds) else "forward") not in back \
                        and sub[c] < sub[n["id"]] + 1 and sub[n["id"]] < 6:
                    sub[c] = sub[n["id"]] + 1; changed = True
        if not changed:
            break
    order = ["stressor", "mechanism", "failure", "performance_impact"]
    base, acc = {}, 0
    for cat in order:
        depth = max([sub[n["id"]] for n in sel if n["category"] == cat], default=-1)
        if depth >= 0:
            base[cat] = acc; acc += depth + 1
    col_y = {}
    # node width adapts to the number of columns: many columns -> narrower nodes with wrapped text, so the
    # graph still fits the box at ~zoom 1 and the 18px font stays readable (2026-11-16)
    ncol = max(acc, 1)
    node_w = int(max(118, min(180, 1050 / ncol - 44)))
    line_ch = max(9, int((node_w - 14) / 10.6))

    for n in sel:
        cat = n["category"]

        # tooltip text
        tooltip = (
            f"{n['brief_term']} ({cat})\n"
            f"{n.get('detailed_term', '')}\n"
            f"{n.get('reasoning', '')}"
        )

        col = base.get(cat, 0) + sub[n["id"]]
        label = node_label(n["brief_term"])
        h = node_height(label, line_ch)
        x = col * (node_w + 44)
        y = col_y.get(col, 0) + h / 2          # stack by real node height so tall nodes never overlap
        col_y[col] = col_y.get(col, 0) + h + 30

        elements.append({
            "data": {
                "id": str(n["id"]),
                "label": label,
                "full_label": str(n["brief_term"]),
                "h": h,
                "w": node_w,
                "tw": node_w - 12,
                "category": cat,
                "title": tooltip,
                # raw source text for the node detail panel
                "detailed": str(n.get("detailed_term") or ""),
                "reasoning": str(n.get("reasoning") or ""),
                "child_reasoning": str(n.get("child_reasoning") or ""),
                # v3 (2026-11-16): named links with edge reasoning + quotes, standard class, measured change
                "child_links": _links(n.get("child_links"), selected_ids),
                "concept_name": str(n.get("concept_name") or ""),
                "changes": str(n.get("changes") or ""),
                "components": [str(c) for c in (n.get("components") if n.get("components") is not None else [])],
                "quotes": _quotes(n.get("information_locations")),
            },
            "position": {"x": x, "y": y}
        })

        # edges (v3 data: evidence letter D/O/E/I/S on each edge, * = no mechanism stated)
        ev = list(n.get("child_evidence", [])) if n.get("child_evidence") is not None else []
        kinds = list(n.get("child_kinds", [])) if n.get("child_kinds") is not None else []
        for j, child in enumerate(n["child_ids"]):
            if child in selected_ids:
                kind = kinds[j] if j < len(kinds) else "forward"
                elements.append({
                    "data": {
                        "source": str(n["id"]),
                        "target": str(child),
                        "evidence": ev[j] if j < len(ev) else "",
                        "kind": kind,
                    },
                    "classes": "feedback" if kind in back else "",
                })

    return elements, len(pathways)

## Common pathway builder
def load_nodes(folder):
    nodes = {}
    for root, _, files in os.walk(folder):
        for f in files:
            if f.endswith(".json"):
                path = os.path.join(root, f)
                data = json.load(open(path))
                if "id" in data:
                    nodes[data["id"]] = data
    return nodes

def build_graph(nodes):
    G = nx.DiGraph()

    for node_id, node in nodes.items():
        G.add_node(node_id, label=node.get("title", node_id), type=node["node_type"])

        # parent edges
        for p in node.get("parent_nodes", []):
            G.add_edge(p["id"], node_id)

        # child edges
        for c in node.get("child_nodes", []):
            G.add_edge(node_id, c["id"])

    return G

def simplify_label(node):
    if "display_name" in node:
        return node["display_name"]

    title = node.get("title", "")
    return title.split(" in ")[0][:40]  # simple fallback


def to_cytoscape_positioned(nodes, G):
    elements = []
    y_offsets = {}   # initialised lazily so unknown node types don't crash

    spacing_y = 80

    for node_id, node in nodes.items():
        node_type = node["node_type"]
        x = LEVEL_X.get(node_type, 1200)

        if node_type not in y_offsets:
            y_offsets[node_type] = 0
        y = y_offsets[node_type]
        y_offsets[node_type] += spacing_y

        elements.append({
            "data": {
                "id": node_id,
                "label": simplify_label(node),
                "type": node_type
            },
            "position": {"x": x, "y": y}
        })

    for source, target in G.edges():
        elements.append({
            "data": {"source": source, "target": target}
        })

    return elements