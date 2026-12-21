"""Literature-frequency view of common degradation pathways (PID, Crack).

Data: data/common_pathway_freq/freq_<fault>.json, produced by
pv_llm_pathway/common_pathway_freq/compute_freq.py from the reviewed per-paper
pathway graphs. Each per-paper node is mapped to a canonical class; edge width
= number of papers whose graph contains that class-to-class step.
"""
import json, os, re, textwrap
import dash
from dash import html, dcc, Input, Output, State, ALL
import dash_bootstrap_components as dbc
import plotly.graph_objects as go

from page_supporting_files.pv_pathway_layout import allc

_DIR = "data/common_pathway_freq"
_FILES = {"PID": "freq_pid.json", "Crack": "freq_crack.json", "Hot spot": "freq_hotspot.json",
          "Delamination": "freq_delamination.json"}
FREQ = {}
for _f, _fn in _FILES.items():
    _p = os.path.join(_DIR, _fn)
    if os.path.exists(_p):
        FREQ[_f] = json.load(open(_p))

# LLM-grouped link reasons per edge: "stage|label -> stage|label" -> [{label, ids}]
_TP = os.path.join(_DIR, "reason_themes.json")
THEMES = json.load(open(_TP)) if os.path.exists(_TP) else {}

STAGE_COLOR = {"stressor": allc[0], "mechanism": allc[1], "failure": allc[2], "performance_impact": allc[3]}
STAGE_NAME = {"stressor": "Stressor", "mechanism": "Mechanism", "failure": "Failure",
              "performance_impact": "Performance Impact"}
_COL_BASE = {"stressor": 0, "mechanism": 1, "failure": 3, "performance_impact": 5}
DEFAULT_MIN = 5
FAULT_MIN = {"Crack": 10, "Delamination": 10}   # crowded faults start at a higher threshold
SANKEY_H = 470
_FONT = "Arial"
_INK, _MUTED, _LINE = "#1f2937", "#6b7280", "#e5e7eb"



# ─────────────────────────────────────────────────────────────────────────────
# graph construction
# ─────────────────────────────────────────────────────────────────────────────
def _nid(k):
    return re.sub(r"[^a-z0-9]+", "-", f"{k[0]}-{k[1]}".lower()).strip("-")


def _filtered_edges(d, min_n, show_perf, show_other):
    E = []
    for e in d["edges"]:
        s, t = tuple(e["source"]), tuple(e["target"])
        if e["n"] < min_n: continue
        if not show_perf and t[0] == "performance_impact": continue
        if s[0] == "performance_impact" and t[0] == "performance_impact": continue
        if not show_other and "Other" in (s[1], t[1]): continue
        E.append((s, t, e["n"]))
    E.sort(key=lambda x: -x[2])          # greedy cycle removal, heaviest first
    adj, keep = {}, []
    def reach(a, b, seen):
        if a == b: return True
        if a in seen: return False
        seen.add(a)
        return any(reach(x, b, seen) for x in adj.get(a, []))
    for s, t, n in E:
        if reach(t, s, set()): continue
        adj.setdefault(s, []).append(t); keep.append((s, t, n))
    return keep


_HOVER = dict(bgcolor="white", bordercolor="#e5e7eb", align="left",
              font=dict(family="Arial", size=12.5, color="#1f2937"))


def _rgba(hexc, a):
    h = hexc.lstrip("#")
    return f"rgba({int(h[0:2],16)},{int(h[2:4],16)},{int(h[4:6],16)},{a:.2f})"


def _label_px(k):
    """Approximate label-chip height in pixels."""
    return (len(textwrap.wrap(k[1], 20)) or 1) * 15 + 12


def _label_h(k, node_n, h_px=SANKEY_H):
    """Approximate label-chip height as a fraction of the plot height."""
    return _label_px(k) / (h_px - 16)


def sankey_height(fault, min_n=DEFAULT_MIN):
    """Base height, grown only when a column's label chips would not fit."""
    d = FREQ.get(fault)
    if d is None: return SANKEY_H
    E = _filtered_edges(d, min_n, True, False)
    nodes = list(dict.fromkeys([k for a, b, _ in E for k in (a, b)]))
    sub = {k: 0 for k in nodes}
    for a, b, _ in E:
        if a[0] == b[0]: sub[b] = 1
    col = {}
    for k in nodes:
        c = _COL_BASE[k[0]] + (0 if k[0] in ("stressor", "performance_impact") else sub[k])
        col.setdefault(c, []).append(k)
    need = max([sum(_label_px(k) for k in ks) + 22 * (len(ks) - 1) for ks in col.values()] + [0])
    return int(max(SANKEY_H, need + 30))


def build_sankey(fault, min_n=DEFAULT_MIN, show_perf=True, show_other=False, highlight=None):
    """Sankey with fixed columns; node names drawn as coloured label chips (annotations)."""
    d = FREQ.get(fault)
    if d is None:
        return go.Figure(), [], SANKEY_H
    E = _filtered_edges(d, min_n, show_perf, show_other)
    h_px = sankey_height(fault, min_n)
    node_n = {(n["stage"], n["label"]): n["n"] for n in d["nodes"]}
    nodes, idx = [], {}
    def add(k):
        if k not in idx: idx[k] = len(nodes); nodes.append(k)
        return idx[k]
    src, tgt, val = [], [], []
    for a, b, n in E:
        src.append(add(a)); tgt.append(add(b)); val.append(n)

    vin = [0] * len(nodes); vout = [0] * len(nodes); sub = [0] * len(nodes)
    for a, b, v in zip(src, tgt, val):
        vout[a] += v; vin[b] += v
        if nodes[a][0] == nodes[b][0]: sub[b] = 1
    col = [_COL_BASE[k[0]] + (0 if k[0] in ("stressor", "performance_impact") else sub[i]) for i, k in enumerate(nodes)]
    used = sorted(set(col)); cx = {c: i for i, c in enumerate(used)}
    ncol = max(len(used) - 1, 1)
    X = [0.001 + 0.998 * cx[c] / ncol for c in col]
    cols = {}
    for i, c in enumerate(col): cols.setdefault(c, []).append(i)

    def place(h_px):
        """Column layout for a given chart height; returns (Y, fits)."""
        Y = [0.5] * len(nodes); fits = True
        for c in used:
            ids = list(cols[c])
            def bary(i):
                ws = [(Y[a], v) for a, b, v in zip(src, tgt, val) if b == i and col[a] < c]
                return sum(y * v for y, v in ws) / sum(v for _, v in ws) if ws else 9
            ids.sort(key=(lambda i: -max(vin[i], vout[i])) if c in (used[0], 5) else (lambda i: (bary(i), -max(vin[i], vout[i]))))
            v = [max(vin[i], vout[i]) for i in ids]; tot = sum(v) or 1
            gap = 0.035; span = 1 - gap * (len(ids) - 1); y = 0.01
            for i, vv in zip(ids, v):
                h = max(0.025, span * vv / tot) * 0.95
                Y[i] = min(0.99, y + h / 2); y += h + gap
            # keep label pills apart: centre distance >= half of both label heights + margin
            lh = [_label_h(nodes[i], node_n, h_px) for i in ids]
            for j in range(1, len(ids)):
                need = (lh[j - 1] + lh[j]) / 2 + 0.02
                if Y[ids[j]] - Y[ids[j - 1]] < need:
                    Y[ids[j]] = Y[ids[j - 1]] + need
            over = Y[ids[-1]] + lh[-1] / 2 - 0.995
            if over > 0:
                room = max(0.0, Y[ids[0]] - lh[0] / 2 - 0.005)
                for i in ids: Y[i] -= min(over, room)
                if over > room + 1e-6: fits = False
        return Y, fits

    # grow the chart until every column's pills fit (no label pushed below the chart)
    while True:
        Y, fits = place(h_px)
        if fits or h_px >= 1600: break
        h_px += 40

    hl = set(map(tuple, highlight)) if highlight else set()
    maxn = max(val + [1])
    colors = []
    for a, b, n in E:
        c = STAGE_COLOR.get(a[0], "#9ca3af")
        if hl:
            colors.append(_rgba(c, 0.6 if (a[1], b[1]) in hl else 0.05))
        else:
            colors.append(_rgba(c, 0.07 + 0.17 * n / maxn))

    fig = go.Figure(go.Sankey(
        arrangement="fixed", valueformat="d",
        node=dict(label=[""] * len(nodes), x=X, y=Y, pad=14, thickness=14, line=dict(width=0),
                  color=["#c4c7cf" if k[1] == "Other" else STAGE_COLOR[k[0]] for k in nodes],
                  customdata=[[f"node|||{k[0]}|||{k[1]}", k[1], node_n.get(k, 0)] for k in nodes],
                  hovertemplate="<b>%{customdata[1]}</b><br><span style='color:#6b7280'>%{customdata[2]} papers · click for details</span><extra></extra>",
                  hoverlabel=_HOVER),
        link=dict(source=src, target=tgt, value=val, color=colors,
                  customdata=[[f"link|||{a[0]}|||{a[1]}|||{b[0]}|||{b[1]}", f"{a[1]}  →  {b[1]}"] for a, b, _ in E],
                  hovertemplate="<b>%{customdata[1]}</b><br><span style='color:#6b7280'>%{value} papers · click for the list</span><extra></extra>",
                  hoverlabel=_HOVER),
    ))
    # label pills are HTML (Plotly annotations cannot have rounded corners); positions use the same
    # paper coordinates: plot area starts 8px from the top/left and is (width - 198px) wide.
    labels = []
    for i, k in enumerate(nodes):
        c = "#9ca3af" if k[1] == "Other" else STAGE_COLOR[k[0]]
        lines = textwrap.wrap(k[1], 20) or [k[1]]
        txt = []
        for j, ln in enumerate(lines):
            if j: txt.append(html.Br())
            txt.append(ln)
        txt.append(html.Span(f" {node_n.get(k, 0)}", className="freq-pill-n"))
        labels.append(html.Div(txt, id={"type": "freq-pill", "index": f"{k[0]}|||{k[1]}"}, n_clicks=0,
                               title="Click for details and source text",
                               className="freq-pill" + (" multi" if len(lines) > 1 else ""), style={
            "left": f"calc(8px + {X[i]:.4f} * (100% - 198px) + 12px)",
            "top": f"{8 + Y[i] * (h_px - 16):.1f}px", "background": c}))
    fig.update_layout(margin=dict(l=8, r=190, t=8, b=8), height=h_px, paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(size=13, family=_FONT, color=_INK), hoverlabel=dict(font=dict(family=_FONT)))
    return fig, labels, h_px


# ─────────────────────────────────────────────────────────────────────────────
# top-pathway bar chart
# ─────────────────────────────────────────────────────────────────────────────
def _short(c):
    return re.sub(r" \(.*?\)", "", c)


def _top_trunks(fault, k=30):
    d = FREQ.get(fault)
    if d is None: return []
    T = [t for t in d["top_trunks"] if len(t["path"]) >= 3 and not any(c == "Other" for _, c in t["path"])]
    return T[:k]


# ─────────────────────────────────────────────────────────────────────────────
# detail modal content
# ─────────────────────────────────────────────────────────────────────────────
def _pill(text, stage, solid=True, size=12, wrap=False):
    c = STAGE_COLOR.get(stage, "#9ca3af")
    return html.Span(text, style={
        "display": "inline-block", "borderRadius": "12px" if wrap else "999px", "padding": "2px 10px",
        "fontSize": f"{size}px", "fontWeight": 600, "lineHeight": "1.5",
        "whiteSpace": "normal" if wrap else "nowrap",
        "background": c if solid else f"{c}1a", "color": "white" if solid else c,
        "border": f"1px solid {c}" if not solid else "none"})


def _label(text):
    return html.Div(text, style={"fontSize": "11px", "fontWeight": 800, "letterSpacing": "1.2px",
                                 "color": "#374151", "textTransform": "uppercase", "margin": "18px 0 8px"})


def _quote_blocks(quotes, stage):
    """Raw sentences from the paper (with page / section) as small quote blocks."""
    out = []
    for q in quotes or []:
        where = " · ".join(x for x in [f"p. {q['p']}" if q.get("p") is not None else "", q.get("s") or ""] if x)
        out.append(html.Div([
            html.Span(f"\u201c{q['q']}\u201d", style={"fontStyle": "italic", "color": "#374151"}),
            html.Span(f"  {where}", style={"color": "#9ca3af", "fontSize": "11.5px"}) if where else None,
        ], style={"borderLeft": f"3px solid {STAGE_COLOR.get(stage, '#9ca3af')}", "background": "#f9fafb",
                  "borderRadius": "0 6px 6px 0", "padding": "5px 9px", "marginTop": "6px",
                  "fontSize": "13px", "lineHeight": "1.5"}))
    return out


def _paper_cards(fault, ids, describe, extra=None):
    """describe(eid) -> chips under the title; extra(eid) -> optional blocks below (e.g. raw quotes)."""
    d = FREQ.get(fault, {})
    cards = []
    for e in sorted(ids, key=lambda e: -(d.get("years", {}).get(e) or 0)):
        doi = d.get("dois", {}).get(e); y = d.get("years", {}).get(e)
        title = d.get("titles", {}).get(e, e)
        link = f"https://doi.org/{doi}" if doi and doi != "None" else None
        cards.append(html.Div([
            html.Div([
                html.A(title, href=link, target="_blank", className="freq-paper-title",
                       style={"color": _INK, "fontWeight": 600, "fontSize": "14px", "textDecoration": "none",
                              "lineHeight": "1.35"}) if link else html.Span(title, style={"fontWeight": 600}),
            ]),
            html.Div([html.Span(str(y) if y else "", style={
                          "fontSize": "11.5px", "fontWeight": 700, "color": _MUTED, "background": "#f3f4f6",
                          "borderRadius": "6px", "padding": "1px 7px", "marginRight": "8px"})] + describe(e),
                     style={"display": "flex", "flexWrap": "wrap", "alignItems": "center", "gap": "6px",
                            "marginTop": "6px"}),
            *(extra(e) if extra else []),
        ], className="freq-paper-card", style={
            "border": f"1px solid {_LINE}", "borderRadius": "10px", "padding": "10px 14px",
            "marginBottom": "8px", "background": "white"}))
    return html.Div(cards, style={"maxHeight": "52vh", "overflowY": "auto", "paddingRight": "4px"})


def _flow_list(es, key):
    if not es:
        return html.Div("—", style={"color": "#9ca3af"})
    m = max(e["n"] for e in es)
    rows = []
    for e in es:
        st, name = e[key]
        rows.append(html.Div(id={"type": "freq-nav", "index": f"{st}|||{name}"}, n_clicks=0,
                             className="freq-nav-row", title=f"Open {name}", children=[
            html.Div(_pill(name, st, size=11.5, wrap=True), style={"flex": "0 1 auto", "maxWidth": "70%",
                                                                  "minWidth": "0"}),
            html.Div(html.Div(style={"width": f"{100 * e['n'] / m:.0f}%", "height": "6px", "borderRadius": "3px",
                                     "background": STAGE_COLOR[st], "opacity": 0.35}),
                     style={"flex": "1 1 auto", "margin": "0 8px"}),
            html.Span(f"{e['n']}", style={"fontSize": "12.5px", "color": _MUTED, "fontWeight": 600,
                                          "minWidth": "22px", "textAlign": "right"}),
        ], style={"display": "flex", "alignItems": "center", "marginBottom": "4px"}))
    return html.Div(rows)


def _cloud_w(c, top):
    """0..1 weight of a term count relative to the most frequent term (sqrt scale)."""
    mx = max([n for _, n in top] + [1])
    if mx <= 1:
        return 0.0                       # all terms used once: keep them all small
    rel = ((c - 1) / (mx - 1)) ** 0.5    # position between the rarest and the most frequent term
    spread = min(1.0, (mx - 1) / 4)      # small max counts (2-4) get only part of the size range
    return rel * spread


def _cloud_size(c, top):
    return 12.5 + 17 * _cloud_w(c, top)


def _cloud_order(top):
    """Biggest terms in the middle, smaller ones alternating to both sides (cloud-like)."""
    left, right = [], []
    for i, tc in enumerate(top):
        (right if i % 2 == 0 else left).append(tc)
    return left[::-1] + right


def node_detail(fault, stage, name):
    d = FREQ.get(fault, {})
    node = next((n for n in d.get("nodes", []) if n["stage"] == stage and n["label"] == name), None)
    if node is None:
        return "", html.Div("No data.")
    terms = d.get("node_terms", {}).get(f"{stage}|{name}", {})
    quotes = d.get("node_quotes", {}).get(f"{stage}|{name}", {})
    cnt = {}
    for ts in terms.values():
        for t in ts: cnt[t] = cnt.get(t, 0) + 1
    top = sorted(cnt.items(), key=lambda x: -x[1])[:40]
    inc = sorted([e for e in d["edges"] if tuple(e["target"]) == (stage, name) and e["source"][1] != "Other"],
                 key=lambda e: -e["n"])[:8]
    out = sorted([e for e in d["edges"] if tuple(e["source"]) == (stage, name) and e["target"][1] != "Other"],
                 key=lambda e: -e["n"])[:8]
    title = html.Div([_pill(STAGE_NAME[stage], stage), html.Span(name, style={"fontWeight": 700, "margin": "0 8px"}),
                      html.Span(f"{node['n']} papers", style={"color": _MUTED, "fontWeight": 500})],
                     style={"display": "flex", "alignItems": "center", "flexWrap": "wrap"})
    voc = d.get("vocab", {}).get(f"{stage}|{name}")
    voc_block = []
    if voc:
        voc_block = [_label("Controlled vocabulary"),
                     html.Div([html.Span(voc["id"], style={"fontFamily": "monospace", "fontSize": "12px",
                                                           "background": "#f3f4f6", "borderRadius": "6px",
                                                           "padding": "1px 7px", "marginRight": "8px"}),
                               html.Span(voc["name"], style={"fontWeight": 600, "fontSize": "13.5px"}),
                               html.Span(f"  · {voc['group']}" if voc.get("group") else "",
                                         style={"color": _MUTED, "fontSize": "13px"})]),
                     html.Div(f"Includes: {voc['includes']}", style={"color": _MUTED, "fontSize": "12.5px",
                                                                     "marginTop": "4px"}) if voc.get("includes") else None]
    body = html.Div(voc_block + [
        html.Div([
            _label("How papers describe it"),
            dbc.RadioItems(id="freq-term-view", value="cloud", className="freq-seg freq-seg-sm",
                           inputClassName="btn-check", labelClassName="freq-seg-btn", labelCheckedClassName="active",
                           options=[{"label": "Word cloud", "value": "cloud"}, {"label": "List", "value": "list"}]),
        ], style={"display": "flex", "alignItems": "center", "justifyContent": "space-between", "gap": "10px"}),
        # word cloud: font size scales with how many papers use the term
        html.Div([html.Span(t, id={"type": "freq-term-c", "index": f"{stage}|||{name}|||{t}"}, n_clicks=0,
                            className="freq-cloud-word", title=f"{c} paper{'s' if c != 1 else ''} · click for the original text",
                            style={"fontSize": f"{_cloud_size(c, top):.1f}px", "display": "inline-block",
                                   "margin": "2px 7px", "padding": "1px 5px", "borderRadius": "6px",
                                   "cursor": "pointer", "lineHeight": "1.15",
                                   "color": STAGE_COLOR.get(stage, _INK),
                                   "opacity": f"{0.55 + 0.45 * _cloud_w(c, top):.2f}",
                                   "fontWeight": 700 if _cloud_w(c, top) > 0.45 else 500})
                  for t, c in _cloud_order(top)], id="freq-term-cloud", className="freq-cloud",
                 style={"display": "flex", "flexWrap": "wrap", "justifyContent": "center", "alignItems": "center",
                        "padding": "10px 8px 6px"}),
        html.Div([html.Span([t, html.Span(f" {c}", style={"color": "#9ca3af", "fontWeight": 700})],
                            id={"type": "freq-term", "index": f"{stage}|||{name}|||{t}"}, n_clicks=0,
                            className="freq-term-chip", title="Show the original text")
                  for t, c in top], id="freq-term-list", style={"display": "none"}),
        html.Div([html.Div([_label("Comes from"), _flow_list(inc, "source")], style={"flex": "1 1 280px"}),
                  html.Div([_label("Leads to"), _flow_list(out, "target")], style={"flex": "1 1 280px"})],
                 style={"display": "flex", "flexWrap": "wrap", "gap": "24px"}),

    ])
    return title, body


def link_detail(fault, s, t):
    """Connection view: how papers phrase the step (term pairs), then one compact card per paper with
    the extracted reason for the link; the raw sentences of both ends are folded away per paper."""
    d = FREQ.get(fault, {})
    e = next((e for e in d.get("edges", []) if tuple(e["source"]) == s and tuple(e["target"]) == t), None)
    if e is None:
        return "", html.Div("No data.")
    ts = d.get("node_terms", {}).get(f"{s[0]}|{s[1]}", {})
    tt = d.get("node_terms", {}).get(f"{t[0]}|{t[1]}", {})
    qs = d.get("node_quotes", {}).get(f"{s[0]}|{s[1]}", {})
    qt = d.get("node_quotes", {}).get(f"{t[0]}|{t[1]}", {})
    reasons = e.get("reasons", {})
    arrow = html.Span("\u2192", className="freq-conn-arrow")
    title = html.Div([_pill(s[1], s[0], size=13), html.Span("\u2192", style={"margin": "0 8px", "color": "#9ca3af"}),
                      _pill(t[1], t[0], size=13),
                      html.Span(f"{e['n']} papers", style={"color": _MUTED, "fontWeight": 500, "marginLeft": "10px"})],
                     style={"display": "flex", "alignItems": "center", "flexWrap": "wrap", "gap": "2px"})

    # 1) common reasons for this link (LLM-grouped child_reasoning), largest first
    themes = THEMES.get(f"{s[0]}|{s[1]} -> {t[0]}|{t[1]}", [])
    papers_set = set(e["papers"])
    themes = [{"label": th["label"], "ids": [x for x in th["ids"] if x in papers_set]} for th in themes]
    themes = [th for th in themes if th["ids"]]
    theme_of = {x: k for k, th in enumerate(themes) for x in th["ids"]}
    mx = max([len(th["ids"]) for th in themes] + [1])
    pair_rows = [html.Div([
        html.Div(str(k + 1) if th["label"] != "Other" else "\u2022", className="freq-theme-no"),
        html.Div(th["label"] if th["label"] != "Other" else "Other / unspecific reasons",
                 className="freq-theme-label" + (" other" if th["label"] == "Other" else "")),
        html.Div(html.Div(style={"width": f"{100 * len(th['ids']) / mx:.0f}%", "background": STAGE_COLOR.get(t[0])},
                          className="freq-conn-bar"), className="freq-conn-bar-wrap"),
        html.Span(str(len(th["ids"])), className="freq-conn-n"),
    ], className="freq-theme-row") for k, th in enumerate(themes)]
    if not pair_rows:
        pair_rows = [html.Div("Too few papers with a stated reason to group.",
                              style={"color": "#9ca3af", "fontSize": "13px", "padding": "6px 0"})]

    # 2) one compact card per paper
    yrs = d.get("years", {})
    cards = []
    for p in sorted(e["papers"], key=lambda x: (theme_of.get(x, 99), x not in reasons, -(yrs.get(x) or 0))):
        doi = d.get("dois", {}).get(p); y = yrs.get(p)
        ttl = d.get("titles", {}).get(p, p)
        head = html.A(ttl, href=f"https://doi.org/{doi}", target="_blank", className="freq-paper-title freq-conn-title") \
            if doi and doi != "None" else html.Span(ttl, className="freq-conn-title")
        src_q, tgt_q = (qs.get(p) or [])[:2], (qt.get(p) or [])[:2]
        nq = len(src_q) + len(tgt_q)
        evidence = html.Details([
            html.Summary(f"Original text ({nq})"),
            html.Div([
                html.Div([html.Div(s[1], className="freq-conn-col-h", style={"color": STAGE_COLOR.get(s[0])}),
                          *(_quote_blocks(src_q, s[0]) or [html.Div("\u2014", className="freq-conn-none")])],
                         className="freq-conn-col"),
                html.Div([html.Div(t[1], className="freq-conn-col-h", style={"color": STAGE_COLOR.get(t[0])}),
                          *(_quote_blocks(tgt_q, t[0]) or [html.Div("\u2014", className="freq-conn-none")])],
                         className="freq-conn-col"),
            ], className="freq-conn-cols"),
        ], className="freq-conn-details") if nq else None
        cards.append(html.Div([
            html.Div([html.Span(str(theme_of[p] + 1), className="freq-theme-badge",
                                title=themes[theme_of[p]]["label"]) if p in theme_of and themes[theme_of[p]]["label"] != "Other" else None,
                      head, html.Span(str(y) if y else "", className="freq-conn-year")], className="freq-conn-head"),
            html.Div([*[_pill(x, s[0], solid=False, size=11) for x in ts.get(p, [])[:2]], arrow,
                      *[_pill(x, t[0], solid=False, size=11) for x in tt.get(p, [])[:2]]], className="freq-conn-terms"),
            html.Div(reasons[p], className="freq-conn-reason") if p in reasons else None,
            evidence,
        ], className="freq-conn-card"))

    body = html.Div([
        _label("Common reasons for this link"),
        html.Div(pair_rows, className="freq-conn-pairs"),
        _label(f"Papers \u00b7 {e['n']} \u00b7 grouped by reason"),
        html.Div(cards, className="freq-conn-list"),
    ])
    return title, body


def create_freq_modal():
    return dbc.Modal([
        dbc.ModalHeader(html.Div([
            html.P("PATHWAY DETAIL", style={"fontSize": "11px", "fontWeight": "700", "letterSpacing": "1.5px",
                                            "color": "#9ca3af", "marginBottom": "6px"}),
            html.Div(id="freq-modal-title", style={"fontSize": "16px", "color": _INK}),
        ], style={"width": "100%"}), close_button=True, style={"borderBottom": f"1px solid {_LINE}"}),
        dbc.ModalBody(id="freq-modal-body", style={"paddingTop": "4px", "background": "#fafafa"}),
        # floating panel with the original text for one "how papers describe it" term
        html.Div([
            html.Div([html.Div(id="freq-term-title", className="freq-term-pop-title"),
                      html.Button("\u2715", id="freq-term-close", n_clicks=0, className="freq-term-pop-x",
                                  title="Close")], className="freq-term-pop-head"),
            html.Div(id="freq-term-body", className="freq-term-pop-body"),
        ], id="freq-term-pop", className="freq-term-pop", style={"display": "none"}),
    ], id="freq-modal", is_open=False, size="lg", scrollable=True, centered=True)


def term_detail(fault, stage, name, term):
    """Papers that call this node `term`, with their original sentences."""
    d = FREQ.get(fault, {})
    terms = d.get("node_terms", {}).get(f"{stage}|{name}", {})
    quotes = d.get("node_quotes", {}).get(f"{stage}|{name}", {})
    eids = [e for e, ts in terms.items() if term in ts]
    title = [html.Span("\u201c" + term + "\u201d", style={"fontWeight": 700}),
             html.Span(f"  {len(eids)} paper{'s' if len(eids) != 1 else ''}", style={"color": _MUTED})]
    items = []
    for e in sorted(eids, key=lambda e: -(d.get("years", {}).get(e) or 0)):
        doi = d.get("dois", {}).get(e); y = d.get("years", {}).get(e)
        t = d.get("titles", {}).get(e, e)
        head = html.A(t, href=f"https://doi.org/{doi}", target="_blank", className="freq-paper-title",
                      style={"color": _INK, "fontWeight": 600, "textDecoration": "none"}) if doi and doi != "None" else t
        qb = _quote_blocks(quotes.get(e), stage) or [html.Div("No source sentence recorded.",
                                                              style={"color": "#9ca3af", "fontStyle": "italic",
                                                                     "fontSize": "12.5px", "marginTop": "4px"})]
        items.append(html.Div([html.Div([head, html.Span(f"  {y}" if y else "", style={"color": _MUTED,
                                                                                        "fontSize": "12px"})],
                                        style={"fontSize": "13.5px", "lineHeight": "1.35"}), *qb],
                              style={"padding": "8px 0", "borderBottom": f"1px solid {_LINE}"}))
    return title, items


def path_detail(fault, t):
    terms = FREQ[fault].get("node_terms", {})
    title = html.Div(_path_pills(t["path"], size=12.5) +
                     [html.Span(f"{t['n']} papers", style={"color": _MUTED, "fontWeight": 500, "marginLeft": "10px"})],
                     style={"display": "flex", "alignItems": "center", "flexWrap": "wrap", "gap": "4px"})
    def describe(e):
        out = []
        for j, (st, c) in enumerate(t["path"]):
            if j: out.append(html.Span("→", style={"color": "#9ca3af"}))
            out += [_pill(x, st, solid=False, size=11.5) for x in terms.get(f"{st}|{c}", {}).get(e, [])[:2]]
        return out
    return title, html.Div([_label(f"Source papers · {t['n']}"), _paper_cards(fault, t["papers"], describe)])


# ─────────────────────────────────────────────────────────────────────────────
# top-pathway ranking (HTML rows: pill chain + bar)
# ─────────────────────────────────────────────────────────────────────────────
def _path_pills(path, size=12):
    out = []
    for j, (st, c) in enumerate(path):
        if j: out.append(html.Span("→", style={"color": "#9ca3af", "fontWeight": 700, "margin": "0 2px"}))
        out.append(_pill(_short(c), st, size=size))
    return out


def build_paths_list(fault, k=30):
    T = _top_trunks(fault, k)
    if not T:
        return html.Div("No pathway data.", style={"color": _MUTED})
    m = max(t["n"] for t in T)
    rows = []
    for i, t in enumerate(T):
        rows.append(html.Div([
            html.Div(f"{i + 1}", className="freq-rank"),
            html.Div(_path_pills(t["path"]), className="freq-path-pills"),
            html.Div([
                html.Div(className="freq-bar", style={"width": f"{max(4, 100 * t['n'] / m):.1f}%"}),
                html.Span(f"{t['n']}", className="freq-bar-n"),
            ], className="freq-bar-wrap"),
        ], id={"type": "freq-path-row", "index": i}, n_clicks=0, className="freq-path-row",
           title="Click for source papers"))
    head = html.Div([html.Div("#", className="freq-rank"),
                     html.Div("Pathway (stressor → mechanism → failure)", className="freq-path-pills"),
                     html.Div("Papers", className="freq-bar-wrap")], className="freq-path-head")
    return html.Div([head, html.Div(rows, className="freq-rows")])


# ─────────────────────────────────────────────────────────────────────────────
# layout
# ─────────────────────────────────────────────────────────────────────────────
_CARD = {"border": f"1px solid {_LINE}", "borderRadius": "10px", "padding": "10px 12px", "background": "#fafafa"}


def _legend():
    """Overlay legend (top-left of the Sankey)."""
    def pill(st):
        return html.Div([html.Div(style={"width": "22px", "height": "12px", "background": STAGE_COLOR[st],
                                         "borderRadius": "999px", "marginRight": "6px"}),
                         html.Span(STAGE_NAME[st], style={"color": _MUTED, "fontSize": "13px"})],
                        style={"display": "flex", "alignItems": "center"})
    def line(w, txt):
        return html.Div([html.Div(style={"width": "26px", "height": f"{w}px", "background": "#9ca3af",
                                         "opacity": 0.5, "borderRadius": "3px", "marginRight": "8px"}),
                         html.Span(txt, style={"color": _MUTED, "fontSize": "12.5px"})],
                        style={"display": "flex", "alignItems": "center"})
    sep = html.Div(style={"width": "1px", "alignSelf": "stretch", "background": _LINE, "margin": "0 6px"})
    return html.Div([
        html.Span("Legend", style={"color": "#4b5563", "fontWeight": 700, "fontSize": "13px", "marginRight": "6px"}),
        *[pill(st) for st in STAGE_COLOR], sep,
        line(2, "few papers"), line(9, "many papers"), sep,
        html.Span("hover a band for its count", style={"color": "#9ca3af", "fontSize": "12px"}),
    ], style={"position": "absolute", "left": "12px", "top": "12px", "display": "flex", "flexWrap": "wrap",
              "alignItems": "center", "gap": "10px", "background": "rgba(255,255,255,0.75)",
              "padding": "8px 12px", "border": f"1px solid {_LINE}", "backdropFilter": "blur(6px)",
              "borderRadius": "10px", "boxShadow": "0 2px 8px rgba(0,0,0,0.08)", "zIndex": 10})


def create_freq_section():
    """Panel nested under the fault buttons: header (title + view controls) and body (Sankey / ranking)."""
    return html.Div([
        dcc.Store(id="freq-fault", data="PID"),
        create_freq_modal(),
        html.Div([
            html.Div([
                html.Div(id="freq-title", className="freq-title"),
                html.Div(id="freq-subtitle", className="freq-subtitle"),
            ], className="freq-head-text"),
            html.Div([
                html.Div(id="freq-controls", children=[
                    html.Span("Min papers per link", className="freq-ctrl-label"),
                    dbc.RadioItems(
                        id="freq-min", value=DEFAULT_MIN, className="freq-seg freq-seg-sm",
                        inputClassName="btn-check", labelClassName="freq-seg-btn", labelCheckedClassName="active",
                        options=[{"label": f"≥{v}", "value": v} for v in (1, 3, 5, 10)]),
                ], className="freq-controls"),
                dbc.RadioItems(
                    id="freq-view", value="sankey", className="freq-seg",
                    inputClassName="btn-check", labelClassName="freq-seg-btn", labelCheckedClassName="active",
                    options=[{"label": "Pathway flow", "value": "sankey"},
                             {"label": "Top pathways", "value": "bar"}]),
            ], className="freq-head-ctrls"),
        ], className="freq-panel-head"),
        html.Div([
            html.Div(id="freq-sankey-box", children=[
                html.Div([
                    dcc.Graph(id="freq-graph", config={"displayModeBar": False}, style={"height": f"{SANKEY_H}px"}),
                    html.Div(id="freq-pills", className="freq-pills"),
                ], style={"position": "relative"}),
                _legend(),
            ], className="freq-sankey-box"),
            html.Div(id="freq-bar-box", className="freq-bar-box", style={"display": "none"}),
        ], className="freq-panel-body"),
    ], className="freq-panel")


# ─────────────────────────────────────────────────────────────────────────────
# callbacks
# ─────────────────────────────────────────────────────────────────────────────
def _selected_fault(ctx):
    t = ctx.triggered_id if ctx and ctx.triggered else None
    if isinstance(t, dict) and t.get("type") == "fault-btn":
        return t["index"]
    return None


def register_freq_callbacks(app):

    @app.callback(
        Output("freq-fault", "data"), Output("freq-min", "value"),
        Input({"type": "fault-btn", "index": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def _state(_clicks):
        f = _selected_fault(dash.callback_context)
        return (f, FAULT_MIN.get(f, DEFAULT_MIN)) if f else (dash.no_update, dash.no_update)

    @app.callback(
        Output("freq-graph", "figure"), Output("freq-bar-box", "children"),
        Output("freq-title", "children"), Output("freq-subtitle", "children"),
        Output("freq-sankey-box", "style"), Output("freq-bar-box", "style"), Output("freq-controls", "style"),
        Output("freq-graph", "style"), Output("freq-pills", "children"),
        Input("freq-fault", "data"), Input("freq-min", "value"), Input("freq-view", "value"),
    )
    def _figs(fault, min_n, view):
        d = FREQ.get(fault)
        show, hide = {}, {"display": "none"}
        title = f"{fault} degradation pathways"
        if d is None:
            msg = html.Div(f"Pathway data for '{fault}' is coming soon.",
                           style={"color": "#9ca3af", "fontStyle": "italic", "padding": "80px", "textAlign": "center"})
            return go.Figure(), msg, title, "", hide, show, hide, dash.no_update, []
        sub = [html.B(f"{d['n_used']}"), " papers from the reviewed literature · ",
               "line width = number of papers" if view != "bar" else "most frequently reported chains"]
        if view == "bar":
            return dash.no_update, build_paths_list(fault), title, sub, hide, show, hide, dash.no_update, dash.no_update
        fig, pills, h_px = build_sankey(fault, min_n or 1, show_perf=True, show_other=False)
        return (fig, dash.no_update, title, sub, show, hide, show, {"height": f"{h_px}px"}, pills)

    @app.callback(
        Output("freq-modal", "is_open"), Output("freq-modal-title", "children"), Output("freq-modal-body", "children"),
        Input("freq-graph", "clickData"),
        Input({"type": "freq-path-row", "index": ALL}, "n_clicks"),
        Input({"type": "freq-pill", "index": ALL}, "n_clicks"),
        Input({"type": "freq-nav", "index": ALL}, "n_clicks"),
        State("freq-fault", "data"), State("freq-min", "value"),
        prevent_initial_call=True,
    )
    def _modal(click, row_clicks, pill_clicks, nav_clicks, fault, min_n):
        ctx = dash.callback_context
        nothing = (dash.no_update, dash.no_update, dash.no_update)
        if FREQ.get(fault) is None or not ctx.triggered:
            return nothing
        trig = ctx.triggered_id
        if isinstance(trig, dict) and trig.get("type") in ("freq-pill", "freq-nav"):
            if not ctx.triggered[0]["value"]:
                return nothing                      # re-rendered with n_clicks=0
            stage, name = trig["index"].split("|||", 1)
            title, body = node_detail(fault, stage, name)
            return True, title, body
        if isinstance(trig, dict) and trig.get("type") == "freq-path-row":
            if not ctx.triggered[0]["value"]:
                return nothing                      # rows re-rendered with n_clicks=0
            T = _top_trunks(fault)
            if trig["index"] >= len(T): return nothing
            title, body = path_detail(fault, T[trig["index"]])
            return True, title, body
        if not click or not click.get("points"):
            return nothing
        E = _filtered_edges(FREQ[fault], min_n or 1, True, False)
        nodes = []
        for a, b, _ in E:
            for k in (a, b):
                if k not in nodes: nodes.append(k)
        pt = click["points"][0]
        i = pt.get("index", pt.get("pointNumber"))
        if i is None:
            return nothing
        if "originalLayer" in pt or "dx" in pt:          # node click
            if i >= len(nodes): return nothing
            title, body = node_detail(fault, *nodes[i])
        else:                                            # link click (index = link number)
            if i >= len(E): return nothing
            a, b, _ = E[i]
            title, body = link_detail(fault, a, b)
        return True, title, body

    @app.callback(
        Output("freq-term-pop", "style"), Output("freq-term-title", "children"), Output("freq-term-body", "children"),
        Input({"type": "freq-term", "index": ALL}, "n_clicks"),
        Input({"type": "freq-term-c", "index": ALL}, "n_clicks"),
        Input("freq-term-close", "n_clicks"),
        Input("freq-modal-title", "children"),
        State("freq-fault", "data"),
        prevent_initial_call=True,
    )
    def _term_pop(term_clicks, cloud_clicks, _close, _title, fault):
        ctx = dash.callback_context
        hide = ({"display": "none"}, dash.no_update, dash.no_update)
        trig = ctx.triggered_id
        if isinstance(trig, dict) and trig.get("type") in ("freq-term", "freq-term-c"):
            if not ctx.triggered[0]["value"]:
                return hide
            stage, name, term = trig["index"].split("|||", 2)
            title, items = term_detail(fault, stage, name, term)
            return {"display": "flex"}, title, items
        return hide                                 # close button, or the modal moved to another node

    @app.callback(
        Output("freq-term-cloud", "style"), Output("freq-term-list", "style"),
        Input("freq-term-view", "value"),
        prevent_initial_call=True,
    )
    def _term_view(view):
        cloud = {"display": "flex", "flexWrap": "wrap", "justifyContent": "center", "alignItems": "center",
                 "padding": "10px 8px 6px"}
        return ({"display": "none"}, {}) if view == "list" else (cloud, {"display": "none"})
