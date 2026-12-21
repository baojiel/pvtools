"""Exploded PV-module diagram (inline SVG) that highlights ANY set of affected components.

Replaces the per-component .glb models, which could only highlight one component
(papers with 2+ components fell back to a generic model).
"""
import base64

# layer key, label, raw component names that map to it
LAYERS = [
    ("frame",       "Frame",            {"frame"}),
    ("glass",       "Glass",            {"glass", "front sheet", "front glass"}),
    ("enc_front",   "Encapsulant",      {"encapsulant"}),
    ("cells",       "Cells / contacts", {"cell", "cells", "metallization", "interconnect", "ito", "tco", "perovskite cell",
                                         "htl", "pedot:pss", "electrolyte"}),
    ("enc_rear",    "Encapsulant",      {"encapsulant"}),
    ("backsheet",   "Backsheet",        {"backsheet"}),
    ("jbox",        "J-box / diode",    {"junction box", "bypass diode", "jbox", "diode"}),
]

HL_FILL, HL_STROKE, HL_TEXT = "#3b82f6", "#1d4ed8", "#0b3a8a"
BASE_FILL, BASE_STROKE, BASE_TEXT = "#e5e7eb", "#c4c8d0", "#9ca3af"


def _norm(c):
    c = str(c).lower().strip()
    if c.startswith("other:"):
        return "other"
    if any(k in c for k in ("pedot", "transport layer", "htl", "etl", "tco", "ito", "azo", "iwo", "buffer")):
        return "cell"
    return c


def affected_layers(components):
    comps = {_norm(c) for c in (components if components is not None else [])}
    on = {key for key, _, members in LAYERS if comps & members}
    extra = sorted(c for c in comps if not any(c in m for _, _, m in LAYERS) and c != "other")
    return on, extra


def module_svg(components, width=190):
    on, extra = affected_layers(components)
    W, H = 215, 128
    x0, w, dx, dy, gap, top = 100, 78, 30, 12, 15, 6
    parts, labels = [], []
    # draw bottom layer first so upper layers overlap
    order = [k for k, *_ in LAYERS]
    ys = {k: top + i * gap for i, k in enumerate(order)}
    for key, label, _ in reversed(LAYERS):
        y = ys[key]; hl = key in on
        fill, stroke = (HL_FILL, HL_STROKE) if hl else (BASE_FILL, BASE_STROKE)
        op = 0.92 if hl else 0.55
        if key == "frame":
            # frame drawn as a ring around the glass footprint, slightly above it
            pts = f"{x0-3},{y+dy+3} {x0+w+3},{y+dy+3} {x0+w+dx+3},{y-1} {x0+dx-3},{y-1}"
            inner = f"{x0+5},{y+dy-1} {x0+w-3},{y+dy-1} {x0+w+dx-6},{y+2} {x0+dx+4},{y+2}"
            parts.append(f'<polygon points="{pts}" fill="none" stroke="{HL_STROKE if hl else "#6b7280"}" '
                         f'stroke-width="{3.2 if hl else 2.4}" stroke-linejoin="round" opacity="{1 if hl else .7}"/>')
        elif key == "jbox":
            bx, by = x0 + 40, y + 2
            parts.append(f'<rect x="{bx}" y="{by}" width="26" height="10" rx="2" fill="{fill}" '
                         f'stroke="{stroke}" stroke-width="1" opacity="{op}"/>')
        else:
            pts = f"{x0},{y+dy} {x0+w},{y+dy} {x0+w+dx},{y} {x0+dx},{y}"
            parts.append(f'<polygon points="{x0},{y+dy} {x0+w},{y+dy} {x0+w},{y+dy+2.5} {x0},{y+dy+2.5}" '
                         f'fill="{stroke}" opacity="{op}"/>')
            parts.append(f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="0.8" '
                         f'stroke-linejoin="round" opacity="{op}"/>')
            if key == "cells":   # cell grid
                for i in range(1, 6):
                    t = i / 6
                    parts.append(f'<line x1="{x0+w*t}" y1="{y+dy}" x2="{x0+dx+w*t}" y2="{y}" '
                                 f'stroke="white" stroke-width="0.6" opacity="0.8"/>')
                for j in (1, 2):
                    t = j / 3
                    parts.append(f'<line x1="{x0+dx*(1-t)}" y1="{y+dy*t}" x2="{x0+w+dx*(1-t)}" y2="{y+dy*t}" '
                                 f'stroke="white" stroke-width="0.6" opacity="0.8"/>')
        # label + leader line
        ly = y + dy * 0.6 + (2 if key == "jbox" else 0)
        tx = x0 - 22
        col = HL_TEXT if hl else BASE_TEXT
        labels.append(f'<line x1="{tx+2}" y1="{ly}" x2="{x0+(40 if key=="jbox" else 6)}" y2="{ly}" '
                      f'stroke="{col}" stroke-width="0.6" opacity="{.9 if hl else .6}"/>')
        labels.append(f'<text x="{tx}" y="{ly+3}" text-anchor="end" font-family="Arial" font-size="9.5" '
                      f'font-weight="{700 if hl else 400}" fill="{col}">{label}</text>')
    if extra:
        txt = "+ " + ", ".join(extra)[:40]
        labels.append(f'<text x="{W-4}" y="{H-3}" text-anchor="end" font-family="Arial" font-size="9" '
                      f'font-weight="700" fill="{HL_TEXT}">{txt}</text>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{width}" '
           f'height="{width * H / W:.0f}">' + "".join(parts) + "".join(labels) + "</svg>")
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
