"""Rotatable 3D exploded PV module (.glb) generated on the fly, highlighting ANY set of components.

Pure numpy + struct glTF 2.0 binary writer (no extra dependency). One mesh / material per layer;
unaffected layers keep natural materials (silver frame, clear glass, navy cells with busbars,
white backsheet); affected layers glow blue. Layer labels are rendered as an aligned HTML list
next to the viewer (see pv_pathway_callbacks), not as 3D hotspots.
Results are cached per highlighted-layer combination (at most 2^7 variants).
"""
import base64, json, struct
from functools import lru_cache
import numpy as np

from page_supporting_files.pv_pathway_module_svg import affected_layers, LAYERS

W, D = 1.0, 0.6            # module footprint (x, z), metres
GAP = 0.15                 # explode spacing between layers
LAYER_Y = {k: (len(LAYERS) - 1 - i) * GAP for i, (k, _, _) in enumerate(LAYERS)}

HL = (0.12, 0.42, 1.00, 1.0)          # affected layer: bright blue (emissive glow)
HL_EMISSIVE = [0.03, 0.14, 0.45]
# cells are navy by nature, so their highlight is a deeper, saturated blue to stand out from the other layers
HL_CELLS, HL_CELLS_EMISSIVE = (0.00, 0.04, 0.42, 1.0), [0.0, 0.0, 0.06]
NATURAL = {                            # (r, g, b, alpha, metallic, roughness) for unaffected layers
    "frame": (0.55, 0.58, 0.62, 1.00, 0.85, 0.32),
    "glass": (0.72, 0.83, 0.90, 0.70, 0.0, 0.08),   # very faint blue-grey, so it is not confused with the blue highlight
    "enc_front": (0.46, 0.48, 0.53, 0.55, 0.0, 0.6),   # encapsulant: mid grey
    "cells": (0.09, 0.16, 0.40, 1.00, 0.2, 0.35),   # dark navy; the highlight is a much brighter blue
    "enc_rear": (0.46, 0.48, 0.53, 0.55, 0.0, 0.6),
    "backsheet": (0.32, 0.34, 0.38, 1.00, 0.0, 0.7),   # backsheet: darker grey
    "jbox": (0.16, 0.17, 0.20, 1.00, 0.1, 0.5),
}
BUSBAR = (0.86, 0.87, 0.90, 1.0)


JBOX_X, JBOX_Z, JBOX_W, JBOX_D = 0.0, D / 2 - 0.08, 0.14, 0.09   # centred on the front long edge


# Layer thickness: real values (mm) for a standard glass/backsheet module, mapped to scene units with
# t = 0.004 + 0.0055 * mm so the thin films stay visible while the ordering/ratios are preserved.
REAL_MM = {"glass": 3.2, "encapsulant": 0.45, "cells": 0.18, "backsheet": 0.30}
T = {k: 0.004 + 0.0055 * v for k, v in REAL_MM.items()}
FRAME_H = 0.05          # ~35 mm frame profile (drawn at frame scale)
JBOX_H = 0.032          # ~20 mm junction box


def _box(cx, cy, cz, sx, sy, sz):
    x0, x1 = cx - sx / 2, cx + sx / 2
    y0, y1 = cy - sy / 2, cy + sy / 2
    z0, z1 = cz - sz / 2, cz + sz / 2
    faces = [  # (normal, 4 corners CCW seen from outside)
        ((0, 1, 0), [(x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0)]),
        ((0, -1, 0), [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)]),
        ((1, 0, 0), [(x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1)]),
        ((-1, 0, 0), [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)]),
        ((0, 0, 1), [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]),
        ((0, 0, -1), [(x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)]),
    ]
    P, N, I = [], [], []
    for n, quad in faces:
        b = len(P)
        P += quad; N += [n] * 4
        I += [b, b + 1, b + 2, b, b + 2, b + 3]
    return P, N, I


def _layer_boxes(key):
    y = LAYER_Y[key]
    if key == "frame":
        t, h = 0.03, FRAME_H
        return [(0, y, D / 2 + t / 2, W + 2 * t, h, t), (0, y, -D / 2 - t / 2, W + 2 * t, h, t),
                (W / 2 + t / 2, y, 0, t, h, D), (-W / 2 - t / 2, y, 0, t, h, D)]
    if key == "glass":
        return [(0, y, 0, W, T["glass"], D)]
    if key in ("enc_front", "enc_rear"):
        return [(0, y, 0, W * 0.98, T["encapsulant"], D * 0.98)]
    if key == "backsheet":
        return [(0, y, 0, W, T["backsheet"], D)]
    if key == "cells":
        nx, nz, g = 6, 4, 0.012
        cw, cd = (W * 0.96 - g * (nx - 1)) / nx, (D * 0.94 - g * (nz - 1)) / nz
        out = []
        for i in range(nx):
            for j in range(nz):
                cx = -W * 0.48 + cw / 2 + i * (cw + g)
                cz = -D * 0.47 + cd / 2 + j * (cd + g)
                out.append((cx, y, cz, cw, T["cells"], cd))
        return out
    if key == "jbox":
        # rear-mounted box, exploded one step below the backsheet, centred along the front long edge
        return [(JBOX_X, LAYER_Y["jbox"] - 0.01, JBOX_Z, JBOX_W, JBOX_H, JBOX_D)]
    return []


def _material(key, on):
    if key == "busbar":
        r, g, b, a = BUSBAR
        return {"name": key, "pbrMetallicRoughness": {"baseColorFactor": [r, g, b, a], "metallicFactor": 0.9,
                "roughnessFactor": 0.3}}
    if key in on:
        (r, g, b, a), em = (HL_CELLS, HL_CELLS_EMISSIVE) if key == "cells" else (HL, HL_EMISSIVE)
        return {"name": key, "pbrMetallicRoughness": {"baseColorFactor": [r, g, b, a], "metallicFactor": 0.0,
                "roughnessFactor": 0.4}, "emissiveFactor": em, "doubleSided": True}
    r, g, b, a, met, rough = NATURAL[key]
    m = {"name": key, "pbrMetallicRoughness": {"baseColorFactor": [r, g, b, a], "metallicFactor": met,
         "roughnessFactor": rough}, "doubleSided": True}
    if a < 1: m["alphaMode"] = "BLEND"
    return m


def _busbars():
    y = LAYER_Y["cells"] + T["cells"] / 2 + 0.0006
    out = []
    for (cx, cy, cz, cw, ch, cd) in _layer_boxes("cells"):
        for f in (-0.25, 0.25):
            out.append((cx + f * cw, y, cz, 0.006, 0.001, cd * 0.96))
    return out


def _glb(on):
    gltf = {"asset": {"version": "2.0", "generator": "pvtools module_glb"}, "scene": 0,
            "scenes": [{"nodes": []}], "nodes": [], "meshes": [], "materials": [],
            "accessors": [], "bufferViews": [], "buffers": []}
    blob = bytearray()

    def add_view(data, target):
        while len(blob) % 4: blob.append(0)
        off = len(blob); blob.extend(data)
        gltf["bufferViews"].append({"buffer": 0, "byteOffset": off, "byteLength": len(data), "target": target})
        return len(gltf["bufferViews"]) - 1

    items = [(k, _layer_boxes(k)) for k, _, _ in LAYERS]
    if "cells" not in on:
        items.append(("busbar", _busbars()))
    for key, boxes in items:
        P, N, I = [], [], []
        for b in boxes:
            p, n, i = _box(*b); base = len(P)
            P += p; N += n; I += [x + base for x in i]
        P = np.asarray(P, np.float32); N = np.asarray(N, np.float32); I = np.asarray(I, np.uint32)
        vp = add_view(P.tobytes(), 34962); vn = add_view(N.tobytes(), 34962); vi = add_view(I.tobytes(), 34963)
        a0 = len(gltf["accessors"])
        gltf["accessors"] += [
            {"bufferView": vp, "componentType": 5126, "count": len(P), "type": "VEC3",
             "min": P.min(0).tolist(), "max": P.max(0).tolist()},
            {"bufferView": vn, "componentType": 5126, "count": len(N), "type": "VEC3"},
            {"bufferView": vi, "componentType": 5125, "count": len(I), "type": "SCALAR"},
        ]
        gltf["materials"].append(_material(key, on))
        gltf["meshes"].append({"name": key, "primitives": [{"attributes": {"POSITION": a0, "NORMAL": a0 + 1},
                                                              "indices": a0 + 2, "material": len(gltf["materials"]) - 1}]})
        gltf["nodes"].append({"name": key, "mesh": len(gltf["meshes"]) - 1})
        gltf["scenes"][0]["nodes"].append(len(gltf["nodes"]) - 1)

    while len(blob) % 4: blob.append(0)
    gltf["buffers"].append({"byteLength": len(blob)})
    js = json.dumps(gltf, separators=(",", ":")).encode()
    while len(js) % 4: js += b" "
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob))
    out += struct.pack("<II", len(js), 0x4E4F534A) + js
    out += struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
    return out


@lru_cache(maxsize=256)
def _glb_uri(on_key):
    return "data:model/gltf-binary;base64," + base64.b64encode(_glb(set(on_key))).decode()


def module_glb(components):
    """Return (src data-URI, hotspots, extra component names).

    Every label is a model-viewer hotspot anchored at the SAME (x, z) — the left-front corner of
    the module — at its layer's height, so labels stay attached to their layers while rotating and
    line up in one column in the default (near-orthographic) view.
    """
    on, extra = affected_layers(components)
    def anchor(k):
        if k == "jbox":
            return f"{-W / 2:.3f}m {LAYER_Y['jbox'] - 0.01:.3f}m {D / 2:.3f}m"   # same column as the others
        return f"{-W / 2:.3f}m {LAYER_Y[k]:.3f}m {D / 2:.3f}m"
    hotspots = [{"slot": f"hotspot-{k}", "position": anchor(k),
                 "normal": "0m 1m 0m", "text": lab, "children_classname": "mv-hs" + (" on" if k in on else "")}
                for k, lab, _ in LAYERS]
    return _glb_uri(tuple(sorted(on))), hotspots, extra
