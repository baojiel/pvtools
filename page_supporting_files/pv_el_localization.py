"""EL defect-localization demo for the PV image page (pages/pv_image.py).

The user drags (or taps) one of three example EL cells into a drop box, picks a
Claude model and runs it. The model traces every crack (polyline) and dark /
inactive area (polygon) in pixel coordinates; we draw its marks next to the
pixel-level ground-truth mask and score them with the same metrics as the blind
localization test (LLM test/llm_localization_2026-12-10/el_clean_round):

  * polylines drawn 4 px wide, polygons filled, marks with confidence >= 0.5
  * tolerant F1 at 1 % / 2 % of image width (4 / 9 px)
  * crack recall per connected ground-truth component (4 px tolerance)
  * pixel IoU and defect-area fraction

Example images: SolarCells (monocrystalline, 448 x 448) C20, C25 (crack) and
C30 (dark area), stored in assets/el_loc/ as <id>.png (shown), <id>_ruler.jpg
(sent to the model: 448 px image upscaled with a red pixel ruler) and
<id>_mask.png (ground truth).
"""
import base64
import io
import json
import os

import dash
import dash_bootstrap_components as dbc
import numpy as np
from dash import dcc, html, Input, Output, State, ctx
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from page_supporting_files.llm_job_progress import progress_panel, register_job_ui

ASSET_DIR = os.path.join('assets', 'el_loc')
IMG_SIZE = 448

LOC_EXAMPLES = {
    'C20': {'name': 'EL cell · branching cracks', 'cls': 'crack'},
    'C25': {'name': 'EL cell · crossing cracks', 'cls': 'crack'},
    'C30': {'name': 'EL cell · dark area', 'cls': 'dark_area'},
}
LOC_THUMB_IDS = {qid: f'loc-ex-{qid}' for qid in LOC_EXAMPLES}

LOC_MODELS = [
    {'label': 'Claude Opus 5.5', 'value': 'anthropic/claude-opus-5.5'},
    {'label': 'Gemini 4 Hydrogen', 'value': 'google/gemini-4-hydrogen'},
    {'label': 'GPT-6.1 Terra', 'value': 'openai/gpt-6.1-terra'},
]
LOC_MODEL_NAMES = {m['value']: m['label'] for m in LOC_MODELS}

# Same prompt as the blind test (version A, images with the pixel ruler)
LOC_PROMPT = """You are a PV electroluminescence (EL) expert. Each image is a monocrystalline EL cell image, originally 448x448 px,
shown upscaled with a red pixel ruler in a white margin. Ruler labels are ORIGINAL-image pixels (minor ticks every
16 px, labels every 32 px). Give all coordinates in the original 448x448 pixel frame, read off the ruler.

Mark every crack and every dark / inactive area:
- crack -> "polyline" along its centre line (ordered points; one polyline per branch);
- dark / inactive area -> "polygon" around its outline.
Do not mark busbars, finger interruptions (short thin vertical/horizontal marks), wafer edges or
uniform brightness variation.
Give each mark a type (crack | dark_area) and a confidence 0-1.
Output per image: {"defects": [{"geometry": "polyline"|"polygon", "type": "...", "points": [[x, y], ...], "confidence": c}]}

Return only the JSON."""

CONF_THRESHOLD = 0.5
GT_RGB = np.array([0xF5, 0xB7, 0x00]) / 255   # gold #F5B700: ground truth
PRED_RGB = np.array([0x00, 0x70, 0xC0]) / 255   # brand blue #0070C0: model

# Blind-test means (20 cells per class), shown as a reference under the scores
REFERENCE_NOTE = {
    'crack': 'Blind test, 20 crack cells, F1 (9 px): Opus 5.5 0.95 · Gemini 4 Hydrogen 0.93 · '
             'GPT-6.1 Terra 0.96',
    'dark_area': 'Blind test, 20 dark-area cells, pixel IoU: Opus 5.5 0.79 · Gemini 4 Hydrogen 0.83 · '
                 'GPT-6.1 Terra 0.83',
}


# -----------------------------------------------------------------------------
# Data helpers
# -----------------------------------------------------------------------------
def _asset(qid, suffix):
    return os.path.join(ASSET_DIR, f'{qid}{suffix}')


def _load_gray(qid):
    return np.array(Image.open(_asset(qid, '.png')).convert('L')) / 255.0


def _load_mask(qid):
    return np.array(Image.open(_asset(qid, '_mask.png')).convert('L')) > 127


def _png_data_uri(rgb):
    buf = io.BytesIO()
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def _parse_json(text):
    text = (text or '').strip()
    if text.startswith('```'):
        text = text.strip('`')
        if text.lower().startswith('json'):
            text = text[4:].strip()
    if '{' in text and '}' in text:
        text = text[text.index('{'): text.rindex('}') + 1]
    return json.loads(text)


def clean_marks(raw):
    """Normalise the model's JSON into a list of marks (same rules as score_model.py)."""
    items = raw.get('defects', []) if isinstance(raw, dict) else (raw or [])
    marks = []
    for it in items:
        if not isinstance(it, dict):
            continue
        pts = [[float(p[0]), float(p[1])] for p in it.get('points', [])
               if isinstance(p, (list, tuple)) and len(p) >= 2]
        if len(pts) < 2:
            continue
        try:
            conf = float(it.get('confidence', 1.0))
        except (TypeError, ValueError):
            conf = 1.0
        marks.append({'geometry': it.get('geometry', 'polyline'),
                      'type': it.get('type', ''), 'points': pts, 'confidence': conf})
    return marks


def render_marks(marks, W=IMG_SIZE, thc=CONF_THRESHOLD):
    im = Image.new('L', (W, W), 0)
    d = ImageDraw.Draw(im)
    for it in marks:
        if it['confidence'] < thc:
            continue
        pts = [tuple(p) for p in it['points']]
        if it['geometry'] == 'polygon' and len(pts) >= 3:
            d.polygon(pts, fill=255)
        else:
            d.line(pts, fill=255, width=4, joint='curve')
    return np.array(im) > 127


def score_marks(marks, g):
    """Metrics of the blind test (score_model.py), for one image."""
    W = g.shape[0]
    p = render_marks(marks, W)
    dg = ndi.distance_transform_edt(~g)
    dp = ndi.distance_transform_edt(~p)
    out = {}
    for frac in (0.01, 0.02):
        tol = round(frac * W)
        P_ = (p & (dg <= tol)).sum() / p.sum() if p.sum() else 0.0
        R_ = (g & (dp <= tol)).sum() / max(g.sum(), 1)
        out[f'F1@{tol}px'] = 2 * P_ * R_ / (P_ + R_) if P_ + R_ else 0.0
    lab, n = ndi.label(g)
    sizes = ndi.sum(g, lab, range(1, n + 1)) if n else []
    comps = [i + 1 for i, s in enumerate(sizes) if s > 20]
    tol = round(0.01 * W)
    found = [bool((dp[lab == c] <= tol).any()) for c in comps]
    out['comp_found'], out['comp_total'] = int(sum(found)), len(comps)
    out['pix_IoU'] = (p & g).sum() / max((p | g).sum(), 1)
    out['gt_area_pct'] = 100 * g.mean()
    out['pred_area_pct'] = 100 * p.mean()
    return out


ZOOM = 2   # overlays are rendered at 2x (896 px) so the pop-up view stays sharp


def _upscaled(rgb):
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    return im.resize((rgb.shape[1] * ZOOM, rgb.shape[0] * ZOOM), Image.BICUBIC)


def _draw_marks(im, marks, line_w):
    d = ImageDraw.Draw(im)
    color = tuple(int(c * 255) for c in PRED_RGB)
    for m in marks:
        pts = [(x * ZOOM, y * ZOOM) for x, y in m['points']]
        if m['geometry'] == 'polygon' and len(pts) >= 3:
            d.line(pts + [pts[0]], fill=color, width=2 * ZOOM, joint='curve')
        else:
            d.line(pts, fill=color, width=line_w * ZOOM, joint='curve')
    return im


def _to_uri(im):
    buf = io.BytesIO()
    im.save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def overlay_gt(qid):
    a = _load_gray(qid)
    g = _load_mask(qid)
    rgb = np.repeat(a[..., None], 3, 2)
    rgb[g] = 0.50 * rgb[g] + 0.50 * GT_RGB
    return _to_uri(_upscaled(rgb))


def overlay_pred(qid, marks):
    a = _load_gray(qid)
    rgb = np.repeat(a[..., None], 3, 2)
    kept = [m for m in marks if m['confidence'] >= CONF_THRESHOLD]
    fill = render_marks([m for m in kept if m['geometry'] == 'polygon'])
    rgb[fill] = 0.50 * rgb[fill] + 0.50 * PRED_RGB
    return _to_uri(_draw_marks(_upscaled(rgb), kept, line_w=4))


def overlay_both(qid, marks):
    """Ground truth (red fill) and model marks (blue) on one image; overlap reads purple."""
    a = _load_gray(qid)
    g = _load_mask(qid)
    rgb = np.repeat(a[..., None], 3, 2)
    rgb[g] = 0.50 * rgb[g] + 0.50 * GT_RGB
    kept = [m for m in marks if m['confidence'] >= CONF_THRESHOLD]
    fill = render_marks([m for m in kept if m['geometry'] == 'polygon'])
    rgb[fill] = 0.55 * rgb[fill] + 0.45 * PRED_RGB
    return _to_uri(_draw_marks(_upscaled(rgb), kept, line_w=3))


LOC_MAX_TOKENS = 8000   # reasoning models spend part of this before the JSON


def _postprocess(text, finish):
    """Model reply -> marks, plus log lines for the Details fold-out."""
    marks = clean_marks(_parse_json(text))
    kept = [m for m in marks if m['confidence'] >= CONF_THRESHOLD]
    n_c = sum(m['type'] == 'crack' for m in kept)
    lines = [f'Parsed {len(marks)} mark{"s" if len(marks) != 1 else ""} · {len(kept)} kept at '
             f'confidence ≥ {CONF_THRESHOLD} '
             f'({n_c} crack, {len(kept) - n_c} dark area)']
    coords = [v for m in marks for p in m['points'] for v in p]
    if coords and (max(coords) > IMG_SIZE * 1.05 or min(coords) < -IMG_SIZE * 0.05):
        lines.append(f'Warning: coordinates span {min(coords):.0f}–{max(coords):.0f}, outside the '
                     f'0–{IMG_SIZE} px frame; the model may have used another scale')
    if not kept:
        lines.append('Warning: no mark with enough confidence, nothing to draw')
    return {'marks': marks}, lines, f'Done · {len(kept)} marks'


# -----------------------------------------------------------------------------
# Layout
# -----------------------------------------------------------------------------
def render_loc_thumbnails(selected=None):
    imgs = []
    for i, qid in enumerate(LOC_EXAMPLES):
        cls = 'pv-thumb pv-loc-thumb' + (' pv-thumb-selected' if qid == selected else '')
        imgs.append(html.Div(
            html.Img(src=f'/assets/el_loc/{qid}.png', id=LOC_THUMB_IDS[qid],
                     draggable='true', title=LOC_EXAMPLES[qid]['name'],
                     className=cls, **{'data-qid': qid}),
            className=f'pv-float pv-float-{i + 4}'))
    return [html.Div([
        html.Div('Example EL cells · drag one into the box', className='pv-cluster-label'),
        html.Div(imgs, className='pv-stack'),
    ], className='pv-cluster pv-cluster-visible')]


def build_loc_section():
    """Full-bleed section with the same stage / model / results structure as the hero."""
    return html.Div(html.Div([

        html.Div([
            html.Div('New · defect localization', className='pv-loc-pill'),
            html.H2('Where exactly is the defect?', className='pv-loc-title'),
            html.P('Beyond classification: the LLM traces every crack and dark area on an EL cell, '
                   'and its marks are scored pixel by pixel against the ground-truth mask.',
                   className='pv-hero-sub pv-loc-sub'),
        ], className='pv-header pv-loc-header'),

        dbc.Row([
            dbc.Col([
                html.Div('Step 1 · Drag an EL cell', className='pv-step-label'),
                html.Div([
                    html.Div(render_loc_thumbnails(), id='loc-example-container',
                             className='pv-cluster-layer'),
                    html.Div(html.Div([
                        html.Div('↓', className='pv-upload-icon'),
                        html.Div('Drop an EL cell here', className='pv-upload-title'),
                        html.Div(['Drag a sample from above,', html.Br(), 'or tap it'],
                                 className='pv-upload-text'),
                    ]), id='loc-drop-zone', className='pv-upload-zone pv-loc-drop'),
                    html.Div(id='loc-preview', className='pv-center-preview-slot'),
                    html.Button('✕', id='loc-clear-btn', n_clicks=0,
                                className='pv-clear-btn', style={'display': 'none'}),
                ], className='pv-stage'),
                html.Div(id='loc-status', className='pv-status'),
                dcc.Store(id='loc-selected', data=None),
            ], xs=12, lg=6, className='mb-4'),

            dbc.Col([
                html.Div('Step 2 · Model', className='pv-step-label'),
                dcc.RadioItems(
                    id='loc-model-selector',
                    options=LOC_MODELS,
                    value=LOC_MODELS[0]['value'],
                    className='pv-model-radio pv-loc-model-radio',
                    inputStyle={'marginRight': '12px', 'marginTop': '4px'},
                    labelStyle={'cursor': 'pointer', 'fontSize': '0.95em'},
                ),
                html.Div([
                    html.Button('Locate the defects', id='loc-run-button', n_clicks=0,
                                className='pv-run-button'),
                    html.Div('Takes about 10–40 seconds', className='pv-hint'),
                ], className='pv-loc-run-row'),
                progress_panel('loc'),   # status · elapsed · Stop · Details
                html.Div('Step 3 · Ground truth vs. model',
                         className='pv-step-label pv-step-results'),
                html.Div(id='loc-result'),
            ], xs=12, lg=6, className='mb-4'),
        ], className='g-5'),

    ], className='pv-inner'), className='pv-loc-page')


# -----------------------------------------------------------------------------
# Result panel
# -----------------------------------------------------------------------------
def _metric_row(label, value, text=None, win=True):
    return html.Div([
        html.Div(label, className='pv-bar-label', title=label),
        html.Div(html.Div(className='pv-bar-fill' + (' pv-bar-win' if win else ''),
                          style={'width': f'{max(value * 100, 2):.0f}%'}),
                 className='pv-bar-track'),
        html.Div(text or f'{value:.2f}', className='pv-bar-val'),
    ], className='pv-bar-row pv-loc-bar-row')


def build_loc_result(qid, model, marks):
    g = _load_mask(qid)
    s = score_marks(marks, g)
    gt_cls = LOC_EXAMPLES[qid]['cls']
    kept = [m for m in marks if m['confidence'] >= CONF_THRESHOLD]
    n_crack = sum(m['type'] == 'crack' for m in kept)
    n_dark = sum(m['type'] == 'dark_area' for m in kept)
    model_name = LOC_MODEL_NAMES.get(model, model)

    found = []
    if n_crack:
        found.append(f'{n_crack} crack line' + ('s' if n_crack > 1 else ''))
    if n_dark:
        found.append(f'{n_dark} dark area' + ('s' if n_dark > 1 else ''))
    found_text = ' · '.join(found) or 'No defect marked'
    gt_text = 'True label: cracks' if gt_cls == 'crack' else 'True label: dark area'

    headline = html.Div([
        html.Div(f'{model_name} found', className='pv-res-meta'),
        html.Div([
            html.Span(found_text, className='pv-res-cat pv-loc-found'),
            html.Span(gt_text, className='pv-res-chip'),
        ], className='pv-res-headrow'),
    ], className='pv-res-head')

    def zoomable(src, legend):
        """Image with a corner button; tapping either opens the pop-up (assets/pv_el_loc_dnd.js).
        legend: which keys the pop-up legend shows (gt, pred, both)."""
        return html.Div([
            html.Img(src=src, className='pv-loc-img', title='Click to enlarge',
                     **{'data-legend': legend, 'data-model': model_name}),
            html.Button('⤢', className='pv-loc-zoom', title='Enlarge'),
        ], className='pv-loc-zoomwrap')

    images = html.Div([
        html.Div([
            zoomable(overlay_gt(qid), 'gt'),
            html.Div([html.Span(className='pv-loc-swatch pv-loc-swatch-gt'), 'Ground truth'],
                     className='pv-loc-cap'),
        ], className='pv-loc-fig'),
        html.Div([
            zoomable(overlay_pred(qid, marks), 'pred'),
            html.Div([html.Span(className='pv-loc-swatch pv-loc-swatch-pred'), model_name],
                     className='pv-loc-cap'),
        ], className='pv-loc-fig'),
    ], className='pv-loc-figs')

    overlay = html.Div([
        zoomable(overlay_both(qid, marks), 'gt pred both'),
        html.Div([
            html.Div([html.Span(className='pv-loc-swatch pv-loc-swatch-gt'), 'Ground truth']),
            html.Div([html.Span(className='pv-loc-swatch pv-loc-swatch-pred'), model_name]),
            html.Div([html.Span(className='pv-loc-swatch pv-loc-swatch-both'), 'Overlap']),
        ], className='pv-loc-legend'),
    ], className='pv-loc-fig pv-loc-overlay-fig')

    # Switch between the two separate images and one overlaid image. Pure CSS
    # (:has on the checkbox), so no callback; persistence keeps the choice
    # when the next result is rendered.
    switch = dcc.Checklist(
        id='loc-view-switch',
        options=[{'label': 'Overlay', 'value': 'overlay'}],
        value=[],
        className='pv-loc-switch',
        persistence=True, persistence_type='session',
    )
    views = html.Div([switch, images, overlay], className='pv-loc-viewbox')

    if gt_cls == 'crack':
        comp_frac = s['comp_found'] / s['comp_total'] if s['comp_total'] else 0.0
        rows = [
            _metric_row('F1 · 9 px', s['F1@9px']),
            _metric_row('F1 · 4 px', s['F1@4px'], win=False),
            _metric_row('Cracks found', comp_frac,
                        text=f"{s['comp_found']}/{s['comp_total']}", win=False),
        ]
    else:
        rows = [
            _metric_row('Pixel IoU', s['pix_IoU']),
            _metric_row('F1 · 9 px', s['F1@9px'], win=False),
        ]
    # Area only for dark areas: crack lines are drawn 4 px wide vs ~9 px in the
    # mask, so a crack "area" would always look under-estimated by about half.
    area = html.Div() if gt_cls == 'crack' else html.Div([
        html.Div([html.Div(f"{s['gt_area_pct']:.1f}%", className='pv-loc-stat-num pv-loc-area-gt'),
                  html.Div('true area', className='pv-loc-stat-lab')], className='pv-loc-stat'),
        html.Div([html.Div(f"{s['pred_area_pct']:.1f}%", className='pv-loc-stat-num pv-loc-area-pred'),
                  html.Div('marked', className='pv-loc-stat-lab')], className='pv-loc-stat'),
    ], className='pv-loc-stats')

    # Explanations stay folded: the numbers carry the result
    notes = html.Div([
        html.Details([
            html.Summary('How it is scored'),
            html.Div([
                html.P('Marks with confidence ≥ 0.5 are compared with the ground-truth mask; '
                       'a pixel counts as matched within 9 px (or 4 px).'),
                html.P(REFERENCE_NOTE[gt_cls], className='pv-loc-note-ref'),
            ], className='pv-loc-note'),
        ], className='pv-loc-fold'),
        html.Details([
            html.Summary('Raw output'),
            html.Pre(json.dumps({'defects': marks}, indent=1), className='pv-raw-pre pv-loc-raw-pre'),
        ], className='pv-loc-fold'),
    ], className='pv-loc-folds')

    # Figures on the left, scores on the right (stacked on narrow screens)
    metrics = html.Div([html.Div(rows, className='pv-res-bars pv-loc-bars'), area, notes],
                       className='pv-loc-metrics')
    return html.Div([headline, html.Div([views, metrics], className='pv-loc-res-grid')],
                    className='pv-result')


# -----------------------------------------------------------------------------
# Callbacks
# -----------------------------------------------------------------------------
def register_loc_callbacks(app, client, warning_card):
    # Selecting a cell (drag into the box, tap a thumbnail, or ✕ to clear) is
    # handled in assets/pv_el_loc_dnd.js, which writes the id into the
    # 'loc-selected' store with dash_clientside.set_props. Doing it in JS rather
    # than with n_clicks inputs matters: the thumbnails are re-rendered on every
    # selection, and a re-rendered n_clicks input would fire a callback and
    # reset the selection to the first thumbnail.

    @app.callback(
        [Output('loc-preview', 'children'),
         Output('loc-example-container', 'children'),
         Output('loc-clear-btn', 'style'),
         Output('loc-status', 'children'),
         Output('loc-result', 'children')],
        Input('loc-selected', 'data'),
        prevent_initial_call=True,
    )
    def show_selection(qid):
        if qid not in LOC_EXAMPLES:
            return '', render_loc_thumbnails(), {'display': 'none'}, '', ''
        name = LOC_EXAMPLES[qid]['name']
        preview = html.Div([
            html.Img(src=f'/assets/el_loc/{qid}.png', className='pv-center-preview', title=name),
            html.Div([
                html.Div(name, className='pv-preview-name'),
                html.Div('ready to locate', className='pv-preview-sub'),
            ], className='pv-preview-cap'),
        ], className='pv-preview-wrap')
        status = html.Span('Loaded — press "Locate the defects"', className='pv-status-msg')
        return preview, render_loc_thumbnails(qid), {'display': 'flex'}, status, ''

    def make_request(qid, model):
        if qid not in LOC_EXAMPLES:
            return html.Div('Drag or tap an EL cell first.',
                            style={'color': '#B7791F', 'fontWeight': '600', 'marginTop': '6px'})
        model = model or LOC_MODELS[0]['value']
        with open(_asset(qid, '_ruler.jpg'), 'rb') as f:
            uri = 'data:image/jpeg;base64,' + base64.b64encode(f.read()).decode()
        return {
            'model': model, 'model_name': LOC_MODEL_NAMES.get(model, model),
            'prompt': LOC_PROMPT, 'data_uri': uri, 'image_label': f'{qid}_ruler.jpg',
            'max_tokens': LOC_MAX_TOKENS, 'postprocess': _postprocess,
            'count_key': '"geometry"', 'count_label': 'marks', 'job_extra': {'qid': qid},
        }

    register_job_ui(
        app, prefix='loc', client=client,
        run_input=Input('loc-run-button', 'n_clicks'),
        states=[State('loc-selected', 'data'), State('loc-model-selector', 'value')],
        make_request=make_request,
        render_done=lambda job: build_loc_result(job['qid'], job['model'],
                                                 job['result']['marks']),
        warning_card=warning_card,
        result_id='loc-result',
        reset_inputs=[Input('loc-selected', 'data')],   # a new cell stops the old run
    )
