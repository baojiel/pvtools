import dash
from dash import dcc, html, Input, Output, dash_table, State
import plotly.express as px
import pandas as pd
import plotly.graph_objects as go
import numpy as np
from scipy.stats import norm
from scipy.stats import gaussian_kde
import dash_bootstrap_components as dbc
from app import app
from geopy.distance import distance
from collections import Counter
import math
from utils.data_loader import safe_get_df
import ast
import json
import os
import openai
import re
from page_supporting_files.field_chat import apply_filters, get_filter_from_llm, get_chat_response
from dash import callback_context
from page_supporting_files.field_fitlers import build_filters
from dash import ctx

df_raw = safe_get_df()

# df_raw = pd.read_pickle('data_250318.pkl')
# df_raw = pd.read_pickle('data_250924.pkl')


def _json_set(v):
    if isinstance(v, str) and v.startswith("["):
        try:
            return set(x for x in json.loads(v) if x)
        except ValueError:
            return set()
    return set(v) if isinstance(v, (list, tuple, set)) else set()


def _flag(col):
    return (df_raw[col].fillna(False).astype(bool) if col in df_raw.columns
            else pd.Series(False, index=df_raw.index))


_rate_all = pd.to_numeric(df_raw["rate"], errors="coerce")
_dur_all = pd.to_numeric(df_raw["duration"], errors="coerce")
_distinct = ~_flag("exclude_from_rate_figs")       # distinct field data points only

# Page dataset = the paper's "complete info" set (dataset v3.0, 2,113 records / 655 papers:
# valid rate, PV technology, duration and site coordinates; 1,607 records), restricted to records with
# site coordinates (map) and rate >= -10 %/yr (extreme values cut, as in the paper's figures).
if "in_complete_info_set" in df_raw.columns:
    _complete = (_flag("in_complete_info_set") & df_raw["latitude"].notna() & df_raw["longitude"].notna()
                 & (_rate_all >= -10))
else:
    _complete = (_rate_all.notna() & _distinct & df_raw["pv tech"].notna() & _dur_all.notna()
                 & df_raw["latitude"].notna() & df_raw["longitude"].notna()
                 & (_rate_all >= -10))
df = df_raw[_complete].copy()

# Rate overview set (location not required): distinct field data points, duration > 1 yr,
# rates with a reversible loss (soiling/shading/snow) known to be inside them left out.
_rev_inside = (df_raw["reversible_rate_flag"] == "affects") if "reversible_rate_flag" in df_raw.columns \
    else pd.Series(False, index=df_raw.index)
# v3.0: the paper's rate-distribution set (1,401 records, median -0.97 %/yr) is flagged in the data.
PAPER_FIG2_DF = (df_raw[_flag("in_rate_distribution_set")].copy() if "in_rate_distribution_set" in df_raw.columns
                 else df_raw[_rate_all.notna() & _distinct & _dur_all.notna()
                             & (_dur_all > 1) & ~_rev_inside].copy())
_no_fault = PAPER_FIG2_DF["faults"].astype(str).isin(["[]", "None", "nan", ""]) if "faults" in PAPER_FIG2_DF.columns \
    else pd.Series(True, index=PAPER_FIG2_DF.index)
NO_FAULT_DF = PAPER_FIG2_DF[_no_fault].copy()

# fault sets per record: causal = linked by the authors to the degradation, observed = any other reported fault
df["_faults_causal"] = df["faults_causal"].map(_json_set) if "faults_causal" in df.columns else [set()] * len(df)
df["_faults_observed"] = (df["faults_observed"].map(_json_set) if "faults_observed" in df.columns
                          else [set()] * len(df))
df["_faults_all"] = [a | b | set(c) for a, b, c in zip(df["_faults_causal"], df["_faults_observed"], df["faults_list"])]
_BY_KEY = df.set_index("row_key", drop=False) if "row_key" in df.columns else df.iloc[0:0]

# ─────────────────────────────────────────────────────────────────────
# BASEMAP CONFIGURATION
#
# CARTO started requiring an API key for its RASTER basemap endpoint in
# August 2026; unauthenticated raster tiles come back with a repeated
# "API key required" watermark. Plotly's built-in "carto-positron" style
# points at that raster endpoint, which is where the watermark came from.
#
# The VECTOR basemaps are not watermarked and need no key today, so we
# point at the positron vector style explicitly. Same cartography, and
# sharper at high zoom / on retina displays since labels and geometry are
# rendered client-side.
#
# Every map on this page must use the MapLibre API (px.scatter_map /
# go.Scattermap / layout.map). The legacy Mapbox GL JS v1 API
# (px.scatter_mapbox / go.Scattermapbox / layout.mapbox) cannot parse this
# style JSON and renders a blank canvas — axes and traces only, no basemap.
#
# If the watermark ever returns (CARTO has said it may extend the key
# requirement to vector), request a free key at
# https://carto.com/basemaps/apikey and append "?key=..." below.
# Keyless fallback if CARTO becomes unusable:
#   BASEMAP_STYLE = "https://tiles.openfreemap.org/styles/positron"
# ─────────────────────────────────────────────────────────────────────
BASEMAP_STYLE = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"

# ─────────────────────────────────────────────────────────────────────
# Chat run/cancel tracking. Each LLM query gets an incrementing run id;
# pressing Stop records the current run id as cancelled, so when the
# (uninterruptible) LLM call finally returns we can discard its result
# instead of overwriting the reset. NOTE: this only takes effect while
# the call is running if the server can handle a second request
# concurrently (threaded gunicorn / Flask dev server), since the LLM
# call blocks the worker.
import threading
_chat_lock = threading.Lock()
_chat_state = {"run_id": 0, "cancel_id": 0}

# ─────────────────────────────────────────────────────────────────────
# City search support — load GeoNames cities15000 once at import time.
# Run build_cities_csv.py to (re)generate data/cities15000.csv (~1 MB).
# ─────────────────────────────────────────────────────────────────────
_CITIES_CSV = os.path.join("data", "cities15000.csv")

def _load_cities():
    """Load cities CSV into a DataFrame; return empty if file missing."""
    try:
        cdf = pd.read_csv(
            _CITIES_CSV,
            keep_default_na=False,   # 'NA' is Namibia's ISO code
            na_values=[""],
        )
        # Sort by population so popular cities surface first in the dropdown
        if "population" in cdf.columns:
            cdf = cdf.sort_values("population", ascending=False).reset_index(drop=True)
        return cdf
    except FileNotFoundError:
        print(f"[field_degradation] {_CITIES_CSV} not found — "
              "run build_cities_csv.py to enable city search.")
        return pd.DataFrame(columns=["name", "asciiname", "country_code",
                                     "latitude", "longitude", "population"])

_CITIES_DF = _load_cities()

# Minimal ISO-3166-1 alpha-2 → country name lookup (covers the codes that
# actually appear in cities15000). Falls back to the raw code if missing.
_ISO_COUNTRY = {
    "AD":"Andorra","AE":"UAE","AF":"Afghanistan","AG":"Antigua & Barbuda","AI":"Anguilla",
    "AL":"Albania","AM":"Armenia","AO":"Angola","AQ":"Antarctica","AR":"Argentina",
    "AS":"American Samoa","AT":"Austria","AU":"Australia","AW":"Aruba","AX":"Åland Is.",
    "AZ":"Azerbaijan","BA":"Bosnia & Herzegovina","BB":"Barbados","BD":"Bangladesh",
    "BE":"Belgium","BF":"Burkina Faso","BG":"Bulgaria","BH":"Bahrain","BI":"Burundi",
    "BJ":"Benin","BL":"St. Barthélemy","BM":"Bermuda","BN":"Brunei","BO":"Bolivia",
    "BQ":"Caribbean NL","BR":"Brazil","BS":"Bahamas","BT":"Bhutan","BV":"Bouvet Is.",
    "BW":"Botswana","BY":"Belarus","BZ":"Belize","CA":"Canada","CC":"Cocos Is.",
    "CD":"DR Congo","CF":"Central African Rep.","CG":"Congo","CH":"Switzerland",
    "CI":"Côte d'Ivoire","CK":"Cook Is.","CL":"Chile","CM":"Cameroon","CN":"China",
    "CO":"Colombia","CR":"Costa Rica","CU":"Cuba","CV":"Cape Verde","CW":"Curaçao",
    "CX":"Christmas Is.","CY":"Cyprus","CZ":"Czechia","DE":"Germany","DJ":"Djibouti",
    "DK":"Denmark","DM":"Dominica","DO":"Dominican Rep.","DZ":"Algeria","EC":"Ecuador",
    "EE":"Estonia","EG":"Egypt","EH":"W. Sahara","ER":"Eritrea","ES":"Spain",
    "ET":"Ethiopia","FI":"Finland","FJ":"Fiji","FK":"Falkland Is.","FM":"Micronesia",
    "FO":"Faroe Is.","FR":"France","GA":"Gabon","GB":"United Kingdom","GD":"Grenada",
    "GE":"Georgia","GF":"French Guiana","GG":"Guernsey","GH":"Ghana","GI":"Gibraltar",
    "GL":"Greenland","GM":"Gambia","GN":"Guinea","GP":"Guadeloupe","GQ":"Eq. Guinea",
    "GR":"Greece","GS":"S. Georgia","GT":"Guatemala","GU":"Guam","GW":"Guinea-Bissau",
    "GY":"Guyana","HK":"Hong Kong","HM":"Heard Is.","HN":"Honduras","HR":"Croatia",
    "HT":"Haiti","HU":"Hungary","ID":"Indonesia","IE":"Ireland","IL":"Israel",
    "IM":"Isle of Man","IN":"India","IO":"British Indian Ocean","IQ":"Iraq","IR":"Iran",
    "IS":"Iceland","IT":"Italy","JE":"Jersey","JM":"Jamaica","JO":"Jordan","JP":"Japan",
    "KE":"Kenya","KG":"Kyrgyzstan","KH":"Cambodia","KI":"Kiribati","KM":"Comoros",
    "KN":"St. Kitts & Nevis","KP":"North Korea","KR":"South Korea","KW":"Kuwait",
    "KY":"Cayman Is.","KZ":"Kazakhstan","LA":"Laos","LB":"Lebanon","LC":"St. Lucia",
    "LI":"Liechtenstein","LK":"Sri Lanka","LR":"Liberia","LS":"Lesotho","LT":"Lithuania",
    "LU":"Luxembourg","LV":"Latvia","LY":"Libya","MA":"Morocco","MC":"Monaco",
    "MD":"Moldova","ME":"Montenegro","MF":"St. Martin","MG":"Madagascar","MH":"Marshall Is.",
    "MK":"North Macedonia","ML":"Mali","MM":"Myanmar","MN":"Mongolia","MO":"Macao",
    "MP":"N. Mariana Is.","MQ":"Martinique","MR":"Mauritania","MS":"Montserrat",
    "MT":"Malta","MU":"Mauritius","MV":"Maldives","MW":"Malawi","MX":"Mexico",
    "MY":"Malaysia","MZ":"Mozambique","NA":"Namibia","NC":"New Caledonia","NE":"Niger",
    "NF":"Norfolk Is.","NG":"Nigeria","NI":"Nicaragua","NL":"Netherlands","NO":"Norway",
    "NP":"Nepal","NR":"Nauru","NU":"Niue","NZ":"New Zealand","OM":"Oman","PA":"Panama",
    "PE":"Peru","PF":"French Polynesia","PG":"Papua New Guinea","PH":"Philippines",
    "PK":"Pakistan","PL":"Poland","PM":"St. Pierre","PN":"Pitcairn","PR":"Puerto Rico",
    "PS":"Palestine","PT":"Portugal","PW":"Palau","PY":"Paraguay","QA":"Qatar",
    "RE":"Réunion","RO":"Romania","RS":"Serbia","RU":"Russia","RW":"Rwanda",
    "SA":"Saudi Arabia","SB":"Solomon Is.","SC":"Seychelles","SD":"Sudan","SE":"Sweden",
    "SG":"Singapore","SH":"St. Helena","SI":"Slovenia","SJ":"Svalbard","SK":"Slovakia",
    "SL":"Sierra Leone","SM":"San Marino","SN":"Senegal","SO":"Somalia","SR":"Suriname",
    "SS":"South Sudan","ST":"São Tomé","SV":"El Salvador","SX":"Sint Maarten","SY":"Syria",
    "SZ":"Eswatini","TC":"Turks & Caicos","TD":"Chad","TF":"French S. Terr.","TG":"Togo",
    "TH":"Thailand","TJ":"Tajikistan","TK":"Tokelau","TL":"Timor-Leste","TM":"Turkmenistan",
    "TN":"Tunisia","TO":"Tonga","TR":"Turkey","TT":"Trinidad & Tobago","TV":"Tuvalu",
    "TW":"Taiwan","TZ":"Tanzania","UA":"Ukraine","UG":"Uganda","UM":"US Minor Is.",
    "US":"United States","UY":"Uruguay","UZ":"Uzbekistan","VA":"Vatican","VC":"St. Vincent",
    "VE":"Venezuela","VG":"British Virgin Is.","VI":"US Virgin Is.","VN":"Vietnam",
    "VU":"Vanuatu","WF":"Wallis & Futuna","WS":"Samoa","XK":"Kosovo","YE":"Yemen",
    "YT":"Mayotte","ZA":"South Africa","ZM":"Zambia","ZW":"Zimbabwe",
}

def _city_label(name, country_code):
    return f"{name}, {_ISO_COUNTRY.get(country_code, country_code)}"

def _row_to_option(row):
    return {
        "label": _city_label(row["name"], row["country_code"]),
        "value": f"{row['latitude']:.4f},{row['longitude']:.4f}",
    }

# Pre-loaded options shown when the dropdown is opened with no search term —
# just the most-populated cities. Searching swaps these out via callback.
# Pinned at the top of the list: our usual sites.
_PINNED_CITIES = [
    {"label": "Berkeley, United States", "value": "37.8716,-122.2727"},
    {"label": "Denver, United States", "value": "39.7392,-104.9903"},
    {"label": "Las Vegas, United States", "value": "36.1699,-115.1398"},
]
_INITIAL_CITY_OPTIONS = _PINNED_CITIES + [
    o for o in (_row_to_option(row) for _, row in _CITIES_DF.head(200).iterrows())
    if o["label"] not in {p["label"] for p in _PINNED_CITIES}
]


# ─────────────────────────────────────────────────────────────────────
# Shared chart styling — keeps every figure on this page visually consistent
# ─────────────────────────────────────────────────────────────────────
_CHART_FONT = "Inter, system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif"


def _chart_tile(title, graph, *, subtitle=None):
    """Wrap a dcc.Graph in a soft, rounded card with a clean title row."""
    header_children = [
        html.Div(title, style={
            "fontFamily": _CHART_FONT, "fontSize": "14px",
            "fontWeight": "600", "color": "#111827", "letterSpacing": "0.2px",
        }),
    ]
    if subtitle:
        header_children.append(
            html.Div(subtitle, style={
                "fontFamily": _CHART_FONT, "fontSize": "12px",
                "color": "#6b7280", "marginTop": "2px",
            })
        )
    return html.Div(
        [
            html.Div(header_children, style={"marginBottom": "6px"}),
            graph,
        ],
        style={
            "padding": "14px 16px 8px 16px",
            "border": "1px solid #e5e7eb",
            "borderRadius": "12px",
            "backgroundColor": "#ffffff",
            "boxShadow": "0 1px 2px rgba(0,0,0,0.04)",
            "height": "100%",
        },
    )


types = ['mono-c-Si', 'multi-c-Si', 'c-Si', 'a-Si', 'CIGS', 'CdTe', 'HJT', 'thin film', 'mixed', 'other']   # c-Si = crystalline, mono/multi not stated
types += sorted(t for t in df['pv tech'].dropna().unique() if t not in types)

# advanced-filter options and default ranges, taken from the data so the defaults drop nothing
MOUNTING_ORDER = ['ground-rack', 'roof-rack', 'roof-flush', 'roof-unspecified', 'rack-unspecified',
                  'tracker', 'facade', 'other', 'not_reported']
mountings = [m for m in MOUNTING_ORDER if m in set(df['mounting_detail'].dropna())]
mountings += sorted(m for m in df['mounting_detail'].dropna().unique() if m not in mountings)
pvcz_T_levels = sorted(int(v) for v in pd.to_numeric(df['pvcz_T'], errors='coerce').dropna().unique())
pvcz_H_levels = sorted(int(v) for v in pd.to_numeric(df['pvcz_H'], errors='coerce').dropna().unique())
_cap_kw = pd.to_numeric(df['system capacity in watts'], errors='coerce') / 1e3
FILTER_DEFAULTS = {
    "rate_min": float(np.floor(pd.to_numeric(df['rate'], errors='coerce').min())),
    "rate_max": float(np.ceil(pd.to_numeric(df['rate'], errors='coerce').max())),
    "duration_min": 0.0,
    "duration_max": float(np.ceil(pd.to_numeric(df['duration'], errors='coerce').max())),
    "capacity_max": float(np.ceil(_cap_kw.max())) if _cap_kw.notna().any() else 500.0,
}
filter_text_style = {
    'fontFamily': 'Arial',
    'fontSize': '17px',  # Default size, can be overridden per element
    'color': 'black'
    }


# ─────────────────────────────────────────────────────────────────────
# Dataset knowledge summary — a compact text digest of the real aggregate
# statistics, computed once and fed to the chat LLM so it can *answer*
# analytical questions (not only filter). All numbers come from the data,
# so the model quotes real figures instead of hallucinating.
# ─────────────────────────────────────────────────────────────────────
def build_dataset_knowledge(_df):
    from collections import Counter
    lines = []
    n = len(_df)
    lines.append(f"Total studies (records): {n}")

    if "rate" in _df.columns:
        r = pd.to_numeric(_df["rate"], errors="coerce").dropna()
        if len(r):
            neg = (r < 0).mean() * 100
            lines.append(
                f"Degradation rate (%/year): mean {r.mean():.2f}, median {r.median():.2f}, "
                f"std {r.std():.2f}, min {r.min():.2f}, max {r.max():.2f}. "
                f"{neg:.0f}% of records are negative (power loss). More negative = faster degradation.")
    if "duration" in _df.columns:
        d = pd.to_numeric(_df["duration"], errors="coerce").dropna()
        if len(d):
            lines.append(f"Study duration (years): mean {d.mean():.1f}, median {d.median():.1f}, "
                         f"range {d.min():.0f}-{d.max():.0f}.")
    if "publish year" in _df.columns:
        y = pd.to_numeric(_df["publish year"], errors="coerce").dropna()
        if len(y):
            lines.append(f"Publication years: {int(y.min())} to {int(y.max())}.")

    def cat_block(col, title, exclude=None):
        if col not in _df.columns:
            return
        exclude = {e.lower() for e in (exclude or [])}
        sub = _df[[col, "rate"]].copy()
        sub["rate"] = pd.to_numeric(sub["rate"], errors="coerce")
        sub = sub.dropna(subset=[col])
        if exclude:
            sub = sub[~sub[col].astype(str).str.strip().str.lower().isin(exclude)]
        g = sub.groupby(col)["rate"].agg(["count", "mean", "median"])
        g = g[g["count"] >= 3].sort_values("median")
        if len(g) == 0:
            return
        lines.append(f"\n{title} — degradation rate by category (association, not causal):")
        for idx, row in g.iterrows():
            lines.append(f"  - {idx}: n={int(row['count'])}, mean {row['mean']:.2f}, "
                         f"median {row['median']:.2f} %/yr")

    # "other"/"mixed" are non-specific buckets — exclude so questions like
    # "which technology degrades fastest?" return a real technology.
    cat_block("pv tech", "PV technology",
              exclude={"other", "mixed", "unknown", "unspecified", "n/a", "nan"})
    cat_block("PV zone", "Climate zone")
    cat_block("mounting", "Mounting type")
    cat_block("scope of study", "Scope of study")

    if "country" in _df.columns:
        sub = _df[["country", "rate"]].copy()
        sub["rate"] = pd.to_numeric(sub["rate"], errors="coerce")
        g = (sub.dropna(subset=["country"]).groupby("country")["rate"]
             .agg(["count", "median"]).sort_values("count", ascending=False).head(15))
        if len(g):
            lines.append("\nTop countries by number of studies (median rate):")
            for idx, row in g.iterrows():
                lines.append(f"  - {idx}: n={int(row['count'])}, median {row['median']:.2f} %/yr")

    if "faults_list" in _df.columns:
        c = Counter()
        for val in _df["faults_list"]:
            if isinstance(val, str):
                for f in val.split(","):
                    f = f.strip()
                    if f:
                        c[f] += 1
            elif isinstance(val, (list, tuple)):
                for f in val:
                    f = str(f).strip()
                    if f:
                        c[f] += 1
        if c:
            lines.append("\nMost frequently reported faults (count):")
            for f, cnt in c.most_common(12):
                lines.append(f"  - {f}: {cnt}")

    return "\n".join(lines)


try:
    DATA_KNOWLEDGE = build_dataset_knowledge(df)
except Exception as _e:
    DATA_KNOWLEDGE = f"Total studies (records): {len(df)}"

def get_layout():
    return layout


def normalize_faults(x):
    if isinstance(x, list):
        return x
    if isinstance(x, str):
        try:
            return ast.literal_eval(x)
        except:
            return [f.strip() for f in x.split(',')]
    return None

# ─────────────────────────────────────────────────────────────────────
# Detail-panel + summary-badge styles (mirror the PV Pathway page so the
# two tools feel like one product). Kept as module constants so the
# click callback can reuse the exact same look.
# ─────────────────────────────────────────────────────────────────────
MAP_DETAIL_STYLE = {
    "position": "relative",
    "width": "350px",
    "maxHeight": "calc(100% - 20px)",
    "background": "rgba(255,255,255,0.55)",
    "backdropFilter": "blur(12px)",
    "WebkitBackdropFilter": "blur(12px)",
    "border": "1px solid rgba(255,255,255,0.6)",
    "boxShadow": "0 8px 32px rgba(140,140,140,0.25)",
    "padding": "16px 18px",
    "borderRadius": "14px",
    "color": "#131314",
    "overflowY": "auto",
    "zIndex": 999,
    "pointerEvents": "auto",
    "userSelect": "text",
}
MAP_DETAIL_HIDDEN = {"display": "none"}
LOC_DETAIL_HIDDEN = {"display": "none"}
LOC_DETAIL_STYLE = {
    "display": "block", "position": "absolute", "top": 0, "left": 0, "right": 0, "bottom": "10px",
    "background": "rgba(255,255,255,0.72)", "backdropFilter": "blur(12px)",
    "WebkitBackdropFilter": "blur(12px)", "border": "1px solid rgba(255,255,255,0.7)",
    "boxShadow": "0 8px 32px rgba(140,140,140,0.25)", "borderRadius": "12px",
    "padding": "16px 18px", "overflowY": "auto", "zIndex": 20, "color": "#131314",
}

# colours for the radius charts: GnBu_r as before, but only its 6 darkest colours;
# categories beyond the 6th all reuse the 6th colour (no pale tones)
RADIUS_COLORS = px.colors.sequential.GnBu_r[:6] + [px.colors.sequential.GnBu_r[5]] * 30

MAP_HINT_STYLE = {"position": "absolute", "top": "50%", "left": "50%",
                  "transform": "translate(-50%, -50%)", "zIndex": 11,
                  "pointerEvents": "none", "display": "block"}

# the only columns the filtered-data table shows (column -> header)
TABLE_KEYS = {"title": "Title", "publish year": "Year", "country": "Country", "PV zone": "Climate zone",
              "koppen_zone": "Köppen", "pv tech": "PV tech", "rate": "Rate (%/yr)",
              "degradation_metric": "Metric", "analysis_method": "Method", "duration": "Duration (yr)",
              "start_year": "Start", "end_year": "End", "scope_of_study": "Scope",
              "system capacity": "Capacity (W)", "number_of_pv_modules": "# modules",
              "mounting_detail": "Mounting", "faults": "Faults",
              "reversible_affecting_rate": "Reversible losses in rate", "doi": "DOI"}
# table cell -> which hover detail it shows (same content as the map detail panel)
TABLE_TIP = {"rate": "rate", "degradation_metric": "rate", "analysis_method": "rate", "pv tech": "tech",
             "duration": "duration", "start_year": "duration", "end_year": "duration", "country": "location",
             "PV zone": "climate", "koppen_zone": "climate", "system capacity": "capacity",
             "number_of_pv_modules": "capacity", "mounting_detail": "mounting", "faults": "faults",
             "reversible_affecting_rate": "affecting"}
TABLE_PAGE = 10


# Data download: the dataset folder of the PV-LLM GitHub repo (no direct download from the site)
FIELD_DATA_GITHUB = "https://github.com/baojiel/PV-LLM"
_DOWNLOAD_ICON = ("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
                  "fill='none' stroke='white' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'>"
                  "<path d='M12 3v12'/><path d='M7 10l5 5 5-5'/><path d='M5 20h14'/></svg>")

# Layout
layout = html.Div([

  dbc.Container([

    html.Hr(),
    html.Div([
        html.H1(
            "Global PV System Field Performance",
            className="page-title"
        ),
    ], className="page-title-container"),
    html.Hr(),

    dbc.Row([
        dbc.Col([
            html.Div([
                html.Span([
                    "This tool visualizes a ",
                    html.Strong("global PV field degradation dataset"),
                    " and ",
                    html.Strong("analysis results"),
                    " extracted from scientific literature using ",
                    html.Strong("Large Language Models"),
                    ".",
                ]),
                html.Button(
                    "Details & resources",
                    id="intro-details-btn",
                    n_clicks=0,
                    className="intro-details-btn",
                ),
            ], style={"display": "flex", "alignItems": "baseline",
                      "justifyContent": "center", "flexWrap": "wrap",
                      "gap": "10px", "textAlign": "center"}),

            dbc.Collapse(
                html.Div([
                    dcc.Markdown(
                        "- **2,113 records** from **655 papers**, **77 countries and regions**\n"
                        "- **Scopus** and **EU PVSEC** papers, **LLM extraction**, **PDF validation**\n"
                        "- Negative rate = **power loss**",
                        className="fd-bullets"),
                    html.A([
                        html.Img(src=_DOWNLOAD_ICON, className="fd-repo-icon", alt=""),
                        html.Span([
                            html.Span("Download data & GitHub repo", className="fd-repo-title"),
                            html.Span("PV-LLM on GitHub", className="fd-repo-sub"),
                        ], className="fd-repo-text"),
                        html.Span("\u2197", className="fd-repo-arrow"),
                    ], href=FIELD_DATA_GITHUB, target="_blank", className="fd-repo-btn"),
                ], className="fd-details"),
                id="intro-details-collapse",
                is_open=False,
            ),
        ], xs=12, sm=12, md=12, lg=12, xl=12),
    ]),

    html.Div(style={"height": "30px"}),   # spacing (former "Degradation rate map" heading removed)

    # ── Controls card: structured filters + AI ask-box, above the
    # full-width map (so the map can use the whole page). ──
    dbc.Card([
        dbc.CardBody([

            dcc.Store(id="chat-filtered-data"),

            # Structured filters (the box). The AI question button now
            # lives OUTSIDE this box, just below it.
            html.Div(
            [
                build_filters(types, mountings=mountings, pvcz_T=pvcz_T_levels,
                              pvcz_H=pvcz_H_levels, defaults=FILTER_DEFAULTS)
            ]),

            # ── AI ask button — sits outside the filter box ──
            html.Div(
                html.Button(
                    [
                        html.Span("Ask Questions to Filter the Data"),
                        dbc.Badge("Beta", color="#00B0F0",
                                  className="ms-2",
                                  style={"verticalAlign": "middle"}),
                        html.Span(id="ai-toggle-caret", children=" ▾",
                                  style={"marginLeft": "8px",
                                         "fontSize": "13px"}),
                    ],
                    id="ai-toggle-btn",
                    n_clicks=0,
                    className="ai-toggle-btn",
                ),
                style={"marginTop": "14px"},
            ),

            # ── Collapsible AI panel (full-width, below the filter card) ──
            dbc.Collapse(
                html.Div(
                [
                    # INPUT + EXAMPLES + RESPONSE, with a manual frosted overlay
                    # (spinner + timing note + Stop button) that we control directly
                    # so the Stop button can clear it immediately.
                    html.Div(
                    [
                        # ── loading indicator (hidden until a query is sent) ──
                        html.Div(
                            [
                                html.Div(className="ai-run-spinner"),
                                html.Div("May take 5–20 seconds",
                                         className="ai-run-msg"),
                                html.Button(
                                    "✕ Stop",
                                    id="chat-stop-btn",
                                    n_clicks=0,
                                    className="ai-stop-btn",
                                ),
                            ],
                            id="ai-loading-overlay",
                            className="ai-loading-overlay",
                            style={"opacity": "0", "visibility": "hidden",
                                   "pointerEvents": "none"},
                        ),

                        # ── interactive content ──
                        html.Div(
                        [
                            # INPUT ROW (Send / Reset stay on the input's line)
                            html.Div(
                                [
                                    dcc.Input(
                                        id="chat-input",
                                        type="text",
                                        placeholder="Ask a question about the PV degradation dataset...",
                                        className="chat-input-style",
                                    ),

                                    html.Button(
                                        "Send",
                                        id="chat-submit",
                                        n_clicks=0,
                                        disabled=True,
                                        className="send-button",
                                    ),

                                    html.Button(
                                        "Reset",
                                        id="chat-reset",
                                        n_clicks=0,
                                        className="reset-button"
                                    ),
                                ],
                                style={
                                    "display": "flex",
                                    "alignItems": "center",
                                    "marginBottom": "16px",
                                },
                            ),

                            # Example questions
                            html.Div(
                                [
                                    html.Span(
                                        "Examples question:",
                                        style={
                                            "fontSize": "13px",
                                            "color": "#666",
                                            "alignSelf": "center",
                                            "marginRight": "4px",
                                        },
                                    ),

                                    html.Button(
                                        "Show offshore PV studies",
                                        id="q1",
                                        n_clicks=0,
                                        className="example-btn",
                                    ),
                                    html.Button(
                                        "Which PV technology degrades fastest?",
                                        id="q2",
                                        n_clicks=0,
                                        className="example-btn",
                                    ),
                                    html.Button(
                                        "What are the most common faults?",
                                        id="q3",
                                        n_clicks=0,
                                        className="example-btn",
                                    ),
                                ],
                                style={"display": "flex", "gap": "8px", "flexWrap": "wrap"},
                            ),
                            html.P(''),

                            # RESPONSE
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Div(id="response-text")
                                        ],
                                        className="response-container"
                                    ),
                                    html.Div(id="filtered-table"),
                                ],
                                id="response-panel",
                                style={"display": "none"}   # hidden at start
                            ),
                        ]
                        ),
                    ],
                    style={"position": "relative"},
                    ),
                    html.P(''),

                    html.Details(
                    [
                        html.Summary(
                            "Show LLM reasoning / filter result",
                            style={
                                "cursor": "pointer",
                                "fontWeight": "300",
                                "fontSize": "13px",
                                "color": "#666",
                            },
                        ),
                        html.Pre(
                            id="llm-result",
                            style={
                                "whiteSpace": "pre-wrap",
                                "backgroundColor": "rgba(255,255,255,0.6)",
                                "padding": "12px",
                                "borderRadius": "8px",
                                "fontSize": "13px",
                                "marginTop": "8px",
                                "border": "1px solid #e5e7eb",
                            },
                        ),
                    ],
                    id="llm-reasoning-details",
                    open=False,  # folded by default
                    style={"marginBottom": "16px", "display": "none"},  # hidden until analysis runs
                ),

                ],
                className="llm-card",
                style={
                    # "margin": "0 auto",
                    # "fontFamily": "Inter, system-ui, sans-serif",
                }
            ),
                id="ai-collapse",
                is_open=True,
            ),

        ], style={"padding": "0"}),  # end CardBody
    ], style={"border": "none", "boxShadow": "none",
              "backgroundColor": "transparent"}),

  ]),  # ── end first dbc.Container (everything above the map) ──

    # =================================================================
    # FULL-WIDTH MAP  (breaks out of the container, edge to edge)
    # A glass summary badge floats top-left; a glass detail panel slides
    # in on the left when a data point is clicked — same language as the
    # PV Material Pathway explorer.
    # =================================================================
    html.Div(
        [
            dcc.Graph(
                id='field-map',
                style={"height": "640px", "width": "100%"},
                config={"displayModeBar": False, "scrollZoom": True},
            ),

            # overlay layer — constrained to the page's content column
            # (non-fluid Container) so the panels line up with the filter
            # card above instead of hugging the screen edge.
            dbc.Container(
                html.Div(
                    [
                        html.Div(
                            id="field-map-detail",
                            style=MAP_DETAIL_HIDDEN,
                            children=[
                                # placeholder so Dash registers the id on load
                                html.Button(id="field-map-close-btn", n_clicks=0,
                                            style={"display": "none"})
                            ],
                        ),
                    ],
                    style={
                        "position": "absolute",
                        "top": "16px", "bottom": "16px", "left": "16px",
                        "display": "flex", "flexDirection": "column", "gap": "12px",
                        "maxHeight": "calc(100% - 32px)",
                    },
                ),
                fluid=False,
                style={
                    "position": "absolute",
                    "top": 0, "left": 0, "right": 0, "height": "100%",
                    "pointerEvents": "none", "zIndex": 10,
                },
            ),

            # start-up hint, centred on the map; closes on × or on the first point click
            html.Div(
                html.Div(
                    [
                        html.Span("Click a point on the map to see the details of that study.",
                                  style={"fontFamily": _CHART_FONT, "fontSize": "15px",
                                         "fontWeight": "600", "color": "#1f2d3d"}),
                        html.Button("×", id="map-hint-close", n_clicks=0, title="Close",
                                    style={"position": "absolute", "top": "6px", "right": "8px",
                                           "border": "none", "background": "transparent",
                                           "fontSize": "20px", "lineHeight": "1", "color": "#5b6b7a",
                                           "cursor": "pointer", "padding": "2px 6px"}),
                    ],
                    style={"position": "relative", "pointerEvents": "auto",
                           "padding": "16px 44px 16px 22px", "borderRadius": "14px",
                           "background": "rgba(255,255,255,0.72)",
                           "backdropFilter": "blur(10px)", "WebkitBackdropFilter": "blur(10px)",
                           "border": "1px solid rgba(255,255,255,0.8)",
                           "boxShadow": "0 6px 24px rgba(0,0,0,0.12)"},
                ),
                id="map-hint",
                style=MAP_HINT_STYLE,
            ),
        ],
        style={
            "position": "relative",
            "width": "100vw",
            "marginLeft": "calc(-50vw + 50%)",
            "marginTop": "16px",
            "marginBottom": "48px",
        },
    ),

  dbc.Container([   # ── resume container for everything below the map ──
    html.H2('Analysis', className="level-1-title"),
    dbc.Card([

        # ── Part 1: Degradation Rate Overview (title + data-scope toggle) ──
        html.Div(
            [
                html.Div("Degradation Rate Overview",
                         style={"fontFamily": _CHART_FONT, "fontSize": "21px",
                                "fontWeight": "700", "color": "#1f2937"}),
                dcc.RadioItems(
                    id="analysis-data-scope",
                    options=[
                        {"label": "All data", "value": "all"},
                        {"label": "No fault", "value": "no_fault"},
                    ],
                    value="all",
                    inline=True,
                    className="scope-radio",
                ),
            ],
            style={"display": "flex", "alignItems": "center",
                   "justifyContent": "flex-start", "flexWrap": "wrap",
                   "gap": "16px", "marginBottom": "16px"},
        ),

        dbc.Row([
            dbc.Col([
                html.Div([
                    html.Div("Degradation Rate Distribution",
                             style={"fontFamily": _CHART_FONT,
                                    "fontSize": "15px",
                                    "fontWeight": "600",
                                    "color": "#111827",
                                    "marginBottom": "2px"}),
                    html.Div(id="data_info",
                             style={"fontFamily": _CHART_FONT,
                                    "fontSize": "12px",
                                    "color": "#6b7280",
                                    "marginBottom": "8px"}),
                    dcc.Graph(id='histogram',
                              config={"displayModeBar": False},
                              style={'width': '100%'})
                ], style={"border": "1px solid #e9ecef", "borderRadius": "16px",
                          "padding": "16px", "background": "#ffffff",
                          "height": "100%"}),
            ], xs=12, sm=12, md=6, lg=6, xl=6),
            dbc.Col([
                html.Div([
                    html.Div("Degradation Rate vs Duration of Measurement",
                             style={"fontFamily": _CHART_FONT,
                                    "fontSize": "15px",
                                    "fontWeight": "600",
                                    "color": "#111827",
                                    "marginBottom": "2px"}),
                    html.Div("Each point is one reported study",
                             style={"fontFamily": _CHART_FONT,
                                    "fontSize": "12px",
                                    "color": "#6b7280",
                                    "marginBottom": "8px"}),
                    dcc.Graph(id='rate-duration-scatter',
                              config={"displayModeBar": False},
                              style={'width': '100%'})
                ], style={"border": "1px solid #e9ecef", "borderRadius": "16px",
                          "padding": "16px", "background": "#ffffff",
                          "height": "100%"}),
            ], xs=12, sm=12, md=6, lg=6, xl=6),
        ], className="g-3", style={'marginLeft': '0px', 'marginRight': '0px'}),

    ], style={"padding": "20px", "borderRadius": "18px"}),

    html.P(''),
    html.H2('Regional performance', className="level-1-title",
            style={"marginTop": "48px"}),
    html.P(
        "Search a location to see how nearby PV systems have degraded, "
        "by technology and climate zone.",
        style={"color": "#6b7280", "fontFamily": _CHART_FONT,
               "fontSize": "13px", "marginTop": "-8px", "marginBottom": "14px",
               "lineHeight": "1.5"}),
    dbc.Card([
        dbc.Row([
            dbc.Col([
                html.P(''),

                # ── Location selector card ──────────────────────────────
                html.Div([
                    html.Div([
                        html.Span("Select your location",
                                  style={"fontFamily": "Arial",
                                         "fontSize": "17px",
                                         "fontWeight": "600",
                                         "color": "#1f2937"}),
                    ], style={"display": "flex", "alignItems": "center",
                              "marginBottom": "14px"}),

                    # City search
                    html.Label("Search city",
                               style={"fontFamily": "Arial", "fontSize": "13px",
                                      "color": "#6b7280", "marginBottom": "4px",
                                      "display": "block"}),
                    dcc.Dropdown(
                        id="city-search",
                        options=_INITIAL_CITY_OPTIONS,
                        value="37.8716,-122.2727",          # default: Berkeley
                        placeholder="🔍  Type to search worldwide cities...",
                        clearable=True,
                        searchable=True,
                        optionHeight=36,
                        style={"marginBottom": "14px", "fontSize": "14px"},
                    ),

                    # Lat / Lon inline
                    dbc.Row([
                        dbc.Col([
                            html.Label("Latitude",
                                       style={"fontFamily": "Arial", "fontSize": "13px",
                                              "color": "#6b7280", "marginBottom": "4px",
                                              "display": "block"}),
                            dbc.InputGroup([
                                dcc.Input(
                                    id="lat-input",
                                    type="number",
                                    value=37.8716,
                                    step=0.0001,
                                    className="form-control",
                                    style={"borderRadius": "6px 0 0 6px"},
                                ),
                                dbc.InputGroupText("°",
                                    style={"backgroundColor": "#f9fafb",
                                           "color": "#6b7280",
                                           "fontSize": "13px"}),
                            ], size="sm"),
                        ], xs=6),
                        dbc.Col([
                            html.Label("Longitude",
                                       style={"fontFamily": "Arial", "fontSize": "13px",
                                              "color": "#6b7280", "marginBottom": "4px",
                                              "display": "block"}),
                            dbc.InputGroup([
                                dcc.Input(
                                    id="lon-input",
                                    type="number",
                                    value=-122.2727,
                                    step=0.0001,
                                    className="form-control",
                                    style={"borderRadius": "6px 0 0 6px"},
                                ),
                                dbc.InputGroupText("°",
                                    style={"backgroundColor": "#f9fafb",
                                           "color": "#6b7280",
                                           "fontSize": "13px"}),
                            ], size="sm"),
                        ], xs=6),
                    ], className="g-2", style={"marginBottom": "12px"}),

                    # Radius
                    html.Label("Search radius",
                               style={"fontFamily": "Arial", "fontSize": "13px",
                                      "color": "#6b7280", "marginBottom": "4px",
                                      "display": "block"}),
                    html.Div([
                        dbc.InputGroup([
                            dcc.Input(
                                id="radius-input",
                                type="number",
                                value=100,
                                min=1,
                                step=1,
                                className="form-control",
                                style={"borderRadius": "6px 0 0 6px"},
                            ),
                            dbc.InputGroupText("miles",
                                style={"backgroundColor": "#f9fafb",
                                       "color": "#6b7280",
                                       "fontSize": "13px"}),
                        ], size="sm", style={"flex": "1 1 auto", "width": "auto"}),
                        html.Button("Search", id="radius-run-btn", n_clicks=0,
                                    style={"flex": "0 0 auto", "padding": "6px 18px",
                                           "border": "none", "borderRadius": "8px",
                                           "backgroundColor": "#0a539c", "color": "white",
                                           "fontWeight": "600", "fontSize": "14px",
                                           "fontFamily": _CHART_FONT, "cursor": "pointer"}),
                    ], style={"display": "flex", "gap": "10px", "alignItems": "stretch",
                              "marginBottom": "8px"}),

                    # result of the last search (filled after Search is pressed)
                    html.Div(id="radius-count",
                             style={"marginTop": "10px", "color": "#0a539c", "fontWeight": "700",
                                    "fontSize": "14px", "fontFamily": _CHART_FONT}),

                ], style={
                    "padding": "16px 18px",
                    "border": "1px solid #e5e7eb",
                    "borderRadius": "12px",
                    "backgroundColor": "#fafbfc",
                    "boxShadow": "0 1px 3px rgba(0,0,0,0.04)",
                    "marginBottom": "12px",
                }),

                # Map figure + click detail panel (same size as the map)
                html.Div([
                    dcc.Graph(
                        id='location-map',
                        figure={},
                        config={'scrollZoom': True},
                    ),
                    html.Div(id="loc-map-detail", style=LOC_DETAIL_HIDDEN,
                             children=[html.Button(id="loc-map-close-btn", n_clicks=0,
                                                   style={"display": "none"})]),
                ], style={"position": "relative"})
            ], xs=12, sm=12, md=4, lg=4, xl=4, className="h-100"),
                
            dbc.Col([
                html.P(''),
                html.Div([
                    html.Span("Performance within this radius",
                              style={"fontFamily": _CHART_FONT,
                                     "fontSize": "17px",
                                     "fontWeight": "600",
                                     "color": "#1f2937"}),
                ], style={"display": "flex", "alignItems": "center", "flexWrap": "wrap",
                          "marginBottom": "12px", "marginTop": "0"}),
                html.Div(id='pie-charts-container')  # placeholder for callback output
            ], xs=12, sm=12, md=8, lg=8, xl=8, className="h-100",
               style={'marginLeft': '0px'}),
        ], className="g-3", style={'marginLeft': '0px', 'marginRight': '0px'})
    ], style={"padding": "16px", "borderRadius": "18px"}),

    html.P(''),
    dcc.Markdown("""Dataset version: v3.0 (2026/12/08), 2,113 records from 655 papers
                 
                """.replace('    ', ''), style={'color': 'lightgray'}
    ),
    # Contributor: Baojie Li
    # Project members: Baojie Li, Martin Springer, Dirk Jordan, Anubhav Jain

  ]),  # ── end resumed dbc.Container ──

])      # ── end outer html.Div(layout) ──


# ── Toggle the AI question panel open/closed ─────────────────────────
@app.callback(
    Output("ai-collapse", "is_open"),
    Output("ai-toggle-caret", "children"),
    Input("ai-toggle-btn", "n_clicks"),
    State("ai-collapse", "is_open"),
    prevent_initial_call=True,
)
def toggle_ai_panel(n_clicks, is_open):
    new_open = not is_open
    return new_open, (" ▾" if new_open else " ▸")


@app.callback(
    Output("chat-input", "value", allow_duplicate=True),
    Input("q1", "n_clicks"),
    Input("q2", "n_clicks"),
    Input("q3", "n_clicks"),
    prevent_initial_call=True,
)
def fill_input(q1, q2, q3):
    button_id = ctx.triggered_id

    questions = {
        "q1": "Show offshore PV studies",
        "q2": "Which PV technology degrades fastest?",
        "q3": "What are the most common faults?",
    }

    return questions.get(button_id, "")

@app.callback(
    Output("chat-submit", "disabled"),
    Output("ai-loading-overlay", "style", allow_duplicate=True),
    Input("chat-submit", "n_clicks"),
    Input("chat-input", "n_submit"),   # ← add this
    State("chat-input", "value"),
    prevent_initial_call=True
)
def disable_button_on_action(n_clicks, n_submit, value):
    # only reveal the loading overlay when there is actually a question
    overlay = (
        {"opacity": "1", "visibility": "visible", "pointerEvents": "auto"}
        if (value and value.strip()) else dash.no_update
    )
    return True, overlay


@app.callback(
    Output("response-text", "children", allow_duplicate=True),
    Output("filtered-table", "children", allow_duplicate=True),
    Output("chat-input", "value", allow_duplicate=True),
    Output("chat-submit", "children", allow_duplicate=True),
    Output("chat-submit", "disabled", allow_duplicate=True),
    Output("response-panel", "style", allow_duplicate=True),
    Output("chat-filtered-data", "data", allow_duplicate=True),
    Output("llm-result", "children", allow_duplicate=True),
    Output("llm-reasoning-details", "style", allow_duplicate=True),
    Output("ai-loading-overlay", "style", allow_duplicate=True),
    Input("chat-stop-btn", "n_clicks"),
    prevent_initial_call=True,
)
def stop_chat(n_clicks):
    # Mark the currently-running query as cancelled so its result is discarded
    # when it eventually returns, and reset the chat UI immediately.
    with _chat_lock:
        _chat_state["cancel_id"] = _chat_state["run_id"]

    hidden = {"display": "none"}
    details_hidden = {"marginBottom": "16px", "display": "none"}
    overlay_hidden = {"opacity": "0", "visibility": "hidden", "pointerEvents": "none"}
    return "", "", "", "Send", True, hidden, None, "", details_hidden, overlay_hidden


# ── Intro "Details & resources" expand/collapse ──────────────────────
@app.callback(
    Output("intro-details-collapse", "is_open"),
    Output("intro-details-btn", "children"),
    Input("intro-details-btn", "n_clicks"),
    State("intro-details-collapse", "is_open"),
    prevent_initial_call=True,
)
def toggle_intro_details(n_clicks, is_open):
    new_open = not is_open
    return new_open, ("Hide details" if new_open else "Details & resources")



@app.callback(
    Output("chat-submit", "disabled", allow_duplicate=True),
    Input("chat-input", "value"),
    Input("chat-input", "n_submit"),
    prevent_initial_call=True
)
def toggle_send_button(value, n_submit):
    ctx = callback_context
    prop_id = ctx.triggered[0]["prop_id"]

    # If Enter pressed → disable
    if "n_submit" in prop_id:
        return True

    # If typing → enable/disable based on content
    if "value" in prop_id:
        return not (value and value.strip())

    return True

@app.callback(
    Output("response-text", "children"),
    Output("filtered-table", "children"),
    Output("chat-input", "value"),
    Output("chat-submit", "children"),
    Output("chat-submit", "disabled", allow_duplicate=True),
    Output("response-panel", "style"),
    Output("chat-filtered-data", "data"),
    Output("llm-result", "children"),   # ← ADD THIS
    Output("llm-reasoning-details", "style"),
    Output("ai-loading-overlay", "style", allow_duplicate=True),
    Input("chat-submit", "n_clicks"),
    Input("chat-reset", "n_clicks"),
    Input("chat-input", "n_submit"),   # ← ADD THIS
    State("chat-input", "value"),
    prevent_initial_call=True
)
def handle_chat(submit_clicks, reset_clicks, enter_submit, question):

    ctx = callback_context
    trigger = ctx.triggered[0]["prop_id"].split(".")[0]

    # register this run so a later Stop can invalidate it
    with _chat_lock:
        _chat_state["run_id"] += 1
        my_run_id = _chat_state["run_id"]

    def _was_stopped():
        with _chat_lock:
            return my_run_id <= _chat_state["cancel_id"]

    hidden = {"display": "none"}
    visible = {
        "display": "block",
        "backgroundColor": "rgba(255,255,255,0.9)",
        "padding": "14px 16px",
        "borderRadius": "10px",
        "marginBottom": "15px",
        "fontSize": "15px",
        "border": "1px solid #D1E7F6",
    }

    # "Show LLM reasoning / filter result" — only visible once an analysis runs
    details_hidden = {"marginBottom": "16px", "display": "none"}
    details_visible = {"marginBottom": "16px", "display": "block"}

    overlay_hidden = {"opacity": "0", "visibility": "hidden", "pointerEvents": "none"}

    if trigger == "chat-reset":
        return "", "", "", "Send", True, hidden, None, "", details_hidden, overlay_hidden

    if trigger in ["chat-submit", "chat-input"]:

        if not question:
            return "", "", "", "Send", True, hidden, None, "", details_hidden, overlay_hidden

        result = get_chat_response(question, DATA_KNOWLEDGE)

        # If Stop was pressed while this call was running, throw the result
        # away and leave the reset (from stop_chat) in place.
        if _was_stopped():
            return (dash.no_update,) * 10

        mode = result.get("mode", "reject")
        reason = result.get("reason", "")
        answer = result.get("answer", "")

        # pretty debug view
        llm_debug = json.dumps(result, indent=2)

        # ── ANSWER mode: analytical answer, no table, map filter untouched ──
        if mode == "answer" and answer:
            message = html.Div([
                html.Div("Answer", className="field-chat-box-metric-label",
                         style={"marginBottom": "4px"}),
                dcc.Markdown(answer, className="field-chat-answer-md"),
            ])
            # keep the question in the input box (return the question, not "")
            return (message, "", question, "Send", True, visible, None,
                    llm_debug, details_visible, overlay_hidden)

        # ── FILTER mode: show the matching records ──
        if mode == "filter":
            df_filtered = apply_filters(df, result.get("filter_tree"))
            n_rows = len(df_filtered)

            message = html.Div([
                html.Div([
                    html.Span("Filtered Data Points", className="field-chat-box-metric-label"),
                    html.Span(f"{n_rows}", className="field-chat-box-metric-value")
                ], className="field-chat-box-metric-row"),

                html.Div([
                    html.Span("Response", className="field-chat-box-metric-label"),
                    html.Span(reason, className="field-chat-box-metric-text")
                ], className="field-chat-box-metric-row")
            ])

            key_cols = [c for c in TABLE_KEYS if c in df_filtered.columns]
            df_show = df_filtered[key_cols + (["row_key"] if "row_key" in df_filtered.columns else [])].copy()
            for c in key_cols:
                if df_show[c].dtype == object:
                    df_show[c] = df_show[c].map(lambda v: _list_txt(v) if isinstance(v, (list, tuple)) or
                                                (isinstance(v, str) and v.startswith("[")) else v)
            rows = df_show.to_dict("records")
            table = dash_table.DataTable(
                id="chat-table",
                data=rows,
                columns=[{"name": TABLE_KEYS[c], "id": c} for c in key_cols],
                page_size=TABLE_PAGE,
                page_current=0,
                tooltip_data=_table_tips(rows, 0),
                tooltip_delay=150,
                tooltip_duration=None,
                css=[{"selector": ".dash-table-tooltip",
                      "rule": "max-width:460px; width:460px; font-size:12px; line-height:1.45; white-space:normal;"},
                     {"selector": ".dash-table-tooltip blockquote",
                      "rule": "margin:4px 0; padding:4px 8px; background:#f5f6f8; border-left:3px solid #cbd5e1;"}],
                style_cell_conditional=[{"if": {"column_id": c}, "maxWidth": w, "overflow": "hidden",
                                         "textOverflow": "ellipsis"}
                                        for c, w in (("title", "260px"), ("country", "160px"))],
                style_table={
                    "overflowX": "auto",
                    "width": "100%",
                },
                style_cell={
                    "fontSize": "12px",
                    "textAlign": "left",
                    "padding": "4px 8px",
                    "lineHeight": "1.1",
                    "whiteSpace": "nowrap",
                    "height": "auto",
                },
                style_header={
                    "backgroundColor": "#f0f2f6",
                    "fontWeight": "800",
                    "textAlign": "left",
                },
                style_data_conditional=[
                    {
                        "if": {"row_index": "odd"},
                        "backgroundColor": "#fafafa",
                    }
                ],
            )

            return (
                message,
                table,
                "",
                "Send",
                True,
                visible,
                df_filtered.index.tolist(),
                llm_debug,
                details_visible,
                overlay_hidden,
            )

        # ── reject / not answerable ──
        message = html.Div([
            html.Span("Response", className="field-chat-box-metric-label"),
            html.Span(reason or "Sorry, I can't answer that from this dataset.",
                      className="field-chat-box-metric-text"),
        ], className="field-chat-box-metric-row")
        return (message, "", "", "Send", True, visible, None,
                llm_debug, details_visible, overlay_hidden)
    
    return "", "", "", "Send", True, hidden, None, "", details_hidden, overlay_hidden


# ─────────────────────────────────────────────────────────────────────
# Main rate map. Scattermap markers have no outline, so the translucent white
# rim is a slightly larger white marker drawn under each point. To keep the
# rim visible where points overlap, the points are split into layers in which
# no two sites overlap; each layer draws its rims and then its points, so every
# point sits on its own rim above the points of earlier layers.
# ─────────────────────────────────────────────────────────────────────
MAP_POINT_SIZE, MAP_RIM_SIZE = 18, 25
MAP_RIM_COLOR = "rgba(255,255,255,0.75)"
MAP_COLORSCALE = px.colors.sequential.GnBu[::-3]


def _overlap_layers(lat, lon, min_sep_deg=2.5):
    """Greedy layer index per point: sites closer than `min_sep_deg` go to different layers.
    Records at identical coordinates share a layer (they draw as one marker)."""
    sites = {}
    for i, key in enumerate(zip(np.round(lat, 4), np.round(lon, 4))):
        sites.setdefault(key, []).append(i)
    layer_of = np.zeros(len(lat), dtype=int)
    placed = []                      # per layer: array of (lat, lon) of its sites
    for (la, lo), idx in sites.items():
        for k, pts in enumerate(placed):
            if not pts or np.min(np.hypot(np.array(pts)[:, 0] - la, np.array(pts)[:, 1] - lo)) >= min_sep_deg:
                pts.append((la, lo)); layer_of[idx] = k; break
        else:
            placed.append([(la, lo)]); layer_of[idx] = len(placed) - 1
    return layer_of


def _rate_map_figure(d):
    d = d.dropna(subset=["latitude", "longitude"])
    rate = pd.to_numeric(d["rate"], errors="coerce")
    cmin = float(np.floor(rate.min())) if rate.notna().any() else -10.0
    cmax = float(np.ceil(rate.max())) if rate.notna().any() else 2.0
    layers = _overlap_layers(d["latitude"].to_numpy(float), d["longitude"].to_numpy(float)) if len(d) else []

    def _txt(c):
        return d[c].astype(object).where(d[c].notna(), "N/A").astype(str) if c in d.columns else pd.Series("N/A", index=d.index)

    hover = ("Rate: " + rate.map(lambda v: f"{v:.2f}") + " %/yr<br>Year: " + _txt("publish year").str.replace(".0", "", regex=False)
             + "<br>Country: " + _txt("country") + "<br>Duration: " + _txt("duration") + " yr<br>PV tech: " + _txt("pv tech")
             + "<br>Climate: " + _txt("pvcz_label") + " (" + _txt("PV zone") + ")")
    fig = go.Figure()
    for k in (sorted(set(layers)) if len(d) else []):
        m = layers == k
        sub = d[m]
        fig.add_trace(go.Scattermap(lat=sub["latitude"], lon=sub["longitude"], mode="markers",
                                    marker=dict(size=MAP_RIM_SIZE, color=MAP_RIM_COLOR),
                                    hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scattermap(lat=sub["latitude"].astype(float).tolist(), lon=sub["longitude"].astype(float).tolist(),
                                    mode="markers",
                                    marker=dict(size=MAP_POINT_SIZE, color=rate[m].astype(float).tolist(),
                                                coloraxis="coloraxis", opacity=0.92),
                                    customdata=[[int(k)] for k in sub["row_key"]] if "row_key" in sub.columns else None,
                                    hovertext=hover[m], hoverinfo="text", showlegend=False))
    fig.update_layout(coloraxis=dict(colorscale=MAP_COLORSCALE, cmin=cmin, cmax=cmax))
    return fig


@app.callback(
    [
        Output('field-map', 'figure'),
        Output('histogram', 'figure'),
        Output("data_info", "children"),
        Output('rate-duration-scatter', 'figure'),
    ],
    [
        Input('pv-tech-filter', 'value'),
        Input('pv-climate-filter', 'value'),
        Input('scope-filter', 'value'),
        Input('faults-filter', 'value'),
        Input('capacity-report-filter', 'value'),  # NEW
        Input('capacity-min', 'value'),             # NEW
        Input('capacity-max', 'value'),             # NEW
        Input('rate-min', 'value'),
        Input('rate-max', 'value'),
        Input('duration-min', 'value'),
        Input('duration-max', 'value'),
        Input("chat-filtered-data", "data"),
        Input("analysis-data-scope", "value"),
        Input('mounting-filter', 'value'),
        Input('pvcz-t-filter', 'value'),
        Input('pvcz-h-filter', 'value'),
    ]
)
def update_map_and_histogram(
    selected_types,
    selected_zones,
    selected_scopes,
    faults_filter,
    capacity_report_filter,
    capacity_min,
    capacity_max,
    rate_min,
    rate_max,
    duration_min,
    duration_max,
    chat_filtered_index,
    analysis_scope,
    selected_mountings,
    selected_pvcz_t,
    selected_pvcz_h,
):
    # If any categorical filter is empty → show nothing
    if (
        not selected_types or
        not selected_zones or
        not selected_scopes or
        not capacity_report_filter or
        not faults_filter or
        not selected_mountings or
        not selected_pvcz_t or
        not selected_pvcz_h
    ):
        empty_fig = {
            "data": [],
            "layout": {
                "xaxis": {"visible": False},
                "yaxis": {"visible": False},
                "annotations": [{
                    "text": "No data selected",
                    "xref": "paper",
                    "yref": "paper",
                    "showarrow": False,
                    "font": {"size": 14}
                }]
            }
        }

        return empty_fig, empty_fig, "No data selected", empty_fig
    
    # records without a broad climate zone stay in while every zone is selected
    _zone_ok = df['PV zone'].isin(selected_zones)
    if set(selected_zones) >= {"Moderate", "Desert", "Hot & Humid", "Snow"}:
        _zone_ok |= df['PV zone'].isna()
    _pT = pd.to_numeric(df['pvcz_T'], errors='coerce')
    _pH = pd.to_numeric(df['pvcz_H'], errors='coerce')
    filtered_df = df[
        df['pv tech'].isin(selected_types) &
        _zone_ok &
        df['scope of study'].isin(selected_scopes) &
        df['mounting_detail'].isin(selected_mountings) &
        (_pT.isin(selected_pvcz_t) | (_pT.isna() & (len(selected_pvcz_t) == len(pvcz_T_levels)))) &
        (_pH.isin(selected_pvcz_h) | (_pH.isna() & (len(selected_pvcz_h) == len(pvcz_H_levels))))
    ]

    # apply LLM filter if present
    if chat_filtered_index:
        filtered_df = filtered_df.loc[
            filtered_df.index.intersection(chat_filtered_index)
        ]

    # Faults: causal (linked by the authors to the degradation) / observed only / none reported
    _has_causal = filtered_df['_faults_causal'].map(len) > 0
    _has_any = filtered_df['_faults_all'].map(len) > 0
    faults_mask = pd.Series(False, index=filtered_df.index)
    if 'causal' in faults_filter:
        faults_mask |= _has_causal
    if 'observed' in faults_filter:
        faults_mask |= (_has_any & ~_has_causal)
    if 'not_reported' in faults_filter:
        faults_mask |= ~_has_any
    filtered_df = filtered_df[faults_mask]

    SYSTEM_CAP_COL = 'system capacity in watts'

    reported_mask = filtered_df[SYSTEM_CAP_COL].notna()
    not_reported_mask = filtered_df[SYSTEM_CAP_COL].isna()

    capacity_mask = False

    # Reported systems
    if 'reported' in capacity_report_filter:
        cap_min_w = (capacity_min or 0) * 1e3
        cap_max_w = (float('inf') if capacity_max in (None, FILTER_DEFAULTS["capacity_max"])
                     else capacity_max * 1e3)

        capacity_mask |= (
            reported_mask &
            (filtered_df[SYSTEM_CAP_COL] >= cap_min_w) &
            (filtered_df[SYSTEM_CAP_COL] <= cap_max_w)
        )

    # Not reported systems
    if 'not_reported' in capacity_report_filter:
        capacity_mask |= not_reported_mask

    filtered_df = filtered_df[capacity_mask]
    
    # a bound left at its default (the data range) does not filter
    if rate_min is not None and rate_min != FILTER_DEFAULTS["rate_min"]:
        filtered_df = filtered_df[filtered_df['rate'] >= rate_min]
    if rate_max is not None and rate_max != FILTER_DEFAULTS["rate_max"]:
        filtered_df = filtered_df[filtered_df['rate'] <= rate_max]
    if duration_min is not None and duration_min != FILTER_DEFAULTS["duration_min"]:
        filtered_df = filtered_df[filtered_df['duration'] >= duration_min]
    if duration_max is not None and duration_max != FILTER_DEFAULTS["duration_max"]:
        filtered_df = filtered_df[filtered_df['duration'] <= duration_max]
    
    fig = _rate_map_figure(filtered_df)

    fig.update_layout(
        # title=dict(text='Worldwide PV degradation rate'),
        autosize=True,
        hovermode='closest',
        showlegend=False,
        map=dict(
            bearing=0,
            center=dict(
                lat=20,
                lon=0
            ),
            pitch=0,
            zoom=2,
            style=BASEMAP_STYLE
        ),

        margin=dict(l=0, r=0, t=0, b=0),
        coloraxis_colorbar=dict(
            title="Rate<br>(%/year)<br>",
            x=0.99, xanchor="right",
            y=0.5, len=0.7,
            thickness=14,
            bgcolor="rgba(255,255,255,0.6)",
            outlinewidth=0,
        )
    )
    
    # The Part-1 analysis figures can reflect either the filtered subset or the
    # entire dataset, controlled by the "Filtered data / All data" toggle.
    # "All data" = the rate-analysis set of the paper (Fig. 2): distinct field data
    # points only, duration > 1 yr, rate >= -10 %/yr (drops the extreme values).
    analysis_df = (NO_FAULT_DF if analysis_scope == "no_fault" else PAPER_FIG2_DF).copy()

    # Coerce the numeric columns to plain numpy float64. The loaded data may use
    # pandas nullable dtypes (Float64) or strings depending on the source file,
    # and scipy.gaussian_kde / np.linspace require ordinary numeric arrays.
    for _c in ("rate", "duration"):
        if _c in analysis_df.columns:
            analysis_df[_c] = pd.to_numeric(analysis_df[_c], errors="coerce").astype("float64")

    rate_np = analysis_df["rate"].dropna().to_numpy(dtype="float64")

    mean_rate = float(np.mean(rate_np)) if rate_np.size else float("nan")
    median_rate = float(np.median(rate_np)) if rate_np.size else float("nan")
    std_rate = float(np.std(rate_np, ddof=1)) if rate_np.size > 1 else float("nan")
    
    HIST_BIN = 0.25          # %/yr, as in the paper's Fig. 2
    hist_fig = px.histogram(analysis_df, x='rate')
    hist_fig.update_traces(xbins=dict(start=np.floor(np.nanmin(rate_np)) if rate_np.size else -10,
                                      size=HIST_BIN), selector=dict(type="histogram"))

    def _stat_pill(label, value, color="#374151"):
        return html.Span(
            [
                html.Span(label, style={"color": "#6b7280", "marginRight": "4px"}),
                html.Span(value, style={"color": color, "fontWeight": "600"}),
            ],
            style={
                "display": "inline-flex",
                "padding": "2px 10px",
                "marginRight": "6px",
                "fontSize": "12px",
                "fontFamily": _CHART_FONT,
                "backgroundColor": "#f3f4f6",
                "borderRadius": "999px",
            },
        )

    data_info = html.Div([
        _stat_pill("Mean", f"{mean_rate:.2f}%/y", color="#10b981"),
        _stat_pill("Median", f"{median_rate:.2f}%/y", color="#1e3a8a"),
    ] + ([html.Div("Duration > 1 yr; rates affected by reversible losses excluded"
                   + ("; no fault reported" if analysis_scope == "no_fault" else ""),
                   style={"fontSize": "11.5px", "color": "#6b7280", "marginTop": "4px",
                          "fontFamily": _CHART_FONT})]),
        style={"marginBottom": "6px"})

    # Calculate KDE (guarded: needs at least 2 distinct numeric values)
    if rate_np.size > 1 and np.ptp(rate_np) > 0:
        # fixed 0.18 %/yr bandwidth, as in the paper's Fig. 2
        _sd = float(np.std(rate_np, ddof=1))
        kde = gaussian_kde(rate_np, bw_method=(0.18 / _sd) if _sd > 0 else None)

        # KDE on a fine grid, scaled to cases per histogram bin
        x_values = np.arange(rate_np.min() - 0.5, rate_np.max() + 0.5, 0.02)
        y_values = kde(x_values) * rate_np.size * HIST_BIN

        # Add the KDE trace
        hist_fig.add_trace(go.Scatter(
            x=x_values,
            y=y_values,
            mode='lines',
            name='Kernel Density Estimate',
            yaxis="y",
            line=dict(color='black')
        ))

    # Set color + opacity
    hist_fig.update_traces(marker_color="#0070C0", opacity=0.3)

    # Drop NaNs to avoid issues
    values = analysis_df['rate'].dropna()

    # line height = tallest bar (same 0.25 %/yr bins as the histogram)
    _edges = np.arange(np.floor(values.min()), np.ceil(values.max()) + HIST_BIN, HIST_BIN) if len(values) else [0, 1]
    counts, bins = np.histogram(values, bins=_edges)
    max_count = counts.max() if len(counts) else 1

    hist_fig.add_trace(go.Scatter(x=[mean_rate, mean_rate], y=[0, max_count],
        mode='lines', line=dict(color='#009546', dash='dash'), name='Mean'))
    hist_fig.add_trace(go.Scatter(x=[median_rate, median_rate], y=[0, max_count],
        mode='lines', line=dict(color='#002877', dash='dash'), name='Median'))

    hist_fig.update_layout(
        xaxis_title="Degradation Rate (%/year)",
        yaxis_title="Number of cases",
        legend=dict(
            title="Legend",
            orientation="v",
            yanchor="top",
            y=-0.2,
            xanchor="left",
            x=0.01,
        ),
        margin=dict(l=2, t=20),
        height=330,
    )
    # view window -10..4 %/yr (statistics above use every record; a few rates below -10 fall outside the view)
    hist_fig.update_xaxes(range=[-10.5, 4])

    duration_fig = px.scatter(analysis_df, x='duration', y='rate',
                              marginal_x="histogram", marginal_y="histogram",
                              hover_data={"rate": True, "publish year": True,
                                            "country": True, "paper id": True,
                                            "duration": True, "confidence level": True})
    # Set scatter marker color and opacity
    duration_fig.update_traces(marker=dict(color="#0070C0"), opacity=0.5)

    # Marginal histograms (x and y)
    duration_fig.update_traces(
        marker=dict(color="#00B050"),
        opacity=0.6,
        selector=dict(type="histogram")
    )

    duration_fig.update_layout(
        xaxis_title='Duration of measurement (year)',
        yaxis_title='Degradation Rate (%/year)',
        height=330,
    )
    duration_fig.update_yaxes(range=[-10.5, 4], row=1, col=1)

    return fig, hist_fig, data_info, duration_fig

# ─────────────────────────────────────────────────────────────────────
# Floating detail panel — slides in over the map on click, hides on close
# or when any filter changes. Styled to match the PV Pathway explorer.
# ─────────────────────────────────────────────────────────────────────
@app.callback(Output("chat-table", "tooltip_data"), Input("chat-table", "page_current"),
              State("chat-table", "data"), prevent_initial_call=True)
def chat_table_tips(page, rows):
    return _table_tips(rows or [], page or 0)


def _nil(v):
    return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and v.strip() in ("", "nan", "None"))


def _as_list(v):
    """list cells are stored as JSON text in the parquet"""
    if isinstance(v, (list, tuple)):
        return list(v)
    if hasattr(v, "tolist") and not isinstance(v, str):
        return list(v.tolist())
    if isinstance(v, str) and v.startswith("["):
        try:
            return json.loads(v)
        except Exception:
            return [v]
    return [] if _nil(v) else [v]


def _list_txt(v):
    lst = _as_list(v)
    return ", ".join(str(x) for x in lst) if lst else "none"


def _fmt(v):
    if _nil(v):
        return "N/A"
    try:
        f = float(v)
        return f"{f:g}"
    except (TypeError, ValueError):
        return str(v)


# hover detail per key field: (label, column) lines, then the verbatim text from the paper
_DETAIL = {
    "rate": ([("Metric", "degradation_metric"), ("Rate source", "rate_provenance"), ("Method", "analysis_method"),
              ("Explanation", "annual_power_deg_explanation")], "annual_power_deg_raw_text"),
    "location": ([("How located", "location_provenance"), ("Latitude", "latitude"), ("Longitude", "longitude")],
                 "location_raw_text"),
    "climate": ([("Köppen", "koppen_zone"), ("PVCZ", "pvcz_label")], None),
    "tech": ([("Detail", "pv_tech_detail"), ("Module", "pv_module_name")], "pv_tech_raw_text"),
    "duration": ([("Start", "start_year"), ("End", "end_year")], "duration_raw_text"),
    "capacity": ([("Basis", "capacity_basis"), ("# modules", "number_of_pv_modules"),
                  ("Module power (W)", "pv_module_nominal_power_watts")], "system_capacity_raw_text"),
    "mounting": ([("Tilt (°)", "tilt_degrees")], "mounting_raw_text"),
    "faults": ([("Suspected (hedged)", "faults_suspected"), ("Looked for, not found", "faults_checked_absent")],
               "faults_raw_text"),
    "faults_major": ([("Dominant", "faults_dominant")], "faults_major_raw_text"),
    "stressors": ([("Suspected (hedged)", "stressors_suspected"), ("Context", "stressors_context")], "stressors_raw_text"),
    "reversible": ([("Soiling handling", "soiling_handling")], "reversible_losses_raw_text"),
    "affecting": ([], "reversible_rate_explanation"),
}


def _detail(kind, sel):
    lines, raw = _DETAIL[kind]
    out = []
    for lbl, col in lines:
        v = sel.get(col)
        if isinstance(v, str) and v.startswith("["):
            v = _list_txt(v) if _as_list(v) else None
        if not _nil(v):
            out.append(html.Div([html.B(f"{lbl}: "), _fmt(v) if col not in ("annual_power_deg_explanation",) else str(v)]))
    r = sel.get(raw) if raw else None
    if not _nil(r):
        out.append(html.Div(html.B(_RAW_LABEL.get(kind, "Raw text") + ":"), className="fd-rawh"))
        out.append(html.Div(str(r).replace(" | ", "\n"), className="fd-raw"))
    return out or None


_RAW_LABEL = {"affecting": "Why"}


# PV climate zone (PVCZ) shown in the detail panel; hover links to the PV Climate Stressors tool.
PVCZ_TOOL_URL = "/pv-climate-stressors"


def _pvcz_value(sel):
    lab, zone = sel.get("pvcz_label"), sel.get("PV zone")
    if _nil(lab):
        return "N/A" if _nil(zone) else str(zone)
    return str(lab) if _nil(zone) else f"{lab} ({zone})"


def _pvcz_detail(sel):
    out = []
    t, h = sel.get("pvcz_T"), sel.get("pvcz_H")
    if not _nil(t) and not _nil(h):
        out.append(html.Div([html.B("Zones: "), f"temperature T{int(float(t))}, humidity H{int(float(h))}"]))
    if not _nil(sel.get("koppen_zone")):
        out.append(html.Div([html.B("Köppen: "), str(sel.get("koppen_zone"))]))
    out.append(html.Div(html.A("Explore PV climate zones on PV Tools →", href=PVCZ_TOOL_URL,
                               target="_blank", style={"color": "#0a539c", "fontWeight": "600"}),
                        style={"marginTop": "4px"}))
    return out


def _detail_md(kind, sel):
    """the same detail as markdown, for the table tooltips"""
    lines, raw = _DETAIL[kind]
    out = []
    for lbl, col in lines:
        v = sel.get(col)
        if isinstance(v, str) and v.startswith("["):
            v = _list_txt(v) if _as_list(v) else None
        if not _nil(v):
            out.append(f"**{lbl}:** {v if col == 'annual_power_deg_explanation' else _fmt(v)}")
    r = sel.get(raw) if raw else None
    if not _nil(r):
        quoted = "\n".join("> " + x for x in str(r).replace(" | ", "\n").split("\n"))
        out.append(f"**{_RAW_LABEL.get(kind, 'Raw text')}:**\n\n{quoted}")
    return "  \n".join(out) if out else None


def _table_tips(rows, page=0):
    """tooltips for the rows of one table page (the others stay empty: keeps the payload small)"""
    tips = [{} for _ in rows]
    for i in range(page * TABLE_PAGE, min(len(rows), (page + 1) * TABLE_PAGE)):
        rk = rows[i].get("row_key")
        if rk is None or rk not in _BY_KEY.index:
            continue
        sel = _BY_KEY.loc[rk]
        t = {}
        for col, kind in TABLE_TIP.items():
            md = _detail_md(kind, sel)
            if md:
                t[col] = {"type": "markdown", "value": md}
        if not _nil(sel.get("title")):
            t["title"] = {"type": "markdown", "value": f"**{sel.get('title')}**" +
                          (f"  \n{sel.get('source_title')}" if not _nil(sel.get("source_title")) else "")}
        tips[i] = t
    return tips


def _detail_row(label, value, *, is_link=False, href=None, detail=None):
    """One label/value line inside the glass detail panel; with `detail`, hovering the row shows it."""
    if detail:
        row = _detail_row(label, value, is_link=is_link, href=href)
        row.children[0].children = [label, html.Span(" ⓘ", style={"color": "#9ca3af", "fontWeight": "400"})]
        row.children = list(row.children) + [html.Div(detail, className="fd-tip")]
        row.className = "fd-row has-tip"
        row.style = dict(row.style, flexWrap="wrap")
        return row
    if is_link and href:
        value_el = html.A(value, href=href, target="_blank",
                          style={"color": "#0a539c", "wordBreak": "break-all"})
    else:
        value_el = html.Span(str(value), style={"color": "#1f2d3d"})
    return html.Div(
        [
            html.Span(label, style={
                "minWidth": "92px", "color": "#5b6b7a",
                "fontWeight": "600", "fontSize": "12.5px",
                "marginRight": "10px", "flexShrink": "0",
            }),
            html.Span(value_el, style={"fontSize": "12.5px", "lineHeight": "1.4"}),
        ],
        style={"display": "flex", "alignItems": "flex-start",
               "padding": "7px 0", "borderTop": "1px solid rgba(0,0,0,0.06)"},
    )


# start-up hint: hide on × or as soon as a point is clicked
@app.callback(
    Output("map-hint", "style"),
    Input("map-hint-close", "n_clicks"),
    Input("field-map", "clickData"),
    prevent_initial_call=True,
)
def hide_map_hint(_n, _click):
    return dict(MAP_HINT_STYLE, display="none")


def _close_button(btn_id):
    return html.Button(
        "✕",
        id=btn_id,
        n_clicks=0,
        style={
            "position": "absolute", "top": "12px", "right": "12px",
            "background": "rgba(255,255,255,0.7)",
            "border": "1px solid rgba(0,0,0,0.12)",
            "borderRadius": "50%", "width": "26px", "height": "26px",
            "fontSize": "12px", "color": "#6b7280", "cursor": "pointer",
            "display": "flex", "alignItems": "center",
            "justifyContent": "center", "padding": "0",
            "lineHeight": "1", "zIndex": 1000,
        },
    )


def _record_detail_body(sel):
    """Detail rows of one data point (shared by the main map and the radius map)."""
    doi = sel['doi']
    try:
        cap_kw = f'{sel["system capacity"] / 1000:g} kW'
    except (TypeError, ValueError):
        cap_kw = "Not reported"

    # publish year is stored as a float (e.g. 2020.0) — show it as an integer
    try:
        year_display = str(int(float(sel.get("publish year"))))
    except (TypeError, ValueError):
        year_display = "N/A"

    return [
        html.P("DEGRADATION DATA POINT", style={
            "fontSize": "11px", "fontWeight": "700", "letterSpacing": "1.3px",
            "color": "#9ca3af", "margin": "0 0 4px 0",
        }),
        html.H5(
            str(sel.get("title", "Study")),
            style={
                "marginBottom": "10px", "paddingRight": "30px",
                "fontWeight": "600", "fontSize": "15px", "color": "#1f2937",
                "display": "-webkit-box", "WebkitLineClamp": 3,
                "WebkitBoxOrient": "vertical", "overflow": "hidden",
            },
        ),
        # headline metric
        html.Div(
            [
                html.Span(["Degradation rate"] + ([html.Span(" ⓘ", style={"color": "#9ca3af", "fontWeight": "400"})]
                                                   if _detail("rate", sel) else []), style={
                    "fontSize": "12px", "color": "#5b6b7a", "fontWeight": "600"}),
                html.Span(f'{sel["rate"]:.2f} %/year', style={
                    "fontSize": "20px", "fontWeight": "700", "color": "#0a539c"}),
            ] + ([html.Div(_detail("rate", sel), className="fd-tip")] if _detail("rate", sel) else []),
            className="fd-row has-tip" if _detail("rate", sel) else None,
            style={"display": "flex", "flexDirection": "column", "gap": "1px",
                   "padding": "10px 12px", "marginBottom": "8px",
                   "background": "rgba(255,255,255,0.55)", "borderRadius": "10px"},
        ),
        # key fields; hover a row for its detail (raw text from the paper etc.)
        html.Div("hover a field marked ⓘ for details", style={"fontSize": "11px", "color": "#9ca3af", "margin": "2px 0 2px"}),
        _detail_row("Year", year_display),
        _detail_row("Type", sel.get("document type", "N/A")),
        _detail_row("Country", sel.get("country", "N/A"), detail=_detail("location", sel)),
        _detail_row("Climate zone", _pvcz_value(sel), detail=_pvcz_detail(sel)),
        _detail_row("PV tech", sel.get("pv tech", "N/A"), detail=_detail("tech", sel)),
        _detail_row("Duration", f'{_fmt(sel.get("duration"))} years', detail=_detail("duration", sel)),
        _detail_row("System capacity", cap_kw, detail=_detail("capacity", sel)),
        _detail_row("Mounting", _fmt(sel.get("mounting_detail") or sel.get("mounting")), detail=_detail("mounting", sel)),
        _detail_row("Faults (causal)", ", ".join(sorted(sel.get("_faults_causal") or [])) or "None reported"),
        _detail_row("Faults (observed)",
                    ", ".join(sorted((sel.get("_faults_observed") or set()) - (sel.get("_faults_causal") or set())))
                    or "None reported"),
        _detail_row("DOI", doi, is_link=True, href=f"https://doi.org/{doi}"),
        _detail_row("Note", sel.get("note", "N/A")),
    ]


@app.callback(
    Output('field-map-detail', 'children'),
    Output('field-map-detail', 'style'),
    [
        Input('field-map', 'clickData'),
        Input('field-map-close-btn', 'n_clicks'),
        Input('pv-tech-filter', 'value'),
        Input('pv-climate-filter', 'value'),
        Input('rate-min', 'value'),
        Input('rate-max', 'value'),
        Input('duration-min', 'value'),
        Input('duration-max', 'value'),
    ],
    prevent_initial_call=True,
)
def display_click_data(clickData, close_clicks, tech_filter, climate_filter,
                       rate_min, rate_max, duration_min, duration_max):

    placeholder = [html.Button(id="field-map-close-btn", n_clicks=0,
                               style={"display": "none"})]

    triggered = (dash.callback_context.triggered[0]['prop_id'].split('.')[0]
                 if dash.callback_context.triggered else None)

    # close button, filter change, or no click → hide panel
    if triggered != 'field-map' or not clickData:
        return placeholder, MAP_DETAIL_HIDDEN

    # show info for the clicked point (match on lat/lon as before)
    point = clickData['points'][0]
    cd = point.get('customdata')
    if cd and 'row_key' in df.columns:
        match = df[df['row_key'] == cd[0]]
    else:
        match = df[(df['longitude'] == point['lon']) &
                   (df['latitude'] == point['lat'])]
    if match.empty:
        return placeholder, MAP_DETAIL_HIDDEN
    sel = match.iloc[0]

    children = [_close_button("field-map-close-btn")] + _record_detail_body(sel)

    style = dict(MAP_DETAIL_STYLE)
    style["display"] = "block"
    return children, style

@app.callback(
    Output('location-map', 'figure'),
    Input('radius-run-btn', 'n_clicks'),
    [State('lat-input', 'value'),
     State('lon-input', 'value'),
     State('radius-input', 'value')]
)
def make_map(_n_clicks, lat, lon, radius_miles):
    df = globals()["df"].dropna(subset=["latitude", "longitude"])   # radius search needs coordinates
    searched = None not in (lat, lon, radius_miles)     # also on page load (default: Berkeley)
    if lat is None or lon is None:
        lat, lon = 37.8716, -122.2727
    if radius_miles is None:
        radius_miles = 100
    # --- Step 1: Boolean mask for points inside the radius (none before Search is pressed) ---
    if searched:
        inside_mask = df.apply(
            lambda row: distance(
                (lat, lon), (row['latitude'], row['longitude'])
            ).miles <= radius_miles,
            axis=1
        )
    else:
        inside_mask = pd.Series(False, index=df.index)

    df_inside = df[inside_mask]
    df_outside = df[~inside_mask]

    # --- Step 2: one marker per site (records at the same coordinates grouped;
    # hover gives the count). Same translucent white rim as the main map, drawn in
    # non-overlapping layers so every marker keeps its rim. ---
    def _sites(d):
        if d.empty:
            return pd.DataFrame(columns=["latitude", "longitude", "hover"])
        out = d.groupby(["latitude", "longitude"]).agg(
            n=("rate", "size"), med=("rate", "median"),
            country=("country", "first"), papers=("eid", "nunique")).reset_index()
        out["hover"] = [f"<b>{int(n)} record{'s' if n > 1 else ''}</b> ({int(p)} paper{'s' if p > 1 else ''})<br>"
                        f"Median rate: {m:.2f} %/yr<br>Country: {c}"
                        for n, p, m, c in zip(out.n, out.papers, out.med, out.country)]
        return out

    _zoom = 6 if radius_miles is None else max(1, min(8 - math.log(radius_miles * 0.7 / 10, 2), 12))
    _sep = MAP_RIM_SIZE / (256 * 2 ** _zoom / 360)          # marker footprint in degrees at this zoom
    fig = go.Figure()
    for sites, color, size in [(_sites(df_outside), "#b8bec6", MAP_POINT_SIZE - 4),
                               (_sites(df_inside), "#1f78c8", MAP_POINT_SIZE)]:
        if sites.empty:
            continue
        lay = _overlap_layers(sites["latitude"].to_numpy(float), sites["longitude"].to_numpy(float), _sep)
        for k in sorted(set(lay)):
            sub = sites[lay == k]
            fig.add_trace(go.Scattermap(lat=sub["latitude"], lon=sub["longitude"], mode="markers",
                                        marker=dict(size=size + (MAP_RIM_SIZE - MAP_POINT_SIZE), color=MAP_RIM_COLOR),
                                        hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scattermap(lat=sub["latitude"].astype(float).tolist(),
                                        lon=sub["longitude"].astype(float).tolist(), mode="markers",
                                        marker=dict(size=size, color=color, opacity=0.92),
                                        customdata=sub[["latitude", "longitude"]].astype(float).values.tolist(),
                                        hovertext=sub["hover"], hoverinfo="text", showlegend=False))

    # --- Step 3: Circle around center (only after Search) ---
    circle_lats, circle_lons = [], []
    for bearing in (range(0, 361, 5) if searched else []):  # 5° steps
        dest = distance(miles=radius_miles).destination((lat, lon), bearing)
        circle_lats.append(dest.latitude)
        circle_lons.append(dest.longitude)

    if searched:
        fig.add_trace(go.Scattermap(
            lat=circle_lats,
            lon=circle_lons,
            mode='lines',
            line=dict(width=2, color='#0070C0'),
            fill='toself',
            fillcolor='rgba(0,112,192,0.1)',
            showlegend=False
        ))

    # --- Step 4: Update layout ---
    if radius_miles is None:
        zoom = 6
    else:
        # Add padding so circle fits comfortably
        padded_radius = radius_miles * 0.7
        zoom = 8 - math.log(padded_radius / 10, 2)   # heuristic formula
        zoom = max(1, min(zoom, 12))  # clamp to [1,12]

    fig.update_layout(
        map=dict(
            center=dict(lat=lat, lon=lon),
            zoom=zoom,
            style=BASEMAP_STYLE
        ),
        margin=dict(l=0, r=0, t=0, b=10),
        showlegend=False,
        height=350
    )

    return fig

@app.callback(
    Output('pie-charts-container', 'children'),
    Input('radius-run-btn', 'n_clicks'),
    [State('lat-input', 'value'),
     State('lon-input', 'value'),
     State('radius-input', 'value')]
)
def update_pie_charts(_n_clicks, lat, lon, radius_miles):
    df = globals()["df"].dropna(subset=["latitude", "longitude"])   # radius search needs coordinates
    if lat is None or lon is None or radius_miles is None:
        return html.P("No location selected.", style={'fontStyle': 'italic'})

    # --- filter df within radius ---
    inside_mask = df.apply(
        lambda row: distance((lat, lon), (row['latitude'], row['longitude'])).miles <= radius_miles,
        axis=1
    )
    df_inside = df[inside_mask]

    df_inside['faults_list'] = df_inside['faults_list'].dropna().apply(normalize_faults)

    if df_inside.empty:
        return html.Div(
            [
                html.Div("No data points found within the selected radius.",
                         style={"color": "#6b7280", "fontSize": "14px",
                                "fontFamily": _CHART_FONT}),
                html.Div("Try increasing the search radius or moving the center.",
                         style={"color": "#9ca3af", "fontSize": "12px",
                                "fontFamily": _CHART_FONT, "marginTop": "4px"}),
            ],
            style={"textAlign": "center", "padding": "60px 20px",
                   "border": "1px dashed #e5e7eb", "borderRadius": "12px",
                   "backgroundColor": "#fafbfc"},
        )

    n_points = len(df_inside)

    tiles_row1 = []
    tiles_row2 = []

    # --- Pie chart 1: PV tech ---
    if not df_inside['pv tech'].dropna().empty:
        fig1 = px.pie(df_inside, names='pv tech',
                      color_discrete_sequence=RADIUS_COLORS)
        fig1.update_layout(margin=dict(l=20, r=20, t=20, b=10), height=240)
        tiles_row1.append(_chart_tile(
            "PV Technologies",
            dcc.Graph(figure=fig1, config={"displayModeBar": False}),
        ))

    # --- Pie chart 2: PV climate zone ---
    if not df_inside['pvcz_label'].dropna().empty:
        _z = df_inside['pvcz_label'].dropna().value_counts().sort_index()
        fig2 = px.pie(names=_z.index, values=_z.values,
                      color_discrete_sequence=RADIUS_COLORS)
        fig2.update_traces(sort=False)
        fig2.update_layout(margin=dict(l=20, r=20, t=20, b=10), height=240)
        tiles_row1.append(_chart_tile(
            "PV Climate Zones",
            dcc.Graph(figure=fig2, config={"displayModeBar": False}),
        ))

    # --- Pie chart 3: Faults (top 8) ---
    if not df_inside['faults_list'].dropna().empty:
        fault_counts = Counter(
            fault
            for sublist in df_inside['faults_list'].dropna()
            for fault in sublist
            if fault and fault.strip().lower() not in ['not reported', 'na', 'n/a', 'none']
        )
        if fault_counts:
            top_faults = fault_counts.most_common(8)
            fault_df = pd.DataFrame(top_faults, columns=['Fault', 'Count'])
            fig3 = px.pie(fault_df, names='Fault', values='Count',
                          color_discrete_sequence=RADIUS_COLORS)
            fig3.update_layout(margin=dict(l=20, r=20, t=20, b=10), height=240)
            tiles_row2.append(_chart_tile(
                "Faults",
                dcc.Graph(figure=fig3, config={"displayModeBar": False}),
            ))

    # --- Box plot: degradation rate per PV tech ---
    if not df_inside['pv tech'].dropna().empty:
        fig4 = px.box(
            df_inside,
            x='pv tech', y='rate',
            color='pv tech',
            color_discrete_sequence=RADIUS_COLORS,
            labels={"pv tech": "PV technology", "rate": "Rd (%/year)"},
        )
        fig4.update_layout(margin=dict(l=20, r=20, t=20, b=10),
                           height=240, showlegend=False)
        tiles_row2.append(_chart_tile(
            "Rate Distribution by PV Tech",
            dcc.Graph(figure=fig4, config={"displayModeBar": False}),
        ))

    if not tiles_row1 and not tiles_row2:
        return html.P("No valid values found for PV tech, PV zone, or faults.",
                      style={'fontStyle': 'italic'})

    children = []
    if tiles_row1:
        children.append(
            dbc.Row(
                [dbc.Col(t, xs=12, md=6) for t in tiles_row1],
                className="g-3", style={"marginBottom": "12px"},
            )
        )
    if tiles_row2:
        children.append(
            dbc.Row(
                [dbc.Col(t, xs=12, md=6) for t in tiles_row2],
                className="g-3",
            )
        )
    return html.Div(children)


@app.callback(
    Output('loc-map-detail', 'children'),
    Output('loc-map-detail', 'style'),
    Input('location-map', 'clickData'),
    Input('loc-map-close-btn', 'n_clicks'),
    Input('radius-run-btn', 'n_clicks'),
    prevent_initial_call=True,
)
def show_loc_detail(clickData, _close, _run):
    placeholder = [html.Button(id="loc-map-close-btn", n_clicks=0, style={"display": "none"})]
    if ctx.triggered_id != 'location-map' or not clickData:
        return placeholder, LOC_DETAIL_HIDDEN
    pt = clickData['points'][0]
    cd = pt.get('customdata')
    if cd and len(cd) >= 2:
        la, lo = float(cd[0]), float(cd[1])
    elif pt.get('lat') is not None and pt.get('lon') is not None:
        la, lo = float(pt['lat']), float(pt['lon'])
    else:
        return placeholder, LOC_DETAIL_HIDDEN
    recs = df[np.isclose(df['latitude'], la) & np.isclose(df['longitude'], lo)]
    if recs.empty:
        return placeholder, LOC_DETAIL_HIDDEN
    children = [_close_button("loc-map-close-btn")]
    if len(recs) == 1:
        children += _record_detail_body(recs.iloc[0])
        return children, LOC_DETAIL_STYLE
    # several records at one site: one button per record, showing one record at a time
    children.append(html.Div(f"{len(recs)} records at this site — pick one:",
                             style={"fontSize": "12px", "fontWeight": "700", "color": "#0a539c",
                                    "marginBottom": "6px", "paddingRight": "34px"}))
    tabs = []
    for i, (_, sel) in enumerate(recs.iterrows()):
        try:
            lab = f"{i + 1} · {float(sel['rate']):.2f}"
        except (TypeError, ValueError):
            lab = str(i + 1)
        tabs.append(dbc.Tab(html.Div(_record_detail_body(sel), style={"paddingTop": "10px"}),
                            label=lab, tab_id=f"rec-{i}",
                            label_style={"padding": "4px 10px", "fontSize": "12px", "fontWeight": "600",
                                         "borderRadius": "999px", "marginRight": "6px", "marginBottom": "4px",
                                         "border": "1px solid rgba(10,83,156,0.25)", "color": "#0a539c"},
                            active_label_style={"backgroundColor": "#0a539c", "color": "white",
                                                "borderColor": "#0a539c"}))
    children.append(dbc.Tabs(tabs, active_tab="rec-0", style={"borderBottom": "none", "flexWrap": "wrap",
                                                               "paddingRight": "34px"}))
    return children, LOC_DETAIL_STYLE


@app.callback(
    Output('radius-count', 'children'),
    Input('radius-run-btn', 'n_clicks'),
    [State('lat-input', 'value'),
     State('lon-input', 'value'),
     State('radius-input', 'value')]
)
def update_radius_count(_n_clicks, lat, lon, radius_miles):
    if lat is None or lon is None or radius_miles is None:
        return ""
    d = df.dropna(subset=["latitude", "longitude"])
    inside = d[[distance((lat, lon), (a, b)).miles <= radius_miles
                for a, b in zip(d['latitude'], d['longitude'])]]
    n, p = len(inside), inside['eid'].nunique()
    sites = inside[['latitude', 'longitude']].drop_duplicates().shape[0]
    return (f"Within {radius_miles:g} miles: {n} record{'s' if n != 1 else ''} · "
            f"{p} paper{'s' if p != 1 else ''} · {sites} site{'s' if sites != 1 else ''}")


# ─────────────────────────────────────────────────────────────────────
# City search → update lat/lon inputs
# ─────────────────────────────────────────────────────────────────────
@app.callback(
    Output("city-search", "options"),
    Input("city-search", "search_value"),
    prevent_initial_call=True,
)
def update_city_options(search):
    """Filter the cities list by what the user is typing.

    Matches the user's query against the ASCII-folded name only ('asciiname'
    is the GeoNames-supplied accent-stripped form), so "munch" hits "München"
    and "sao" hits "São Paulo". Returns up to 50 results, biggest cities first.
    """
    if _CITIES_DF.empty:
        return []
    if not search or len(search.strip()) < 2:
        return _INITIAL_CITY_OPTIONS
    s = search.strip().lower()
    mask = _CITIES_DF["asciiname"].str.lower().str.startswith(s)
    matches = _CITIES_DF[mask].head(50)
    return [_row_to_option(r) for _, r in matches.iterrows()]


@app.callback(
    Output("lat-input", "value"),
    Output("lon-input", "value"),
    Input("city-search", "value"),
    prevent_initial_call=True,
)
def update_latlon_from_city(city_value):
    """Selected city option's value is 'lat,lon' — split and push to inputs."""
    if not city_value:
        return dash.no_update, dash.no_update
    try:
        lat_str, lon_str = city_value.split(",")
        return float(lat_str), float(lon_str)
    except (ValueError, AttributeError):
        return dash.no_update, dash.no_update


# Run app
if __name__ == '__main__':
    app.run_server(debug=True)