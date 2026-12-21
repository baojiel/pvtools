from dash import html, dcc


# ─────────────────────────────────────────────────────────────────────────────
# Reusable multi-select dropdown block (matches the PV Material Pathway page)
# ─────────────────────────────────────────────────────────────────────────────
def _dropdown_block(label_text, dropdown_id, options, default_values):
    return html.Div(
        [
            html.Label(
                label_text,
                className="filter-label",
                style={
                    "fontWeight": "700",
                    "marginBottom": "8px",
                    "fontSize": "15px",
                    "display": "block",
                    "color": "#1f2937",
                },
            ),
            dcc.Dropdown(
                id=dropdown_id,
                options=options,
                value=default_values,
                multi=True,
                clearable=True,
                placeholder="Select…",
                className="filter-dropdown",
                style={"fontSize": "14px"},
            ),
        ],
        style={"flex": "1 1 300px", "minWidth": "260px"},
    )


def _num_range(label, id_min, id_max, vmin, vmax):
    return html.Div(
        [
            html.Label(label, className="filter-label"),
            html.Div(
                [
                    html.Label("Min"),
                    dcc.Input(id=id_min, type="number", value=vmin, className="filter-input"),
                    html.Label("Max"),
                    dcc.Input(id=id_max, type="number", value=vmax, className="filter-input"),
                ],
                className="filter-controls",
            ),
        ],
        className="filter-grid-row",
    )


def _multi_row(label, dropdown_id, options, values):
    return html.Div(
        [
            html.Label(label, className="filter-label"),
            html.Div(
                dcc.Dropdown(id=dropdown_id, options=options, value=values, multi=True,
                             clearable=True, placeholder="Select…", className="filter-dropdown",
                             style={"fontSize": "14px", "minWidth": "320px"}),
                className="filter-controls",
            ),
        ],
        className="filter-grid-row",
    )


MOUNTING_LABELS = {"ground-rack": "Ground rack", "roof-rack": "Roof rack", "roof-flush": "Roof flush",
                   "roof-unspecified": "Roof (unspecified)", "rack-unspecified": "Rack (unspecified)",
                   "tracker": "Tracker", "facade": "Facade", "other": "Other", "not_reported": "Not reported"}


def build_filters(types, advanced_extra=None, mountings=(), pvcz_T=(), pvcz_H=(), defaults=None):
    d = {"rate_min": -20, "rate_max": 5, "duration_min": 0, "duration_max": 50, "capacity_max": 500}
    d.update(defaults or {})

    return html.Div(

        [

            # ------------- BASIC FILTERS (one row of dropdown pills) -------------
            html.Div(
                [
                    _dropdown_block(
                        "PV Technology",
                        "pv-tech-filter",
                        [{"label": t, "value": t} for t in types],
                        types,
                    ),
                    _dropdown_block(
                        "Climate Zone",
                        "pv-climate-filter",
                        [
                            {"label": "Moderate", "value": "Moderate"},
                            {"label": "Desert", "value": "Desert"},
                            {"label": "Hot & Humid", "value": "Hot & Humid"},
                            {"label": "Snow", "value": "Snow"},
                        ],
                        ["Moderate", "Desert", "Hot & Humid", "Snow"],
                    ),
                    _dropdown_block(
                        "Scope of Study",
                        "scope-filter",
                        [
                            {"label": "Module level", "value": "module level"},
                            {"label": "System level", "value": "system level"},
                        ],
                        ["module level", "system level"],
                    ),
                ],
                style={
                    "display": "flex",
                    "gap": "20px",
                    "flexWrap": "wrap",
                    "alignItems": "flex-start",
                },
            ),

            # ---------- ADVANCED FILTERS row (AI button left, toggle right) ----------

            html.Div(
                [

                    html.Details(

                        [

                            html.Summary(
                                "Advanced Filters",
                                className="advanced-summary"
                            ),

                    html.Div(

                        [

                            _num_range("Degradation rate (% / year)", "rate-min", "rate-max",
                                       d["rate_min"], d["rate_max"]),
                            _num_range("Study duration (years)", "duration-min", "duration-max",
                                       d["duration_min"], d["duration_max"]),
                            _multi_row("Mounting", "mounting-filter",
                                       [{"label": MOUNTING_LABELS.get(m, m), "value": m} for m in mountings],
                                       list(mountings)),
                            _multi_row("PVCZ temperature zone", "pvcz-t-filter",
                                       [{"label": f"T{v}", "value": v} for v in pvcz_T], list(pvcz_T)),
                            _multi_row("PVCZ humidity zone", "pvcz-h-filter",
                                       [{"label": f"H{v}", "value": v} for v in pvcz_H], list(pvcz_H)),
                            html.Div(
                                [
                                    html.Label(
                                        "System capacity (kW)",
                                        className="filter-label"
                                    ),

                                    html.Div(
                                        [
                                            dcc.Checklist(
                                                id="capacity-report-filter",
                                                options=[
                                                    {"label": "Reported", "value": "reported"},
                                                    {"label": "Not reported", "value": "not_reported"},
                                                ],
                                                value=["reported", "not_reported"],
                                                inline=True,
                                                className="filter-options"
                                            ),

                                            html.Label("Min"),
                                            dcc.Input(
                                                id="capacity-min",
                                                type="number",
                                                value=0,
                                                className="filter-input"
                                            ),

                                            html.Label("Max"),
                                            dcc.Input(
                                                id="capacity-max",
                                                type="number",
                                                value=d["capacity_max"],
                                                className="filter-input"
                                            ),
                                        ],
                                        className="filter-controls wrap"
                                    ),
                                ],
                                className="filter-grid-row"
                            ),

                            html.Div(
                                [
                                    html.Label(
                                        "Faults",
                                        className="filter-label"
                                    ),

                                    html.Div(
                                        [
                                            dcc.Checklist(
                                                id="faults-filter",
                                                options=[
                                                    {"label": "Causal (linked to the degradation)", "value": "causal"},
                                                    {"label": "Observed only", "value": "observed"},
                                                    {"label": "None reported", "value": "not_reported"},
                                                ],
                                                value=["causal", "observed", "not_reported"],
                                                inline=True,
                                                className="filter-options"
                                            )
                                        ],
                                        className="filter-controls"
                                    ),
                                ],
                                className="filter-grid-row"
                            ),

                        ],
                        className="advanced-panel"
                    ),

                ],
                style={"flex": "0 0 auto"},

            ),

                ],
                style={
                    "display": "flex",
                    "alignItems": "flex-start",
                    "gap": "16px",
                    "marginTop": "14px",
                    "flexWrap": "wrap",
                },
            ),

        ],

        className="filter-card"
    )