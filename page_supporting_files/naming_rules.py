"""Column-naming rules for PV-Copilot's column identification -- ONE list, used twice:

  * prompt : each rule's text goes into the LLM identification prompt (GENERAL_RULES_TEXT),
  * code   : the same rule is enforced on the LLM's candidates (clean_candidates, not_power,
             not_poa, unit_power), so a model that ignores the prompt still cannot pick
             such a column. The code side is part of the verification layer, switched by analysis_utils.VERIFY
             (together with the data checks of data_checks.py).

Only physical / general rules: no column names from any particular dataset.
To add a rule: add one entry to RULES (text + regex + roles); both sides pick it up.
"""
import re

# kind: "exclude" = never a candidate for these roles; "fill" = add when the LLM left the role empty
RULES = [
    dict(id="energy_not_power", kind="exclude", roles=("DC Power", "AC Power"),
         text="Energy is NOT power: names with Wh, kWh, MWh, energy, yield, Etot, Etoday or an "
              "energy counter / total (e.g. energy_total, e_day). Never list them under any power role.",
         regex=re.compile(r'energy|(?:^|[^a-z]|k|m)wh|etot|etoday|eyesterday|yield', re.I)),
    dict(id="va_pf_freq_not_power", kind="exclude", roles=("DC Power", "AC Power"),
         text="Apparent / reactive power (VA, kVA, VAR, kVAR), power factor and grid frequency are NOT "
              "(real) power; neither is any voltage or current channel (incl. phase channels Va, Ib, Vab).",
         regex=re.compile(r'(?:^|[^a-z])k?va(?:r|total|[^a-z]|$)|(?:^|[^a-z])k?var(?:[^a-z]|$)'
                          r'|power_?factor|pf(?:_?(?:avg|mean|min|max))?$|freq|(?:^|[^a-z])hz(?:[^a-z]|$)'
                          r'|(?:^|[^a-z])volt|(?:^|[^a-z])curr', re.I),
         regex_cs=re.compile(r'(?:^|[a-z_])[VI](?:[abc]{1,2}|ab|bc|ca)(?:_|$)')),
    dict(id="unit_symbol", kind="unit", roles=("DC Power", "AC Power"),
         text="A name that is only a unit symbol plus a statistic suffix is that quantity: W / kW -> power, "
              "V -> voltage, A -> current (e.g. W_mean, kW_max, V_avg). With no DC / input / pv-side marker it is AC.",
         regex=re.compile(r'^k?W(?:_|$)')),
    dict(id="battery_shunt_string_not_dc", kind="exclude", roles=("DC Voltage", "DC Current"),
         text="A battery voltage / current, a sensor reference / supply voltage, and per-string, shunt or "
              "combiner readings are NOT the DC voltage / current of the PV array or an inverter.",
         regex=re.compile(r'batt|shunt|string|ref_?v|(?:^|[^a-z])ref(?:[^a-z]|$)', re.I)),
    dict(id="sub_measurement_not_main", kind="exclude_if_other", roles=("DC Power", "AC Power", "DC Voltage", "DC Current"),
         text="Shunt, combiner-box, string- and module-level readings are sub-measurements, not the main "
              "system / inverter parameter: when an inverter or system column exists for the same quantity, "
              "do not list them; use them only if nothing else exists.",
         regex=re.compile(r'shunt|combiner|(?:^|[^a-z])cb\d|string|(?:^|[^a-z])str\d|module_?(?:power|current|voltage)', re.I)),
    dict(id="parts_after_total", kind="prompt", roles=("DC Power",),
         text="Sub-array parts (e.g. inv1_dc_power, dc_power_string2) are listed AFTER the system total, not "
              "instead of it: list the total first, then every part.", regex=None),
    dict(id="no_dc_marker", kind="prompt", roles=("DC Voltage", "DC Current"),
         text="A voltage or current with no DC marker (dc / input / pv-side) is NOT DC voltage / current; "
              "inverter INPUT voltage / current counts as DC.", regex=None),
    dict(id="equipment_temp_not_module", kind="exclude", roles=("Module temperature",),
         text="Inverter, enclosure, cabinet, logger / DAS, heat-sink and panel-board temperatures, and any "
              "ambient / air / weather temperature, are NOT module temperature. This excludes only those "
              "columns: a real module column (module_temp_F, tmod, ...) must still be listed.",
         regex=re.compile(r'(?:^|[^a-z])inv(?:erter)?\d*_?(?:dc_?)?temp|inverter|enclos|cabinet'
                          r'|(?:^|[^a-z])das(?:[^a-z]|$)|logger|cr1000|heat_?sink|ptemp|panel_?board'
                          r'|amb|(?:^|[^a-z])air|weather|outdoor', re.I)),
    dict(id="poa_first", kind="poa", roles=("Irradiance",),
         text='"Irradiance" means plane-of-array. Reference-cell irradiance is plane-of-array. List global '
              'horizontal (ghi, *horizontal*), direct normal (dni), diffuse or albedo irradiance ONLY when the '
              'file has no POA / tilted / reference-cell column. When no column is explicitly POA, a generic '
              'irradiance name (irr, irrad, irradiance, solar irradiance) is the best POA candidate.',
         regex=re.compile(r'(?:^|[^a-z])(?:gh|ghi|dni|dhi)(?:[^a-z]|$)|horizontal|direct_?normal|diffuse|albedo', re.I)),
    dict(id="obvious_names", kind="fill", roles=("DC Voltage", "DC Current", "Module temperature"),
         text="Always list a column whose name plainly states the quantity (dc_voltage, dc_current, "
              "inv1_dc_voltage, module_temp_F, tmod, ...), even if other rules make you cautious.",
         regex={"DC Voltage": re.compile(r'^(?:dc_?volt(?:age)?|v_?dc|inv\d*_(?:dc|input)_voltage)(?:_\w+)?$', re.I),
                "DC Current": re.compile(r'^(?:dc_?curr(?:ent)?|i_?dc|inv\d*_(?:dc|input)_current\d*)(?:_\w+)?$', re.I),
                "Module temperature": re.compile(r'^(?:module_?temp(?:erature)?|mod_?temp|t_?mod(?:ule)?|tmod'
                                                 r'|back_?of_?module_?temp(?:erature)?)(?:_\w+)?$', re.I)}),
    dict(id="ambiguous_codes", kind="prompt", roles=(),
         text="Short vendor codes that state neither the quantity nor the DC / AC side are ambiguous (a 'P...' "
              "prefix can mean power or phase): list such a column only where you are confident, best guess last.",
         regex=None),
]

GENERAL_RULES_TEXT = "    GENERAL RULES (physical quantities, not dataset-specific):\n" + "".join(
    "      * " + _wrap + "\n" for _wrap in
    [__import__("textwrap").fill(r["text"], 78, subsequent_indent="        ") for r in RULES])

_BY_ID = {r["id"]: r for r in RULES}


def _match(rule, col):
    c = str(col)
    return bool(rule["regex"].search(c) or (rule.get("regex_cs") and rule["regex_cs"].search(c)))


def not_power(col):
    """True if the name says this is not real power (energy, VA, PF, frequency, V / I channel)."""
    return any(_match(r, col) for r in RULES if r["kind"] == "exclude" and "DC Power" in r["roles"])


def unit_power(col):
    return bool(_BY_ID["unit_symbol"]["regex"].match(str(col)))


def not_poa(col):
    return bool(_BY_ID["poa_first"]["regex"].search(str(col)))


def clean_candidates(cands, columns):
    """Apply the exclude rules to the LLM's candidate lists, then fill obviously named roles left empty."""
    cands = dict(cands or {})
    for r in RULES:
        if r["kind"] != "exclude":
            continue
        for role in r["roles"]:
            if cands.get(role):
                cands[role] = [c for c in cands[role] if not _match(r, c)]
    for r in RULES:
        if r["kind"] != "exclude_if_other":
            continue
        for role in r["roles"]:
            keep = [c for c in cands.get(role) or [] if not _match(r, c)]
            if keep:                     # a main column exists -> drop the sub-measurements
                cands[role] = keep
    fill = _BY_ID["obvious_names"]["regex"]
    for role, rx in fill.items():
        if cands.get(role):
            continue
        hit = [c for c in columns if rx.match(str(c))
               and not any(_match(r, c) for r in RULES if r["kind"] == "exclude" and role in r["roles"])]
        if hit:
            cands[role] = hit
    return cands
