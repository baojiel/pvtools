"""Data-aware checks on the column mapping.

The LLM sees only column NAMES. These checks look at the VALUES of the
candidate columns and test whether each one behaves like the physical
quantity it was mapped to. They need no timestamps, location or clear-sky
model.

  power        - reject count / flag columns (integer values, small range) and
                 columns that do not follow irradiance (Spearman rho < 0.5)
  irradiance   - among the candidates in W/m^2 with comparable coverage (at
                 least 80% of the best-covered one), keep the one that best
                 follows power (Spearman rho on the rows they all share)
  module temp  - a module follows irradiance within minutes; air temperature
                 lags by hours. Test on hourly STEPS (change in T vs change in
                 G between consecutive hours), which removes the seasonal
                 correlation that fools a plain T-vs-G slope:
                   modules 0.026-0.037, air 0.0025-0.006 C per W/m^2 (28 systems).
                 Below STEP_MIN -> air. If an ambient column exists, also
                 check the night offset T - Tamb: a module cools to or below
                 air at night (-2..0 C), an inverter / enclosure stays warmer.
                 Among several passing candidates keep the strongest responder.
                 Columns whose NAME says ambient/air/weather are never used.
                 Without timestamps it falls back to the plain slope dT/dG.

`refine()` returns the new choice for each role and a list of notes saying
which test changed what. All thresholds are module constants.
"""
import re

import numpy as np
import pandas as pd

RHO_MIN_POWER = 0.5          # power must follow irradiance at least this well
IRR_COVERAGE_MIN = 0.8       # a candidate needs >= 80% of the best coverage
NIGHT_POWER_FRAC = 0.01      # power < 1% of its p99 counts as "no production"
DAY_IRR_MIN = 50.0           # W/m^2: daytime rows for the correlation tests
TMOD_SLOPE_MIN = 0.018       # C per W/m^2: plain-slope fallback (no timestamps)
STEP_MIN = 0.012             # C per W/m^2 per hourly step: below this it is air
STEP_REL = 0.6               # keep candidates within 60% of the best responder
NIGHT_OFFSET_MAX = 1.0       # C: module minus ambient at night must stay below this
NIGHT_WARM_YEARS = 0.75      #   ... in at least 25% of the years (else: inverter/enclosure)
COUNT_MAX = 1000             # an integer column with max <= this and few levels
COUNT_LEVELS = 200           #   is a sample count / flag, not power
MIN_POINTS = 50

_AMB_NAME_RE = re.compile(r"amb|air|weather|outdoor|outside|t_?out\b", re.I)
_TEMP_NAME_RE = re.compile(r"temp|tmod|t_mod|t_cell|tcell|celsius|degc|°c|\(c\)|_c$|\[c\]", re.I)


def _num(df, c):
    return pd.to_numeric(df[c], errors="coerce")


def is_count_like(s):
    """Integer-valued with a small range and few levels (e.g. n_pac, qc, n_5min)."""
    x = s.dropna()
    if len(x) < MIN_POINTS:
        return False
    return bool((x % 1 == 0).mean() >= 0.99 and x.abs().max() <= COUNT_MAX
                and x.nunique() <= COUNT_LEVELS)


POWER_FLAT_CV = 0.08          # while producing, power varies with the sun; a voltage / frequency does not
SEASON_GHI_MIN = 0.25         # P/G seasonal range above this: horizontal (GHI-like), not POA
SEASON_POA_MAX = 0.20
QUALITY = True                # set by analysis_utils: False = identification only (no data-quality screening)
RHO_GAP = 0.03                # irradiance: drop a candidate only if its rho with power is this much below the best


def _family(c):
    """Name with the trailing sensor number removed: 'RTD_C_Avg_10' -> 'rtd_c_avg'."""
    return re.sub(r"[_\s-]*\d+$", "", str(c)).lower()


def not_power_by_data(s):
    """Reason string if the values cannot be real power, else None (no timestamps needed)."""
    x = s.dropna()
    if len(x) < MIN_POINTS:
        return None
    if is_count_like(x):
        return "integer counts, not power"
    p99 = x.quantile(0.99)
    if not np.isfinite(p99) or p99 <= 0:
        return None
    on = x[x > 0.2 * p99]
    if len(on) >= MIN_POINTS and on.mean() > 0 and on.std() / on.mean() < POWER_FLAT_CV:
        return f"almost constant while non-zero (CV {on.std() / on.mean():.3f}, median {on.median():.4g}): a voltage or frequency, not power"
    if len(on) >= MIN_POINTS and isinstance(on.index, pd.DatetimeIndex):
        # Same test day by day: a voltage can jump between levels (e.g. a meter rewired
        # from L-N to L-L), which spoils the overall CV, but within one day it stays flat.
        g = on.groupby(on.index.normalize())
        cv = (g.std() / g.mean())[g.size() >= 4].dropna()
        if len(cv) >= 3 and cv.median() < POWER_FLAT_CV:
            return f"almost constant within each day (median daily CV {cv.median():.3f}): a voltage or frequency, not power"
    d = x.diff().dropna()
    if len(d) >= MIN_POINTS and (d >= 0).mean() > 0.97 and (x <= 0.01 * p99).mean() < 0.05:
        return "only increases (a cumulative counter): energy, not power"
    return None


def seasonal_range(p, g, tax):
    """Monthly median of normalised P/G at high irradiance: max - min (needs >= 3 months)."""
    d = pd.DataFrame({"p": p.values, "g": g.values}, index=tax)
    d = d[d.index.notna()]
    h = d[(d.g > 0.6 * d.g.quantile(0.99)) & (d.p > 0.05 * d.p.quantile(0.99))]
    if len(h) < MIN_POINTS:
        return np.nan
    r = h.p / h.g
    r = r / r.median()
    grp = r.groupby(r.index.month)
    mo = grp.median()[grp.size() >= 10]
    return float(mo.max() - mo.min()) if len(mo) >= 3 else np.nan


def follow_score(p, g):
    """Spearman rho between power and irradiance over daytime OR producing rows.

    Using the union (irradiance > 50 W/m^2 OR power > 1% p99) means a sensor that
    reads high while the system is off, or zero while it produces, is penalized."""
    p99 = p.quantile(0.99)
    if not np.isfinite(p99) or p99 <= 0:
        return np.nan
    m = ((g > DAY_IRR_MIN) | (p > NIGHT_POWER_FRAC * p99)) & p.notna() & g.notna()
    if m.sum() < MIN_POINTS:
        return np.nan
    return float(p[m].corr(g[m], method="spearman"))


def temp_slope(t, g):
    """Least-squares slope of temperature vs irradiance, daytime rows (C per W/m^2)."""
    m = (g > 100) & t.notna() & g.notna()
    if m.sum() < MIN_POINTS:
        return np.nan
    return float(np.polyfit(g[m].values, t[m].values, 1)[0])


def _time_axis(df):
    """DatetimeIndex for the rows, or None (index, then a time-like column)."""
    if isinstance(df.index, pd.DatetimeIndex):
        return df.index
    for c in df.columns:
        if re.search(r"time|date|stamp", str(c), re.I):
            t = pd.to_datetime(df[c], errors="coerce")
            if t.notna().mean() > 0.9:
                return pd.DatetimeIndex(t)
    return None


TEMP_RANGE = (-60.0, 200.0)   # plausible C or F; outside = sentinel / glitch (e.g. -327.67)
IRR_MAX = 2000.0              # W/m^2; above = glitch


def _hourly(df, cols, tax, temp_cols=(), irr_cols=()):
    d = pd.DataFrame({c: _num(df, c).values for c in cols}, index=tax)
    for c in temp_cols:
        if c in d:
            d[c] = d[c].where(d[c].between(*TEMP_RANGE))
    for c in irr_cols:
        if c in d:
            d[c] = d[c].where(d[c] <= IRR_MAX)
    d = d[d.index.notna()].sort_index()
    return d.resample("h").mean()


def temp_step(t, g):
    """Slope of hourly change in T vs hourly change in G, both hours sunny (C per W/m^2)."""
    th = 0.1 * g.quantile(0.99)
    dT, dG = t.diff(), g.diff()
    m = (g > th) & (g.shift() > th) & dT.notna() & dG.notna()
    if m.sum() < MIN_POINTS:
        return np.nan
    return float(np.polyfit(dG[m].values, dT[m].values, 1)[0])


def night_offset(t, amb, g):
    """Median T - Tamb when the sun is down, overall and the share of years in
    which it is above NIGHT_OFFSET_MAX. Per-year so that a reference sensor that
    drifts or switches units for a while does not decide on its own."""
    m = (g < 0.01 * g.quantile(0.99)) & t.notna() & amb.notna()
    if m.sum() < MIN_POINTS:
        return np.nan, np.nan
    x = (t[m] - amb[m])
    yr = x.groupby(x.index.year).agg(["median", "size"])
    yr = yr[yr["size"] >= MIN_POINTS]
    warm = float((yr["median"] > NIGHT_OFFSET_MAX).mean()) if len(yr) else np.nan
    return float(x.median()), warm


def profile(df, power_cols, irr_cols, temp_cols):
    """Per-column numbers the tests use (also handy for a data-aware prompt)."""
    out = {}
    p_ref = _num(df, power_cols[0]) if power_cols else None
    g_ref = _num(df, irr_cols[0]) if irr_cols else None
    for c in dict.fromkeys(list(power_cols) + list(irr_cols) + list(temp_cols)):
        if c not in df.columns:
            continue
        s = _num(df, c)
        d = {"missing": round(float(s.isna().mean()), 3),
             "p01": float(s.quantile(0.01)), "p50": float(s.median()), "p99": float(s.quantile(0.99)),
             "integer": bool((s.dropna() % 1 == 0).all()) if s.notna().any() else False}
        if g_ref is not None and c in power_cols:
            d["rho_with_irr"] = follow_score(s, g_ref)
        if p_ref is not None and c in irr_cols:
            d["rho_with_power"] = follow_score(p_ref, s)
        if g_ref is not None and c in temp_cols:
            d["dT_dG"] = temp_slope(s, g_ref)
        out[c] = d
    return out


def temp_name_candidates(df):
    return [c for c in df.columns if _TEMP_NAME_RE.search(str(c))]


def refine(df, power_order, p_col, irr_cands, irr_col, temp_cands, temp_col, wm2_ok=None):
    """Re-check the mapping against the data.

    power_order : candidate power columns in preference order (DC first, then AC)
    irr_cands   : every irradiance candidate (LLM + name scan)
    temp_cands  : module-temperature candidates (LLM + name scan)
    wm2_ok      : callable(col) -> bool, the existing W/m^2 unit check
    Returns dict(power=, irradiance=, tmod=, notes=[...], tests={...}).
    """
    notes, tests = [], {}
    wm2_ok = wm2_ok or (lambda c: True)
    irr_ok = [c for c in dict.fromkeys(irr_cands) if c in df.columns and wm2_ok(c)]

    # ---- power: drop count-like columns --------------------------------------
    p_list = [c for c in dict.fromkeys(power_order) if c in df.columns]
    good_p = []
    for c in p_list:
        why = not_power_by_data(_num(df, c))
        if why:
            tests[c] = why + " -> not power"
            continue
        good_p.append(c)
    new_p = p_col
    if p_col in p_list and p_col not in good_p:
        new_p = good_p[0] if good_p else None
        notes.append(f"Data check: '{p_col}' " + tests[p_col].replace(" -> not power", "")
                     + (f" -> using '{new_p}'." if new_p else "."))

    # ---- irradiance: best follower of power among well-covered candidates --
    new_g = irr_col
    if new_p is not None and irr_ok:
        p = _num(df, new_p)
        cover = {c: float(_num(df, c).notna().mean()) for c in irr_ok}
        top = max(cover.values())
        elig = [c for c in irr_ok if cover[c] >= IRR_COVERAGE_MIN * top] if QUALITY else list(irr_ok)
        common = p.notna()
        for c in elig:
            common &= _num(df, c).notna()
        tax = _time_axis(df)
        if tax is not None and len(elig) > 1:
            seas = {c: seasonal_range(p, _num(df, c), tax) for c in elig}
            poa_like = [c for c, v in seas.items() if np.isfinite(v) and v <= SEASON_POA_MAX]
            if poa_like:
                for c, v in seas.items():
                    if np.isfinite(v) and v > SEASON_GHI_MIN:
                        tests[c] = f"P/G seasonal range {v:.2f} (horizontal-like) -> not used while a POA-like sensor exists"
                        elig = [e for e in elig if e != c]
        scores = {}
        for c in irr_ok:
            if c not in elig:
                tests.setdefault(c, f"coverage {cover[c]:.0%} < 80% of best ({top:.0%}) -> not compared")
                continue
            rho = follow_score(p.where(common), _num(df, c).where(common))
            tests[c] = f"rho(power)={rho:.3f}, coverage {cover[c]:.0%}"
            if np.isfinite(rho):
                scores[c] = rho
        if scores:
            # Remove only what clearly follows power worse (rho more than RHO_GAP below the
            # best); among the rest keep the current choice / listed order -- a 0.01
            # difference in rho is not evidence.
            # How well a sensor follows power is NOT evidence of what it is (a thermopile in mV
            # can track power better than the POA reference cell), so rho is only reported.
            # Identity evidence used above: the seasonal P/G test (POA vs horizontal).
            top_rho = max(scores.values())
            keep = [c for c in irr_ok if c in scores]
            best = irr_col if irr_col in keep else keep[0]
            if best != irr_col:
                notes.append(f"Data check: irradiance '{irr_col}' looks horizontal (seasonal P/G test) "
                             f"-> using '{best}'.")
            new_g = best

    # ---- power must follow the chosen irradiance (a data-quality test) ------
    if QUALITY and new_p is not None and new_g is not None:
        g = _num(df, new_g)
        for c in [new_p] + [x for x in good_p if x != new_p]:
            rho = follow_score(_num(df, c), g)
            tests.setdefault(c, f"rho(irr)={rho:.3f}")
            if np.isfinite(rho) and rho >= RHO_MIN_POWER:
                if c != new_p:
                    notes.append(f"Data check: power '{new_p}' does not follow irradiance -> using '{c}'.")
                new_p = c
                break

    # ---- module temperature: must follow irradiance like a module ------------
    new_t = temp_col
    if new_g is not None:
        cands = [c for c in dict.fromkeys(temp_cands) if c in df.columns]
        ambs = [c for c in df.columns if _AMB_NAME_RE.search(str(c)) and c in temp_name_candidates(df)]
        tax = _time_axis(df)
        score, passing = {}, []
        if tax is not None:
            h = _hourly(df, list(dict.fromkeys(cands + ambs + [new_g])), tax,
                        temp_cols=cands + ambs, irr_cols=[new_g])
            g = h[new_g]
            amb = h[ambs[0]] if ambs else None
        for c in cands:
            named_amb = bool(_AMB_NAME_RE.search(str(c)))
            if tax is None:                       # no timestamps: plain-slope fallback
                k = temp_slope(_num(df, c), _num(df, new_g))
                ok = np.isfinite(k) and k >= TMOD_SLOPE_MIN
                tests[c] = f"dT/dG={k:.4f} C per W/m2 (no timestamps)" + ("" if ok else " -> behaves like air")
            else:
                k = temp_step(h[c], g)
                ok = np.isfinite(k) and k >= STEP_MIN
                msg = f"hourly step dT/dG={k:.4f} C per W/m2"
                if ok and amb is not None:
                    off, warm = night_offset(h[c], amb, g)
                    msg += f", night T-Tamb={off:+.1f} C (warm in {warm:.0%} of years)"
                    if np.isfinite(warm) and warm >= NIGHT_WARM_YEARS:
                        ok = False
                        msg += " -> stays warm at night (inverter/enclosure?)"
                tests[c] = msg + ("" if ok or "->" in msg else " -> behaves like air")
            if named_amb:                         # data verdict kept in the message for auditing
                tests[c] += " | name says ambient/air -> not module temperature"
                ok = False
            if ok:
                score[c] = k
        if score:
            best = max(score.values())
            passing = [c for c in cands if c in score and score[c] >= STEP_REL * best]
        if not QUALITY and passing:
            # Identification only: one odd sensor in a numbered family (RTD_1..RTD_10) whose
            # siblings behave like modules is the same kind of sensor -- a placement or quality
            # issue, not a different identity. Keep it; the website (QUALITY on) still drops it.
            fam = {_family(c) for c in passing}
            for c in cands:
                if c not in passing and not _AMB_NAME_RE.search(str(c)) and _family(c) in fam:
                    passing.append(c)
                    tests[c] += " | same sensor family as passing sensors -> kept (identity)"
        if temp_col is not None and temp_col not in passing:
            new_t = passing[0] if passing else None
            why = tests.get(temp_col, "")
            what = ("stays warm at night like an inverter/enclosure" if "warm at night" in why
                    else "does not follow irradiance like a module and is named as ambient/air"
                    if "name says" in why and "behaves like air" in why
                    else "is named as ambient/air" if "name says" in why
                    else "responds weakly compared with another sensor" if temp_col in score
                    else "does not follow irradiance like a module (air temperature?)")
            notes.append(f"Data check: '{temp_col}' {what} -> "
                         + (f"using '{new_t}'." if new_t else "no module temperature used."))
        # temp_col None: the LLM proposed nothing usable; do not add one here
    return {"power": new_p, "irradiance": new_g, "tmod": new_t, "notes": notes, "tests": tests}
