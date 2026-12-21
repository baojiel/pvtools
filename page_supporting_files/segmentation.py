"""Data correction (Step 1): does the record have to be split into segments?

Two reasons to cut a record, each part then gets its own rate:
  * a long stretch without data (GAP_SPLIT_DAYS or more with no production
    reading): what happened during it is unknown (repairs, replaced parts,
    a moved sensor), so the two sides are not one series. Cut by fixed rule.
  * a permanent level shift in the normalised power (modules or an inverter
    swapped, a re-stringing, a sensor recalibration, a capacity change). That
    is not degradation and a rate fitted across it is wrong.

    find_gaps()        stretches without production data (fixed rule, always cut)
    daily_pr()         light cleaning + daily irradiance-weighted performance ratio
    find_candidates()  scan for abrupt, lasting level shifts (fixed rule)
    llm_decide()       the LLM reads the evidence for each candidate and picks
                       which of them (if any) to cut at; it cannot add a date
    rule_decide()      the same decision by fixed thresholds, used when the LLM
                       is switched off or fails
    detect()           runs all of it; returns a JSON-safe dict for the dcc.Store
    slice_segment()    rows of a frame that belong to one segment

Only numpy / pandas here, so the module can be tested without the app.
"""
import hashlib
import json
import re
import threading
import time

import numpy as np
import pandas as pd

GAMMA = -0.004           # same fixed temperature coefficient as the pipeline
HALF_WINDOW = 60         # days on each side of a tested date
MIN_SIDE = 20            # daily values needed on each side
MAX_REACH = 150          # a side may reach this far to collect them
GAP_DAYS = 20            # a hole longer than this is closed up before the scan
MIN_STEP = 0.02          # candidate: |step| of at least 2 % of the level ...
MIN_SNR = 5.0            # ... and at least 5 standard errors
RULE_STEP = 0.025        # rule decision (no LLM): at least 2.5 % ...
RULE_SNR = 6.0           # ... and 6 standard errors
RULE_ABRUPT_SNR = 3.0    # ... and still 3 when a local trend is allowed (abrupt, not a ramp)
# A step the rule accepts with this much margin is cut by the rule itself; the
# LLM is asked only about the rest (it once argued a clear repair step away).
STRONG_SNR = 12.0
STRONG_ABRUPT_SNR = 4.0
STRONG_LASTING = 0.8     # long_run_step at least 0.8 x step
RULE_STEP_UNCHECKED = 0.04   # ... 4 % when the season cannot be checked (< 2 yr)
# Size limits that neither the rule nor the LLM can overturn (rules v3, Baojie 2026-12-17):
MIN_STEP_PCT = 2.5       # any step under 2.5 % is not cut
UP_MIN_PCT = 4.0         # an upward step under 4 % is not cut
DOWN_KEEP_PCT = 10.0     # a downward step under 10 % that lasts is not cut: power lost in one jump
                         # (failed string, diode, module) is performance loss and stays in the rate ...
REPAIR_DAYS = 730        # ... unless it is repaired: an upward step of at least half its size within 2 years
POTENTIAL_MIN_PCT = 4.0  # a lasting downward step of 4-10 % that passes every other check is not cut but
                         # returned as a "potential level shift" (drawn on the charts, can be cut by hand)
REVERT_DAYS = 120        # an equally clear opposite step within this many days = a temporary dip
MIN_SEASON_YEARS = 2.0   # record length needed to remove the seasonal pattern
MIN_SEGMENT_DAYS = 90    # same floor the app uses before it fits any rate
MAX_BREAKS = 3           # level shifts kept at most (gaps are not counted)
GAP_SPLIT_DAYS = 90      # no production data for this long: cut (same cutoff as the app's record-gap rule)
GAP_NEAR_DAYS = 45       # a level-shift candidate this close to a gap is the gap itself
MIN_DAILY_POINTS = 150   # days with a usable value needed to run the check


# ----------------------------------------------------------------------------
# 0. long stretches without data
# ----------------------------------------------------------------------------
def data_days(df, mapped):
    """Days with at least one production reading (power above 1 % of its p99).
    Irradiance is not needed: a gap in the irradiance sensor alone is not a
    gap in the system's record."""
    pk = (mapped or {}).get("DC Power")
    if not pk or pk not in df.columns:
        return pd.DatetimeIndex([])
    idx = _time_index(df, mapped)
    p = _num(df[pk]).to_numpy(dtype=float)
    ok = np.isfinite(p) & ~pd.isna(idx)
    if not ok.any():
        return pd.DatetimeIndex([])
    p99 = float(np.nanpercentile(p[ok], 99))
    on = ok & (p > 0.01 * p99) if p99 > 0 else ok
    return pd.DatetimeIndex(np.unique(idx[on].normalize()))


def find_gaps(days, min_days=GAP_SPLIT_DAYS):
    """Stretches of at least `min_days` days without production data, between
    two days that have data: [{last, resume, days}] (last = last day before
    the gap, resume = first day after it)."""
    if len(days) < 2:
        return []
    d = np.diff(days.values).astype("timedelta64[D]").astype(int) - 1
    return [{"last": days[i].strftime("%Y-%m-%d"), "resume": days[i + 1].strftime("%Y-%m-%d"),
             "days": int(d[i])} for i in np.where(d >= min_days)[0]]


# ----------------------------------------------------------------------------
# 1. daily performance ratio
# ----------------------------------------------------------------------------
def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _time_index(df, mapped):
    tk = (mapped or {}).get("Time")
    if tk and tk != "__index__" and tk in df.columns:
        idx = pd.to_datetime(df[tk], errors="coerce")
    else:
        idx = pd.to_datetime(df.index, errors="coerce")
    idx = pd.DatetimeIndex(idx)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx


def daily_pr(df, mapped, gamma=GAMMA):
    """Daily irradiance-weighted performance ratio, scaled to a median of 1.

    Deliberately light cleaning (this runs before the filters of Step 2):
    upper half of the irradiance range only (clearer conditions, less scatter),
    power > 0, ratio within 0.3-1.7 of its median.
    Returns (series indexed by day, info dict)."""
    mapped = mapped or {}
    pk, gk, tk = mapped.get("DC Power"), mapped.get("Irradiance"), mapped.get("Module temperature")
    info = {"temperature_corrected": False}
    if not pk or not gk or pk not in df.columns or gk not in df.columns:
        return pd.Series(dtype=float), dict(info, why="power or irradiance column missing")
    idx = _time_index(df, mapped)
    p = _num(df[pk]).to_numpy(dtype=float)
    g = _num(df[gk]).to_numpy(dtype=float)
    ok = np.isfinite(p) & np.isfinite(g) & (g > 0) & (p > 0) & ~pd.isna(idx)
    if ok.sum() < 200:
        return pd.Series(dtype=float), dict(info, why="too few daytime readings")
    g98 = float(np.nanpercentile(g[ok], 98))
    gmin = float(np.clip(0.5 * g98, 200.0, 600.0))
    ok &= (g >= gmin) & (g <= 1.3 * g98)
    corr = np.ones(len(p))
    if tk and tk in df.columns:
        t = _num(df[tk]).to_numpy(dtype=float)
        t_ok = np.isfinite(t) & (t > -40) & (t < 100)
        # All rows or none: correcting one part of a record and not the other
        # would create a step by itself. With a usable temperature on at least
        # 80 % of the rows the rest are dropped; below that nothing is corrected.
        if ok.sum() and (t_ok & ok).sum() >= 0.80 * ok.sum():
            ok &= t_ok
            corr = 1.0 + gamma * (np.where(t_ok, t, 25.0) - 25.0)
            info["temperature_corrected"] = True
    ok &= corr > 0.5
    if ok.sum() < 200:
        return pd.Series(dtype=float), dict(info, why="too few daytime readings")
    pc = p / corr
    ratio = pc / g
    med = float(np.median(ratio[ok]))
    if not np.isfinite(med) or med <= 0:
        return pd.Series(dtype=float), dict(info, why="power / irradiance ratio not usable")
    ok &= (ratio > 0.3 * med) & (ratio < 1.7 * med)
    day = idx[ok].normalize()
    grp = pd.DataFrame({"pc": pc[ok], "g": g[ok]}, index=day).groupby(level=0)
    n = grp.size()
    s = grp["pc"].sum() / grp["g"].sum()
    s = s[n >= 2].dropna()
    if len(s) == 0:
        return pd.Series(dtype=float), dict(info, why="no day with enough readings")
    s = s / float(s.median())
    info.update(irradiance_min=round(gmin), n_days=int(len(s)))
    return s.sort_index(), info


# ----------------------------------------------------------------------------
# 2. candidates: abrupt, lasting level shifts
# ----------------------------------------------------------------------------
def _clean(s):
    """log of the daily series without single-day outliers (15-day running median +- 4 MAD)."""
    y = np.log(s.clip(lower=1e-6))
    med = y.rolling(15, center=True, min_periods=3).median()
    r = y - med
    mad = 1.4826 * float(np.median(np.abs(r - np.median(r)))) or 1e-6
    return y[np.abs(r) <= 4 * mad]


def _compressed_days(idx):
    """Day count with every hole longer than GAP_DAYS closed up to one day, and
    the length of the hole in front of each day."""
    d = np.asarray((idx - idx[0]).days, dtype=float)
    step = np.diff(d, prepend=d[0])
    gap = np.where(step > GAP_DAYS, step, 0.0)
    return np.cumsum(np.where(step > GAP_DAYS, 1.0, step)), gap


def _scan(days, y, half=HALF_WINDOW, min_side=MIN_SIDE, slope=True):
    """Step s(t0) and its standard error for every day t0, from the fit
    y = a + b (t - t0) + s [t >= t0] on the days within +- half. The linear
    term absorbs the seasonal drift across the window; with slope=False (season
    already removed) it is left out, which halves the standard error."""
    n = len(days)
    s = np.full(n, np.nan)
    se = np.full(n, np.nan)
    # Each side: the days within `half`; where data are sparse (winter at high
    # latitude) the side is widened, up to MAX_REACH days, until it holds
    # min_side values.
    lo = np.searchsorted(days, days - half, "left")
    hi = np.searchsorted(days, days + half, "right")
    lo_far = np.searchsorted(days, days - MAX_REACH, "left")
    hi_far = np.searchsorted(days, days + MAX_REACH, "right")
    for i in range(n):
        a = min(lo[i], max(i - min_side, lo_far[i]))
        b = max(hi[i], min(i + min_side, hi_far[i]))
        if i - a < min_side or b - i < min_side:
            continue
        t = days[a:b] - days[i]
        v = y[a:b]
        h = (t >= 0).astype(float)
        X = np.column_stack([np.ones(b - a), t, h] if slope else [np.ones(b - a), h])
        try:
            cov = np.linalg.inv(X.T @ X)
        except np.linalg.LinAlgError:
            continue
        coef = cov @ (X.T @ v)
        res = v - X @ coef
        sig = 1.4826 * np.median(np.abs(res - np.median(res)))
        s[i] = coef[-1]
        se[i] = max(sig, 1e-4) * np.sqrt(cov[-1, -1])
    return s, se


def _autocorr_inflation(y):
    """sqrt((1 + rho) / (1 - rho)) from the lag-1 autocorrelation of the daily
    residuals: neighbouring days are not independent, so the plain standard
    error is too small."""
    r = (y - y.rolling(31, center=True, min_periods=5).median()).dropna()
    if len(r) < 60:
        return 1.5
    a = r.to_numpy()
    consec = np.diff(np.asarray((r.index - r.index[0]).days)) == 1
    if consec.sum() < 30:
        return 1.5
    x0, x1 = a[:-1][consec], a[1:][consec]
    rho = float(np.clip(np.corrcoef(x0, x1)[0, 1], 0.0, 0.7)) if np.std(x0) > 0 and np.std(x1) > 0 else 0.3
    return float(np.sqrt((1 + rho) / (1 - rho)))


def _deseasonalize(y):
    """y minus its day-of-year pattern (median over the years of y minus a
    one-year running median, +- 15 days). None when the record is under
    MIN_SEASON_YEARS or a third of the calendar is covered by one year only."""
    idx = y.index
    if (idx[-1] - idx[0]).days < MIN_SEASON_YEARS * 365.25:
        return None
    level = y.rolling("365D", center=True, min_periods=90).median()
    shape = (y - level).dropna()
    if len(shape) < 200:
        return None
    doy = np.asarray(shape.index.dayofyear, dtype=int)
    yr = np.asarray(shape.index.year, dtype=int)
    v = shape.to_numpy()
    clim = np.full(367, np.nan)
    for d in range(1, 367):
        dist = np.abs(doy - d)
        near = np.minimum(dist, 366 - dist) <= 15
        if near.sum() >= 10 and len(np.unique(yr[near])) >= 2:
            clim[d] = np.median(v[near])
    if np.isnan(clim[1:]).mean() > 1 / 3:
        return None
    c = pd.Series(clim[1:]).interpolate(limit_direction="both")
    c = pd.concat([c, c, c]).rolling(15, center=True, min_periods=1).mean().to_numpy()[366:732]
    return y - c[np.asarray(idx.dayofyear, dtype=int) - 1]


def _pct(x):
    return round(float((np.exp(x) - 1.0) * 100.0), 2)


def find_candidates(daily):
    """Abrupt level shifts in the daily series. Returns (candidates, info); each
    candidate is a dict of evidence, strongest first."""
    info = {"season_removed": False}
    if daily is None or len(daily) < MIN_DAILY_POINTS:
        return [], dict(info, why="too few days with data")
    y = _clean(daily)
    if len(y) < MIN_DAILY_POINTS:
        return [], dict(info, why="too few days with data")
    idx = y.index
    days, gap = _compressed_days(idx)
    infl = _autocorr_inflation(y)
    s_raw, se_raw = _scan(days, y.to_numpy())
    des = _deseasonalize(y)
    if des is not None:
        info["season_removed"] = True
        s, se = _scan(days, des.to_numpy(), slope=False)
        s_ab, se_ab = _scan(days, des.to_numpy())      # same, with a local trend: abruptness
        base = des
    else:
        s, se, base = s_raw, se_raw, y
        s_ab, se_ab = s_raw, se_raw
    snr = np.abs(s) / (se * infl)
    snr_ab = np.abs(s_ab) / (se_ab * infl)
    cal = np.asarray((idx - idx[0]).days, dtype=float)
    span_days = float(cal[-1] - cal[0])
    hit = np.where(np.isfinite(snr) & (np.abs(s) >= MIN_STEP) & (snr >= MIN_SNR))[0]
    picked = []
    for i in hit[np.argsort(-snr[hit])]:
        if all(abs(cal[i] - cal[j]) > 45 for j in picked):
            picked.append(int(i))
    bv = base.to_numpy()
    out = []
    for i in picked:
        s0 = s[i]

        # medians over a window of data days (holes closed up, so a step right
        # after an outage is still compared with the level before the outage)
        def _med(lo, hi):
            m = (days >= days[i] + lo) & (days < days[i] + hi)
            return float(np.median(bv[m])) if m.sum() >= 8 else np.nan

        # an opposite step soon after (or before) = a dip that recovers
        def _opposite(lo, hi):
            m = ((days > days[i] + lo) & (days <= days[i] + hi) & np.isfinite(snr)
                 & (np.sign(s) == -np.sign(s0)) & (np.abs(s) >= 0.6 * abs(s0)) & (snr >= MIN_SNR))
            if not m.any():
                return None
            j = np.where(m)[0][np.argmax(snr[m])]
            return int(abs(days[j] - days[i]))

        # the same calendar date in the other years: a seasonal feature repeats
        other = []
        for k in range(-12, 13):
            if k == 0:
                continue
            m = (np.abs(cal - (cal[i] + 365.25 * k)) <= 20) & np.isfinite(s)
            if m.sum() >= 5:                       # that year has data around the date
                same = np.where(snr[m] >= 3, s[m] * np.sign(s0), 0.0)
                other.append(_pct(np.sign(s0) * float(np.max(same))) if np.max(same) > 0 else 0.0)
        # abruptness: the fit with a local trend, at its clearest within +- 10 days
        near = np.where((np.abs(days - days[i]) <= 10) & np.isfinite(snr_ab) & (np.sign(s_ab) == np.sign(s0)))[0]
        j_ab = int(near[np.argmax(snr_ab[near])]) if len(near) else None
        step60 = _med(0, HALF_WINDOW) - _med(-HALF_WINDOW, 0)
        long_step = _med(30, 210) - _med(-210, -30)
        out.append({
            "date": idx[i].strftime("%Y-%m-%d"),
            "step_pct": _pct(step60) if np.isfinite(step60) else _pct(s0),
            "scan_step_pct": _pct(s0),
            "snr": round(float(snr[i]), 1),
            "abrupt_step_pct": _pct(s_ab[j_ab]) if j_ab is not None else None,
            "abrupt_snr": round(float(snr_ab[j_ab]), 1) if j_ab is not None else None,
            "step_30d_median_pct": _pct(_med(0, 30) - _med(-30, 0)) if np.isfinite(_med(0, 30) - _med(-30, 0)) else None,
            "long_run_step_pct": _pct(long_step) if np.isfinite(long_step) else None,
            "gap_days_before": int(gap[i]),
            "years_before": round(float(cal[i] - cal[0]) / 365.25, 2),
            "years_after": round(float(span_days - cal[i]) / 365.25, 2),
            "reverts_after_days": _opposite(10, REVERT_DAYS),
            "follows_opposite_step_days": _opposite(-REVERT_DAYS, -10),
            "same_date_other_years_pct": other,
            "season_checked": bool(info["season_removed"] or len(other) >= 2),
        })
    for c in out:     # a downward step that a later upward step of at least half its size undoes = a repaired fault
        c["repaired_after_days"] = None
        if c["step_pct"] < 0:
            t = np.datetime64(c["date"])
            later = [int((np.datetime64(u["date"]) - t) / np.timedelta64(1, "D")) for u in out
                     if u["step_pct"] > 0 and abs(u["step_pct"]) >= 0.5 * abs(c["step_pct"])
                     and 0 < (np.datetime64(u["date"]) - t) / np.timedelta64(1, "D") <= REPAIR_DAYS]
            c["repaired_after_days"] = min(later) if later else None
    info.update(noise_pct=round(float(np.nanmedian(se[np.isfinite(se)]) * 100), 2) if np.isfinite(se).any() else None,
                autocorr_inflation=round(infl, 2), n_days=int(len(y)),
                span_years=round(span_days / 365.25, 2))
    return out, info


# ----------------------------------------------------------------------------
# 3. decision
# ----------------------------------------------------------------------------
def _rule_ok(c, keep_down=True):
    """Fixed-threshold verdict for one candidate: (accept, why).
    keep_down=False skips the 10 % downward limit (used to find potential level shifts)."""
    why = _size_no(c, keep_down)
    if why:
        return False, why
    sign = np.sign(c["scan_step_pct"])
    step = abs(c["step_pct"]) / 100.0
    if min(c["years_before"], c["years_after"]) * 365.25 < MIN_SEGMENT_DAYS:
        return False, "too close to the start or end of the record"
    if c.get("reverts_after_days") is not None:
        return False, f"level returns after {c['reverts_after_days']} days (temporary)"
    if c.get("follows_opposite_step_days") is not None:
        return False, "recovery from an earlier dip"
    others = c.get("same_date_other_years_pct") or []
    recur = [o for o in others if np.sign(o) == sign and abs(o) >= 0.5 * abs(c["scan_step_pct"])]
    if recur:
        return False, "a similar change shows at the same date in another year (seasonal)"
    if c["snr"] < RULE_SNR:
        return False, "not clear enough against the day-to-day scatter"
    ab, ab_snr = c.get("abrupt_step_pct"), c.get("abrupt_snr")
    if ab is None or ab_snr is None or np.sign(ab) != sign or ab_snr < RULE_ABRUPT_SNR \
            or abs(ab) < 0.5 * abs(c["step_pct"]):
        return False, "a gradual change over weeks fits as well as a step"
    need = RULE_STEP if c.get("season_checked") else RULE_STEP_UNCHECKED
    if np.sign(c["step_pct"]) != sign or step < need:
        return False, f"smaller than {need * 100:g} %"
    m30 = c.get("step_30d_median_pct")
    if m30 is None or np.sign(m30) != sign or abs(m30) < 0.5 * abs(c["step_pct"]):
        return False, "not confirmed by the 30-day medians on each side"
    lr = c.get("long_run_step_pct")
    if lr is None:
        return False, "too little data on one side to tell whether it lasts"
    if np.sign(lr) != sign or abs(lr) < 0.5 * abs(c["step_pct"]):
        return False, "the level does not stay shifted over the following months"
    if c.get("gap_days_before", 0) > 45 and not c.get("season_checked"):
        return False, "follows a long data gap and the season cannot be checked"
    return True, "abrupt and lasting"


def _size_no(c, keep_down=True):
    """Size limits the LLM cannot overturn (rules v3, 2026-12-17; wrong cuts seen on the website:
    EURAC -2.3 % cut by Haiku against the rule, 1403 -2.8 % and 1422 -3.3 % on records under 2 years,
    Pfaffstaetten -2.5 %)."""
    s_ = c["step_pct"]
    if abs(s_) < MIN_STEP_PCT:
        return f"smaller than {MIN_STEP_PCT:g} % (too small to be a change of equipment)"
    if s_ > 0 and s_ < UP_MIN_PCT:
        return f"upward step smaller than {UP_MIN_PCT:g} %"
    if not c.get("season_checked") and abs(s_) < RULE_STEP_UNCHECKED * 100:
        return (f"smaller than {RULE_STEP_UNCHECKED * 100:g} % and the season cannot be checked "
                "(record under 2 years)")
    if keep_down and s_ < 0 and abs(s_) < DOWN_KEEP_PCT and c.get("repaired_after_days") is None:
        return (f"a downward step smaller than {DOWN_KEEP_PCT:g} % that is not repaired: power lost in one "
                "jump (failed string, diode or module) is performance loss and stays in the rate")
    return None

def hard_no(c):
    """Why this candidate may NOT be cut, whatever the LLM says, or None.
    These are objective facts in the evidence (the level comes back, the change
    recurs every year, it does not last, too close to an end); the LLM only
    weighs the softer ones (how clear, how abrupt, how large)."""
    sign = np.sign(c["scan_step_pct"])
    if min(c["years_before"], c["years_after"]) * 365.25 < MIN_SEGMENT_DAYS:
        return "too close to the start or end of the record"
    if c.get("reverts_after_days") is not None:
        return f"level returns after {c['reverts_after_days']} days (temporary)"
    if c.get("follows_opposite_step_days") is not None:
        return "recovery from an earlier dip"
    others = c.get("same_date_other_years_pct") or []
    if any(np.sign(o) == sign and abs(o) >= 0.5 * abs(c["scan_step_pct"]) for o in others):
        return "a similar change shows at the same date in another year (seasonal)"
    lr = c.get("long_run_step_pct")
    if lr is not None and (np.sign(lr) != np.sign(c["step_pct"]) or abs(lr) < 0.5 * abs(c["step_pct"])):
        return (f"the level does not stay shifted over the following months "
                f"({lr:+.1f} % over 1-7 months against {c['step_pct']:+.1f} % at the step)")
    return _size_no(c)


def _staircase(cands):
    """Two or more clear downward steps and no clear upward one: the system
    loses power in jumps (failing modules, strings, diodes). That is performance
    loss, so the record stays whole."""
    clear = [c for c in cands if c["snr"] >= RULE_SNR and abs(c["step_pct"]) >= RULE_STEP * 100
             and c.get("reverts_after_days") is None and c.get("follows_opposite_step_days") is None]
    down = [c for c in clear if c["step_pct"] < 0]
    return len(down) >= 2 and len(down) == len(clear)


def is_strong(c):
    """Accepted by the rule with a wide margin: cut without asking the LLM."""
    lr = c.get("long_run_step_pct")
    return bool(_rule_ok(c)[0] and c["snr"] >= STRONG_SNR
                and (c.get("abrupt_snr") or 0) >= STRONG_ABRUPT_SNR
                and lr is not None and np.sign(lr) == np.sign(c["step_pct"])
                and abs(lr) >= STRONG_LASTING * abs(c["step_pct"]))


def rule_decide(cands):
    keep = [c for c in cands if _rule_ok(c)[0]][:MAX_BREAKS]
    if keep and all(c["step_pct"] < 0 for c in keep) and _staircase(cands):
        return [], ("Fixed rule: several downward steps and none upward; this looks like power lost "
                    "in jumps (failing parts), which belongs in the rate, so the record is kept whole.")
    dates = sorted(c["date"] for c in keep)
    if dates:
        why = "; ".join(f"{c['date']}: {c['step_pct']:+.1f} % step, {c['snr']:.0f} standard errors"
                        for c in sorted(keep, key=lambda c: c["date"]))
        return dates, "Fixed rule: " + why + "."
    if cands:
        c = cands[0]
        return [], f"Fixed rule: strongest candidate ({c['date']}, {c['step_pct']:+.1f} %) rejected, {_rule_ok(c)[1]}."
    return [], "No abrupt level shift found."


SYSTEM_PROMPT = """You check the record of a photovoltaic (PV) system before its degradation rate is calculated.

The daily performance ratio (power / irradiance, temperature-corrected when a module temperature exists, scaled to a median of 1) was scanned for abrupt level shifts. Long stretches without data (data_gaps_already_cut) and very clear level shifts (level_shifts_already_cut) are cut anyway; do not judge them, but use them as context. Each remaining candidate comes with rule_verdict and rule_reason, the answer of a fixed rule; overturn it only when the evidence clearly says otherwise. You get the evidence for each candidate date. Decide at which candidates, if any, the record must be CUT into separate segments. Each segment then gets its own degradation rate.

Cut at a candidate only when the evidence shows an abrupt and LASTING change of level that is not degradation: modules or an inverter replaced, strings added or removed, a sensor replaced or recalibrated, a change of capacity or wiring.

Do not cut for:
- a staircase: two or more clear downward steps and no upward one. Power lost in jumps (failing modules, strings, bypass diodes) is performance loss and belongs in the rate;
- a seasonal feature: a similar step at the same calendar date in other years (same_date_other_years_pct), or a record too short to check (season_checked false) with only a modest step;
- a temporary dip or bump that recovers within about four months (reverts_after_days or follows_opposite_step_days is set): outage, snow, soiling removed by rain or cleaning. If those fields are null, the level did NOT come back within four months, so the step counts as lasting. A fault that is repaired many months later gives TWO lasting changes (the fault and the repair): cut at both; the part between them is set aside;
- gradual decline, which is the degradation to be measured;
- a step that is small against the scatter (low snr), or one the 30-day medians on each side do not confirm;
- a step that does not last (long_run_step_pct much smaller than step_pct or of opposite sign).

Cutting has a cost: shorter segments give less certain rates, and segments under one year are not analysed at all. Leave marginal cases uncut, but do not leave a clear, lasting step uncut only because it is upward or because it undoes an earlier step.

You may only choose dates from the candidate list, and only candidates with can_cut true. Answer with JSON only:
{"breakpoints": ["YYYY-MM-DD", ...], "reason": "one or two plain sentences naming the evidence"}
Use an empty list when the record should stay whole."""


def _monthly(daily):
    m = daily.resample("MS").median().dropna()
    return {k.strftime("%Y-%m"): round(float(v), 3) for k, v in m.items()}


def build_user_prompt(cands, info, daily, gaps=(), strong=()):
    cands = [dict(c, rule_verdict=_rule_ok(c)[0], rule_reason=_rule_ok(c)[1],
                  can_cut=hard_no(c) is None) for c in cands]
    payload = {
        "data_gaps_already_cut": list(gaps),
        "level_shifts_already_cut": [{"date": c["date"], "step_pct": c["step_pct"], "snr": c["snr"]}
                                     for c in strong],
        "record": {
            "start": daily.index[0].strftime("%Y-%m-%d"),
            "end": daily.index[-1].strftime("%Y-%m-%d"),
            "span_years": info.get("span_years"),
            "days_with_data": info.get("n_days"),
            "temperature_corrected": info.get("temperature_corrected"),
            "seasonal_pattern_removed_before_scan": info.get("season_removed"),
            "typical_step_standard_error_pct": info.get("noise_pct"),
        },
        "field_notes": {
            "step_pct": "median level in the 60 days after minus the 60 days before, percent (negative = drop)",
            "scan_step_pct": "step from the scan fit (level before / after within 60 days)",
            "abrupt_step_pct": "step left when the fit may also use a linear trend across the 120-day window; near zero = a gradual ramp, close to step_pct = abrupt",
            "abrupt_snr": "abrupt_step_pct divided by its standard error; 3 or more means abrupt (a step, not a ramp), under 3 a ramp explains it as well",
            "rule_verdict": "true = the fixed rule would cut here",
            "can_cut": "false = this candidate cannot be cut (the level comes back, the change recurs each year, it does not last, it is under 2.5 % (under 4 % when the season cannot be checked), it is an upward step under 4 %, it is a downward step under 10 % that is not repaired, or it is too close to an end); a cut there is ignored",
            "repaired_after_days": "downward steps only: days until a later upward step of at least half its size (a repaired fault), null if none within 2 years",
            "snr": "step divided by its standard error (autocorrelation included); the scan tests every day, so values under about 6 happen by chance",
            "long_run_step_pct": "level 1-7 months after minus 1-7 months before (seasonal pattern removed when the record allows); null if there is too little data on one side",
            "gap_days_before": "length of the data gap that ends at this date (0 = none)",
            "same_date_other_years_pct": "step found at the same calendar date (+- 20 days) in each other year of the record, 0 = none",
        },
        "candidates": cands,
        "monthly_median_performance_ratio": _monthly(daily),
    }
    return json.dumps(payload, indent=1)


def parse_llm_answer(text, cands):
    """(dates, reason) from the model's reply, or None when it is not usable.
    Only candidate dates are accepted."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    bp = obj.get("breakpoints")
    if not isinstance(bp, list):
        return None
    allowed = {c["date"] for c in cands}
    dates = sorted({str(d)[:10] for d in bp if str(d)[:10] in allowed})
    if len(dates) != len(bp):          # a date that is not a candidate: do not trust the reply
        return None
    return dates[:MAX_BREAKS], str(obj.get("reason") or "").strip()[:600]


_CACHE = {}
_CACHE_LOCK = threading.Lock()


def llm_decide(cands, info, daily, llm, gaps=(), strong=()):
    """Ask the LLM. `llm(messages) -> (text, model_name)`. Returns
    (dates, reason, model) or None. The answer is cached on the evidence, so the
    same record gets the same verdict in Simple and Advanced mode."""
    user = build_user_prompt(cands, info, daily, gaps, strong)
    key = hashlib.sha1((SYSTEM_PROMPT + user).encode()).hexdigest()
    with _CACHE_LOCK:
        if key in _CACHE:
            return _CACHE[key]
    text, model = llm([{"role": "system", "content": SYSTEM_PROMPT},
                       {"role": "user", "content": user}])
    parsed = parse_llm_answer(text, cands)
    if parsed is None:
        return None
    dates, reason = parsed
    by_date = {c["date"]: c for c in cands}
    vetoed = [(d, hard_no(by_date[d])) for d in dates if hard_no(by_date[d])]
    if vetoed:
        dates = [d for d in dates if not hard_no(by_date[d])]
        reason = (reason + " " if reason else "") + "Not cut by the fixed rule's veto: " + "; ".join(
            f"{d} ({why})" for d, why in vetoed) + "."
    out = (dates, reason, model)
    with _CACHE_LOCK:
        if len(_CACHE) > 500:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = out
    return out


# ----------------------------------------------------------------------------
# 4. segments
# ----------------------------------------------------------------------------
def make_segments(start, end, breakpoints, days=None):
    """[{key, label, start, end, years}] for the parts between the breakpoints
    (a part starts ON its breakpoint date). With `days` (days that have data)
    each part is trimmed to its first and last day with data, so a part that
    ends at a gap does not include the gap."""
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    edges = [start] + [pd.Timestamp(b) for b in sorted(breakpoints)] + [end + pd.Timedelta(days=1)]
    segs = []
    for k in range(len(edges) - 1):
        a, b = edges[k], edges[k + 1] - pd.Timedelta(days=1)
        if days is not None and len(days):
            inside = days[(days >= a) & (days <= b)]
            if len(inside):
                a, b = inside[0], inside[-1]
        segs.append({"key": f"seg{k + 1}", "label": f"Segment {k + 1}",
                     "start": a.strftime("%Y-%m-%d"), "end": b.strftime("%Y-%m-%d"),
                     "years": round((b - a).days / 365.25, 2)})
    return segs


def slice_segment(df, seg):
    """Rows of `df` (DatetimeIndex, any time zone) inside one segment."""
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    a = pd.Timestamp(seg["start"])
    b = pd.Timestamp(seg["end"]) + pd.Timedelta(days=1)
    return df[(idx >= a) & (idx < b)]


def detect(df, mapped, llm=None, gamma=GAMMA):
    """Full check. Returns a JSON-safe dict:
        checked      False when the check could not run (see `note`)
        segmented    True when the record is cut
        breakpoints  ["YYYY-MM-DD", ...]   first day of each new segment
        cuts         [{date, kind: "gap"|"shift", days | step_pct}] why each cut
        gaps         long stretches without data (always cut)
        segments     [{key, label, start, end, years}], whole record = one entry
        longest      key of the longest segment
        candidates   evidence for every level-shift candidate (cut or not)
        decided_by   who chose the level shifts: "llm:<model>" | "rule"
        reason       plain-text reason for the level-shift verdict
    """
    t0 = time.perf_counter()
    out = {"checked": False, "segmented": False, "breakpoints": [], "cuts": [], "gaps": [],
           "segments": [], "longest": None, "candidates": [], "potential": [], "decided_by": "none",
           "reason": "", "note": "", "daily": {"x": [], "y": []}, "days": []}
    try:
        days = data_days(df, mapped)
        gaps = find_gaps(days)
        daily, dinfo = daily_pr(df, mapped, gamma=gamma)
    except Exception as e:                       # never block Step 1 on this check
        out["note"] = f"Segment check skipped ({type(e).__name__})"
        return out
    out["gaps"] = gaps
    cands, info = [], dict(dinfo)
    if len(daily) >= MIN_DAILY_POINTS:
        cands, cinfo = find_candidates(daily)
        info.update(cinfo)
    elif not gaps:
        out["note"] = "Segment check skipped: " + (dinfo.get("why") or "too few days with data")
        return out
    else:
        out["note"] = "Level-shift scan skipped: " + (dinfo.get("why") or "too few days with data")

    # A candidate right at a gap compares the levels across the gap: that cut
    # is made anyway, so it is not a level shift to judge.
    def _near_gap(c):
        t = pd.Timestamp(c["date"])
        return any(-GAP_NEAR_DAYS <= (t - pd.Timestamp(g["resume"])).days <= GAP_NEAR_DAYS
                   or 0 <= (pd.Timestamp(g["last"]) - t).days <= GAP_NEAR_DAYS for g in gaps)
    cands = [c for c in cands if not _near_gap(c)]
    out.update(checked=True, candidates=cands, info=info)

    shifts, reason, by = [], ("No abrupt level shift found." if len(daily) >= MIN_DAILY_POINTS else ""), "rule"
    if cands:
        rule_dates, rule_reason = rule_decide(cands)
        shifts, reason = rule_dates, rule_reason
        # very clear steps the rule keeps are cut without asking the LLM
        strong = [c for c in cands if c["date"] in rule_dates and is_strong(c)]
        rest = [c for c in cands if c not in strong]
        strong_txt = ("Clear level shift" + ("s" if len(strong) > 1 else "") + " cut by the fixed rule: "
                      + "; ".join(f"{c['date']} ({c['step_pct']:+.1f} %, {c['snr']:.0f} standard errors)"
                                  for c in strong) + ".") if strong else ""
        if llm is not None and rest:
            try:
                ans = llm_decide(rest, info, daily, llm, gaps, strong)
            except Exception as e:
                ans = None
                out["note"] = f"LLM check failed ({type(e).__name__}); fixed rule used"
            if ans is not None:
                shifts = sorted({c["date"] for c in strong} | set(ans[0]))
                reason = " ".join(x for x in [strong_txt, ans[1] or ""] if x) or rule_reason
                by = f"llm:{ans[2]}"
            elif not out["note"]:
                out["note"] = "LLM reply not usable; fixed rule used"
        elif strong and not rest:
            reason = strong_txt
        out["rule_breakpoints"] = rule_dates
        out["strong_breakpoints"] = [c["date"] for c in strong]

    # Lasting downward steps of 4-10 % that pass every other check are not cut (performance loss)
    # but returned, so the charts can show them and the user can cut them by hand. Not on a staircase.
    if cands and not _staircase(cands):
        out["potential"] = [{"date": c["date"], "step_pct": c["step_pct"]} for c in cands
                            if c["date"] not in shifts and c["step_pct"] < 0
                            and POTENTIAL_MIN_PCT <= abs(c["step_pct"]) < DOWN_KEEP_PCT
                            and c.get("repaired_after_days") is None and _rule_ok(c, keep_down=False)[0]]
    by_date = {c["date"]: c for c in cands}
    cuts = [{"date": g["resume"], "kind": "gap", "days": g["days"], "last": g["last"]} for g in gaps]
    cuts += [{"date": d, "kind": "shift", "step_pct": by_date[d]["step_pct"]} for d in shifts]
    cuts.sort(key=lambda c: c["date"])
    dates = [c["date"] for c in cuts]
    first = days[0] if len(days) else daily.index[0]
    last = days[-1] if len(days) else daily.index[-1]
    segs = make_segments(first, last, dates, days=days if len(days) else None)
    out.update(segmented=bool(dates), breakpoints=dates, cuts=cuts, segments=segs,
               longest=max(segs, key=lambda s: s["years"])["key"],
               decided_by=by, reason=reason, secs=round(time.perf_counter() - t0, 2),
               # for the Step-1 chart and the hand editor (dropped before the
               # result stores, see strip_series)
               daily={"x": [d.strftime("%Y-%m-%d") for d in daily.index],
                      "y": [round(float(v), 4) for v in daily.to_numpy()]},
               days=[d.strftime("%Y-%m-%d") for d in days])
    return out


def strip_series(seg):
    """The check's dict without the daily series and day list (lighter stores)."""
    return {k: v for k, v in (seg or {}).items() if k not in ("daily", "days")} if seg else seg


def segments_from_cuts(base, cuts, decided_by="manual", reason=None):
    """A segmentation dict like detect()'s, for a hand-edited list of cuts.

    base   detect()'s dict for the same record (needs "days")
    cuts   [{"date": "YYYY-MM-DD", "kind": "gap"|"shift"|"manual", ...}]
    """
    days = pd.DatetimeIndex(pd.to_datetime((base or {}).get("days") or [])).sort_values()
    if not len(days):
        raise ValueError("no days with data")
    seen, clean = set(), []
    for c in sorted(cuts or [], key=lambda c: c["date"]):
        d = pd.Timestamp(c["date"]).normalize()
        if d <= days[0] or d > days[-1] or c["date"] in seen:
            continue
        seen.add(c["date"])
        clean.append(dict(c, date=d.strftime("%Y-%m-%d")))
    dates = [c["date"] for c in clean]
    segs = make_segments(days[0], days[-1], dates, days=days)
    out = {k: v for k, v in base.items() if k not in ("daily", "days")}
    # what was changed against the suggestion (the suggestion's own cuts keep
    # their source: the fixed rule for gaps, the LLM or rule for level shifts)
    base_dates = {c["date"] for c in (base.get("cuts") or [])}
    added = [d for d in dates if d not in base_dates]
    removed = sorted(base_dates - set(dates))
    out.update(checked=True, segmented=bool(dates), breakpoints=dates, cuts=clean, segments=segs,
               longest=max(segs, key=lambda s: s["years"])["key"], decided_by=decided_by,
               suggested_by=base.get("decided_by"),
               reason=reason if reason is not None else base.get("reason", ""),
               added_by_hand=added, removed_by_hand=removed,
               edited=bool(added or removed))
    return out
