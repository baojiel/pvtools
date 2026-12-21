"""Extra filters (Step 2): filters that are applied only when the data show they
are needed, on top of the mandatory filters (physical ranges, time alignment,
clipping, clear sky, low irradiance / P-G floor, IQR outliers).

A fixed rule proposes each extra filter from evidence taken on lightly cleaned
data, BEFORE the mandatory filters remove anything (a check that runs after them
finds nothing: the snow days and shaded points are already gone, yet the ones
that survive still bias the rate). The LLM reads the same evidence and keeps or
changes each proposal; the rule's proposal is used when the LLM is off or fails.
Blind: no rate is ever shown to the LLM.

  snow / frost days   daily PR below 0.8 x its 31-day median on a cold day
                      (module temperature minimum <= 2 C); rule: on when there
                      are at least 3 such days (one odd day is not snow)
  low sun elevation   drop points with the sun below 10 (or 20) deg when the
                      lowest-sun bin of the points the mandatory filters KEEP is
                      clearly low (median < 0.92, >= 100 points). Judged after the
                      mandatory filters: before them every record looks shaded,
                      because low-light points are always a little low
  fault periods       outages and partial outages that RECOVER, at most 90 days,
                      from two detectors; a drop that does not recover is never
                      excluded (it may be degradation or a component change)

Only numpy / pandas here, so the module can be tested without the app.
"""
import hashlib
import json
import re
import threading
import time

import numpy as np
import pandas as pd

MIN_G = 50.0            # W/m2: "lightly cleaned" view keeps daylight points above this
SNOW_REL = 0.8          # low day: PR below 0.8 x 31-day median
SNOW_TMOD = 2.0         # cold day: module temperature minimum <= 2 C
SNOW_MIN_DAYS = 3       # rule turns the snow filter on from this many cold low days
ELEV_LOW = 0.92         # a sun-elevation bin this low (relative PR) is shaded
ELEV_MIN_PTS = 100
ELEV_BINS = [0, 10, 20, 30, 45, 90]
OUTAGE_REL = 0.8        # outage detector: 7-day median PR below 0.8 ...
OUTAGE_DAYS = 7         # ... for at least 7 days
DIP_THR = 0.07          # dip detector: 14-day median of the season-free residual below -7 % ...
DIP_DAYS = 10           # ... for at least 10 days
FAULT_MAX_DAYS = 90     # longer than this is not a short fault
RECOVER_DAYS = 45       # days after a window used to judge recovery
MAX_SHIFT_DAYS = 30     # the LLM may move a window's ends this far
MIN_DAILY = 150         # daily values needed to run the check
ELEV_CHOICES = (10, 15, 20)


# ----------------------------------------------------------------------------
# evidence
# ----------------------------------------------------------------------------
def _num(s):
    return pd.to_numeric(s, errors="coerce").astype(float)


def _day_key(index):
    idx = index.tz_localize(None) if getattr(index, "tz", None) is not None else index
    return idx.normalize()


def daily_minimal(df, irra, norm="norm"):
    """Insolation-weighted daily normalised power on daylight points (G > 50)."""
    g, n = _num(df[irra]), _num(df[norm])
    ok = (np.isfinite(g) & np.isfinite(n) & (g > MIN_G)).to_numpy()
    day = _day_key(df.index)[ok]
    gg, nn = g.to_numpy()[ok], n.to_numpy()[ok]
    t = pd.DataFrame({"g": gg, "w": gg * nn}, index=day)
    grp = t.groupby(level=0)
    d = grp["w"].sum() / grp["g"].sum()
    d = d[(grp.size() >= 2) & np.isfinite(d) & (d > 0)]
    d.index = pd.DatetimeIndex(d.index)
    return d


def _rel_roll(rel):
    full = rel.asfreq("D")
    return (full / full.rolling(31, center=True, min_periods=10).median()).reindex(rel.index)


def tmod_daily_min(df, tmod):
    if not tmod or tmod not in df:
        return None
    t = _num(df[tmod])
    t = t.where((t > -50) & (t < 100))
    if t.notna().mean() < 0.5:
        return None
    s = t.groupby(_day_key(df.index)).min()
    s.index = pd.DatetimeIndex(s.index)
    return s


def snow_evidence(rel, tmin):
    if tmin is None:
        return dict(available=False, note="No module temperature: the snow / frost check needs it",
                    days=[], n=0)
    rr = _rel_roll(rel)
    cold = tmin.reindex(rel.index) <= SNOW_TMOD
    low = rr < SNOW_REL
    days = rel.index[(low & cold.fillna(False)).to_numpy()]
    n_low = int(low.sum())
    by_month = pd.Series(1, index=days).groupby(days.month).sum().to_dict() if len(days) else {}
    rows = [dict(date=str(d.date()), rel_pr=round(float(rr[d]), 2),
                 tmod_min=round(float(tmin.get(d, np.nan)), 1)) for d in days[:40]]
    # runs of consecutive snow days
    runs = 0
    if len(days):
        runs = int((np.diff(days.values).astype("timedelta64[D]").astype(int) > 3).sum() + 1)
    return dict(available=True, n=int(len(days)), days=[str(d.date()) for d in days],
                low_pr_days_total=n_low, cold_days_total=int(cold.sum()),
                by_month={int(k): int(v) for k, v in by_month.items()},
                episodes=runs, winters=sorted({int(d.year if d.month > 6 else d.year - 1) for d in days}),
                sample=rows)


# --- sun elevation ------------------------------------------------------------
def _hours(index):
    idx = index.tz_localize(None) if getattr(index, "tz", None) is not None else index
    return (idx.hour + idx.minute / 60.0 + idx.second / 3600.0).to_numpy(float), idx


def _declination(doy):
    return np.radians(23.44) * np.sin(2 * np.pi * (284 + doy) / 365.0)


def solar_noon(index, g):
    """Solar noon on the record's own clock: median over bright days of the
    irradiance-weighted mean hour (the record was already aligned to solar time)."""
    h, idx = _hours(index)
    gg = np.clip(np.nan_to_num(_num(pd.Series(g, index=index)).to_numpy()), 0, None)
    day = idx.normalize()
    t = pd.DataFrame({"g": gg, "gh": gg * h}, index=day)
    grp = t.groupby(level=0)
    c = (grp["gh"].sum() / grp["g"].sum())[grp["g"].max() > 300]
    return float(c.median()) if len(c) >= 20 else None


def estimate_latitude(index, g):
    """Best fit over a few irradiance thresholds (records differ in how they
    report night and dawn). Returns (lat, fit_error_h) or (None, why)."""
    best, why = None, "no fit"
    for thr in (10.0, 20.0, 30.0, 50.0):
        lat, err = _latitude_at(index, g, thr)
        if lat is None:
            why = err
            continue
        if best is None or err < best[1]:
            best = (lat, err)
    return best if best is not None else (None, why)


def _latitude_at(index, g, thr=20.0):
    """Latitude from the length of the day the irradiance sensor sees (sunrise and
    sunset found where the irradiance crosses `thr`, interpolated between samples).
    Returns (lat, fit_error_h) or (None, why)."""
    h, idx = _hours(index)
    gg = _num(pd.Series(g, index=index)).to_numpy()
    if len(h) < 1000:
        return None, "too little data"
    step = np.nanmedian(np.diff(idx.asi8)) / 3.6e12
    if not np.isfinite(step) or step > 1.01:
        return None, "sampling coarser than hourly"
    day = idx.normalize().asi8
    same_prev = np.r_[False, day[1:] == day[:-1]]
    same_next = np.r_[day[:-1] == day[1:], False]
    up = same_prev & (gg > thr) & (np.r_[np.inf, gg[:-1]] <= thr)
    dn = same_next & (gg > thr) & (np.r_[gg[1:], np.inf] <= thr)
    i = np.where(up)[0]
    rise = h[i - 1] + (thr - gg[i - 1]) / (gg[i] - gg[i - 1]) * (h[i] - h[i - 1])
    j = np.where(dn)[0]
    sset = h[j] + (gg[j] - thr) / (gg[j] - gg[j + 1]) * (h[j + 1] - h[j])
    r = pd.Series(rise, index=day[i]).groupby(level=0).min()
    s = pd.Series(sset, index=day[j]).groupby(level=0).max()
    dl = (s - r).dropna()
    dl = dl[(dl > 3) & (dl < 22)]
    if len(dl) < 100:
        return None, "too few days with a clear sunrise and sunset"
    dates = pd.DatetimeIndex(dl.index)
    m = dl.groupby(dates.month).median()
    if len(m) < 6:
        return None, "less than six months of day lengths"
    doy = np.array([pd.Timestamp(2001, k, 15).dayofyear for k in m.index], float)
    dec = _declination(doy)
    # hemisphere from which half of the year has the longer days; then fit only the
    # half when the sun rises in front of a tilted, equator-facing sensor (in the
    # other half it rises behind it and the sensor sees the day start late)
    north = m.reindex([5, 6, 7]).mean() > m.reindex([11, 12, 1]).mean()
    winter = (dec <= np.radians(5)) if north else (dec >= np.radians(-5))
    if winter.sum() >= 4:
        m, dec = m[winter], dec[winter]
    best = (np.inf, None)
    for h0 in (-2.0, 0.0, 2.0, 4.0, 6.0):
        for lat in np.arange(-66, 66.01, 0.5):
            p = np.radians(lat)
            c = (np.sin(np.radians(h0)) - np.sin(p) * np.sin(dec)) / (np.cos(p) * np.cos(dec))
            dlt = 2 * np.degrees(np.arccos(np.clip(c, -1, 1))) / 15.0
            e = float(np.median(np.abs(dlt - m.to_numpy())))
            if e < best[0]:
                best = (e, lat)
    if best[0] > 0.6:
        return None, f"day lengths do not fit a latitude (error {best[0]:.2f} h)"
    return float(best[1]), round(best[0], 2)


def sun_elevation(index, lat, noon):
    h, idx = _hours(index)
    H = np.radians((h - noon) * 15.0)
    dec = _declination(idx.dayofyear.to_numpy(float))
    p = np.radians(lat)
    return np.degrees(np.arcsin(np.clip(np.sin(p) * np.sin(dec) + np.cos(p) * np.cos(dec) * np.cos(H), -1, 1)))


def elevation_table(elev, norm, sel):
    e, n = elev[sel], norm[sel]
    ok = np.isfinite(e) & np.isfinite(n)
    e, n = e[ok], n[ok]
    if len(n) < 200:
        return []
    rel = n / np.median(n)
    out = []
    for a, z in zip(ELEV_BINS[:-1], ELEV_BINS[1:]):
        m = (e > a) & (e <= z)
        out.append(dict(bin=f"{a}-{z}", n=int(m.sum()),
                        median=round(float(np.median(rel[m])), 3) if m.sum() else None))
    return out


def elevation_rule(table):
    b = {r["bin"]: r for r in table}
    b0, b1 = b.get("0-10"), b.get("10-20")
    ok = lambda r: r and r["n"] >= ELEV_MIN_PTS and r["median"] is not None and r["median"] < ELEV_LOW
    th = None
    if ok(b0):
        th = 10
        if ok(b1):
            th = 20
    return th


# --- fault periods --------------------------------------------------------------
def outage_windows(rel):
    full = rel.asfreq("D")
    roll = full.rolling(7, center=True, min_periods=4).median().reindex(rel.index)
    low = (roll < OUTAGE_REL).astype(int)
    grp = (low.diff() != 0).cumsum()
    out = []
    for _, g in rel[low == 1].groupby(grp[low == 1]):
        if len(g) < OUTAGE_DAYS:
            continue
        a, z = g.index.min(), g.index.max()
        aft = rel[(rel.index > z) & (rel.index <= z + pd.Timedelta(days=RECOVER_DAYS))]
        bef = rel[(rel.index < a) & (rel.index >= a - pd.Timedelta(days=RECOVER_DAYS))]
        out.append(dict(kind="outage", start=str(a.date()), end=str(z.date()), n_days=int(len(g)),
                        level_pct=round(100 * (float(g.median()) - 1), 1),
                        before_pct=round(100 * (float(bef.median()) - 1), 1) if len(bef) else None,
                        after_pct=round(100 * (float(aft.median()) - 1), 1) if len(aft) else None,
                        recovers=bool(len(aft) and aft.median() > 0.9)))
    return out


def season_residual(rel):
    """Daily PR with the trend (median year-on-year change) and the seasonal cycle
    (median of the same +-15 calendar days in the OTHER years) removed."""
    lr = np.log(rel.clip(lower=0.05))
    t = (rel.index - rel.index[0]).days.to_numpy() / 365.25
    nxt = lr.reindex(rel.index + pd.Timedelta(days=365), method="nearest", tolerance=pd.Timedelta(days=4))
    yo = (nxt.to_numpy() - lr.to_numpy())
    yo = yo[np.isfinite(yo)]
    slope = float(np.median(yo)) if len(yo) > 50 else 0.0
    det = lr.to_numpy() - slope * t
    det = det - np.median(det)
    doy, yr = rel.index.dayofyear.to_numpy(), rel.index.year.to_numpy()
    clim = np.full(len(det), np.nan)
    for y in np.unique(yr):
        other = yr != y
        if other.sum() < 100:
            continue
        dv, vv = doy[other], det[other]
        for k in np.where(yr == y)[0]:
            near = np.abs(((dv - doy[k]) + 182) % 365 - 182) <= 15
            if near.sum() >= 8:
                clim[k] = np.median(vv[near])
    return pd.Series(np.exp(det - clim) - 1, index=rel.index)


def dip_windows(rel):
    if (rel.index.max() - rel.index.min()).days < 2 * 365 - 30:
        return []
    res = season_residual(rel)
    full = res.asfreq("D")
    roll = full.rolling(14, center=True, min_periods=7).median().reindex(res.index)
    low = (roll < -DIP_THR).astype(int)
    grp = (low.diff() != 0).cumsum()
    out = []
    for _, g in res[low == 1].groupby(grp[low == 1]):
        if len(g) < DIP_DAYS:
            continue
        a, z = g.index.min(), g.index.max()
        aft = res[(res.index > z) & (res.index <= z + pd.Timedelta(days=RECOVER_DAYS))]
        bef = res[(res.index < a) & (res.index >= a - pd.Timedelta(days=RECOVER_DAYS))]
        out.append(dict(kind="dip", start=str(a.date()), end=str(z.date()), n_days=int(len(g)),
                        level_pct=round(100 * float(g.median()), 1),
                        before_pct=round(100 * float(bef.median()), 1) if len(bef) else None,
                        after_pct=round(100 * float(aft.median()), 1) if len(aft) else None,
                        recovers=bool(len(aft) and aft.median() > -0.03)))
    return out


def _cal_days(w):
    return (pd.Timestamp(w["end"]) - pd.Timestamp(w["start"])).days + 1


def fault_candidates(rel, snow_days=()):
    """Outage and dip windows, overlapping ones merged; each with the rule's verdict."""
    ws = sorted(outage_windows(rel) + dip_windows(rel), key=lambda w: w["start"])
    merged = []
    for w in ws:
        if merged and pd.Timestamp(w["start"]) <= pd.Timestamp(merged[-1]["end"]) + pd.Timedelta(days=1):
            m = merged[-1]
            if w["end"] > m["end"]:
                m["end"] = w["end"]
            m["kinds"] = sorted(set(m["kinds"]) | {w["kind"]})
            m["recovers"] = m["recovers"] and w["recovers"]
            m["level_pct"] = min(m["level_pct"], w["level_pct"])
            m["after_pct"] = w["after_pct"] if w["after_pct"] is not None else m["after_pct"]
        else:
            merged.append(dict(w, kinds=[w["kind"]]))
    snow = set(pd.DatetimeIndex(list(snow_days))) if len(snow_days) else set()
    for m in merged:
        m.pop("kind", None)
        dr = pd.date_range(m["start"], m["end"], freq="D")
        m["days"] = int(len(dr))
        m["n_days"] = int(rel.index.isin(dr).sum())
        m["snow_share"] = round(len(snow & set(dr)) / max(len(dr), 1), 2)
        why = []
        if not m["recovers"]:
            why.append("does not recover")
        if m["days"] > FAULT_MAX_DAYS:
            why.append(f"longer than {FAULT_MAX_DAYS} days")
        if m["snow_share"] >= 0.5:
            why.append("mostly suspected snow days")
        m["rule"] = "exclude" if not why else "keep"
        m["rule_reason"] = "recovers within the window" if not why else "; ".join(why)
    return merged


def year_month_table(rel):
    t = rel.groupby([rel.index.year, rel.index.month]).median().unstack()
    return {int(y): [None if not np.isfinite(v) else round(float(v), 2) for v in
                     t.loc[y].reindex(range(1, 13)).to_numpy()] for y in t.index}


# ----------------------------------------------------------------------------
# LLM
# ----------------------------------------------------------------------------
SYSTEM_PROMPT = """You decide the EXTRA filters of a degradation-rate analysis of one photovoltaic (PV) system.
The mandatory filters (physical ranges, time alignment, clipping, clear sky, low irradiance and power-to-irradiance floor, IQR outliers) are fixed and you cannot change them.
You never see the degradation rate. Never choose an option to make a rate higher or lower, and do not use any rate you know for this system.
PR below is the daily performance ratio relative to its median (1.0 = typical), on lightly cleaned data before the mandatory filters.
A fixed rule has proposed each extra filter. Keep the rule's choice unless the evidence shows it is wrong; when you change it, say which number shows it.

1. snow_or_frost: "on" drops the listed candidate days (PR below 0.8 x its 31-day median on a day with module temperature at or below 2 C).
   On: several such days, in winter, short episodes that recover within days, usually in more than one winter.
   Off: a single odd day, or low days that look like an equipment fault (long run, no link to cold).
2. min_sun_elevation: null, 10, 15 or 20 (degrees). Drops points with the sun lower than that.
   Use it when PR at low sun is clearly below the rest (shading by rows, trees or the horizon): the lowest bin well below about 0.92 with enough points.
   Do not use it for the normal small loss at steep incidence (bins about 0.93 to 1.0). A low-sun loss seen in one year only is a fault, not a reason for this filter.
3. fault_periods: windows to exclude, each one taken from the candidate list (you may move its ends by up to 30 days to fit the evidence).
   Exclude only faults that recover: outages, partial outages, snow cover. Never exclude a drop that does not recover: it may be degradation or a component change; write it in caution instead.

Answer with one JSON object and nothing else:
{"snow_or_frost": "on" or "off", "min_sun_elevation": null or 10 or 15 or 20, "fault_periods": [["YYYY-MM-DD", "YYYY-MM-DD"], ...],
 "reason": {"snow_or_frost": "...", "min_sun_elevation": "...", "fault_periods": "..."}, "caution": "..." or ""}
Each reason is one short sentence that cites a number from the evidence."""


def build_user_prompt(ev):
    e = dict(record=ev["record"], years=ev["years"], has_module_temperature=ev["has_tmod"],
             median_daily_pr_year_by_month=ev["year_month"],
             snow_or_frost=dict(ev["snow"], days=None, rule=ev["rule"]["snow"]),
             sun_elevation=dict(ev["elevation"], rule=ev["rule"]["elevation"]),
             fault_candidates=[{k: w[k] for k in ("start", "end", "days", "kinds", "level_pct", "before_pct",
                                                   "after_pct", "recovers", "snow_share", "rule", "rule_reason")}
                               for w in ev["faults"]])
    e["snow_or_frost"].pop("days", None)
    return "Evidence (JSON):\n" + json.dumps(e, default=str)


def parse_llm_answer(text, ev):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    snow = str(obj.get("snow_or_frost", "")).lower()
    if snow not in ("on", "off"):
        return None
    if snow == "on" and not ev["snow"].get("n"):
        snow = "off"
    el = obj.get("min_sun_elevation")
    if isinstance(el, str):
        el = None if el.lower() in ("null", "none", "") else el
    try:
        el = None if el is None else int(float(el))
    except Exception:
        return None
    if el is not None and el not in ELEV_CHOICES:
        return None
    if el is not None and not ev["elevation"].get("available"):
        el = None
    fp = obj.get("fault_periods") or []
    if not isinstance(fp, list):
        return None
    wins = []
    for w in fp:
        try:
            a, z = pd.Timestamp(str(w[0])[:10]), pd.Timestamp(str(w[1])[:10])
        except Exception:
            return None
        if z < a:
            return None
        ok = False
        for c in ev["faults"]:
            ca, cz = pd.Timestamp(c["start"]), pd.Timestamp(c["end"])
            if abs((a - ca).days) <= MAX_SHIFT_DAYS and abs((z - cz).days) <= MAX_SHIFT_DAYS:
                ok = True
                break
        if not ok:                      # not one of the candidates: do not trust the reply
            return None
        wins.append([str(a.date()), str(z.date())])
    why = obj.get("reason") or {}
    if not isinstance(why, dict):
        why = {"all": str(why)}
    clean = lambda s: str(s or "").strip()[:400]
    return dict(snow=snow, elevation=el, faults=wins,
                reason={k: clean(why.get(k)) for k in ("snow_or_frost", "min_sun_elevation", "fault_periods")},
                caution=clean(obj.get("caution")))


_CACHE = {}
_CACHE_LOCK = threading.Lock()


def llm_decide(ev, llm):
    """`llm(messages) -> (text, model_name)`. Cached on the evidence, so the same
    record gets the same verdict on every Apply and in both modes."""
    user = build_user_prompt(ev)
    key = hashlib.sha1((SYSTEM_PROMPT + user).encode()).hexdigest()
    with _CACHE_LOCK:
        if key in _CACHE:
            return _CACHE[key]
    text, model = llm([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}])
    parsed = parse_llm_answer(text, ev)
    if parsed is None:
        return None
    parsed["model"] = model
    with _CACHE_LOCK:
        if len(_CACHE) > 500:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = parsed
    return parsed


# ----------------------------------------------------------------------------
# main entry
# ----------------------------------------------------------------------------
def evidence(df, irra, tmod=None, kept=None, lat=None, geo=None):
    """Evidence for the three extra filters. `df` is the frame after the basic
    ranges, time alignment and clipping, with a `norm` column; `kept` the
    positional mask of points the mandatory filters keep. `geo`: optional
    one-column frame of irradiance at full resolution (before downsizing), for
    the latitude estimate from the day length."""
    t0 = time.perf_counter()
    d = daily_minimal(df, irra)
    if len(d) < MIN_DAILY:
        return None, f"Only {len(d)} days with daylight data: extra filters not checked"
    rel = d / d.median()
    tmin = tmod_daily_min(df, tmod)
    snow = snow_evidence(rel, tmin)
    # sun elevation
    g = _num(df[irra]).to_numpy()
    norm = _num(df["norm"]).to_numpy()
    step_h = float(np.nanmedian(np.diff(df.index.asi8))) / 3.6e12 if len(df) > 1 else np.nan
    coarse = not np.isfinite(step_h) or step_h > 2.01   # block means up to 2 h still show low sun
    lat_src = "site coordinates" if lat is not None else None
    if coarse:
        lat, lat_why = None, None
    elif lat is None:
        gi, gg = (geo.index, _num(geo.iloc[:, 0]).to_numpy()) if geo is not None and len(geo) else (df.index, g)
        lat, err = estimate_latitude(gi, gg)
        lat_src = (f"estimated from day length (fit error {err} h)" if lat is not None else None)
        lat_why = err if lat is None else None
    else:
        lat_why = None
    noon = solar_noon(df.index, g)
    elev = None
    el_ev = dict(available=False)
    if lat is not None and noon is not None:
        elev = sun_elevation(df.index, lat, noon)
        light = np.isfinite(g) & (g > MIN_G)
        kept_m = np.asarray(kept, bool) if kept is not None else light
        el_ev = dict(available=True, latitude=round(float(lat), 1), latitude_source=lat_src,
                     solar_noon_h=round(noon, 2),
                     light_cleaning=elevation_table(elev, norm, light),
                     after_mandatory=elevation_table(elev, norm, kept_m))
    elif coarse:
        el_ev["note"] = (f"Sun elevation not checked: readings are {step_h:.1f} h apart "
                         "(after downsizing), too coarse to tell low sun from the rest")
    else:
        el_ev["note"] = ("Sun elevation not checked: " +
                         (lat_why or "the solar noon could not be found") +
                         "; give the site coordinates in the clear-sky settings")
    faults = fault_candidates(rel, snow.get("days") or [])
    lasting = [w for w in faults if not w["recovers"]]
    ev = dict(record=[str(rel.index.min().date()), str(rel.index.max().date())],
              years=round((rel.index.max() - rel.index.min()).days / 365.25, 1),
              has_tmod=tmin is not None, year_month=year_month_table(rel),
              snow=snow, elevation=el_ev, faults=faults, lasting_drops=len(lasting))
    ev["rule"] = dict(
        snow="on" if snow.get("n", 0) >= SNOW_MIN_DAYS else "off",
        elevation=elevation_rule(el_ev.get("after_mandatory") or []) if el_ev.get("available") else None,
        faults=[[w["start"], w["end"]] for w in faults if w["rule"] == "exclude"])
    ev["secs_evidence"] = round(time.perf_counter() - t0, 2)
    return ev, elev


def decide(ev, llm=None):
    """Auto decision: the LLM's verdict, or the rule's when there is no LLM or it fails."""
    rule = ev["rule"]
    dec = dict(snow=rule["snow"], elevation=rule["elevation"], faults=[list(w) for w in rule["faults"]],
               reason={}, caution="", decided_by="rule", note=None)
    if llm is not None:
        try:
            r = llm_decide(ev, llm)
        except Exception as e:
            r = None
            dec["note"] = f"LLM check failed ({type(e).__name__}); fixed rule used"
        if r is not None:
            dec.update(snow=r["snow"], elevation=r["elevation"], faults=r["faults"],
                       reason=r["reason"], caution=r["caution"], decided_by=f"llm:{r['model']}")
        elif not dec["note"]:
            dec["note"] = "LLM answer not usable; fixed rule used"
    return dec


def resolve(ev, dec, overrides=None):
    """Apply the user's settings (Advanced mode): auto keeps the decision."""
    o = overrides or {}
    out = dict(snow=dec["snow"], elevation=dec["elevation"], faults=[list(w) for w in dec["faults"]],
               set_by={"snow": "auto", "elevation": "auto", "faults": "auto"})
    s = o.get("snow", "auto")
    if s in ("on", "off"):
        out["snow"] = "on" if (s == "on" and ev["snow"].get("n")) else "off"
        out["set_by"]["snow"] = "hand"
    e = o.get("elevation", "auto")
    if e not in (None, "auto"):
        out["elevation"] = None if e == "off" else int(e)
        if not ev["elevation"].get("available"):
            out["elevation"] = None
        out["set_by"]["elevation"] = "hand"
    f = o.get("faults", "auto")
    if f == "off":
        out["faults"], out["set_by"]["faults"] = [], "hand"
    elif f == "on":
        out["faults"] = [[w["start"], w["end"]] for w in ev["faults"] if w["recovers"]]
        out["set_by"]["faults"] = "hand"
    return out


def removal_masks(index, elev, ev, final, kept):
    """Positional masks over `index` of KEPT points each extra filter removes
    (each point charged to the first filter that removes it)."""
    kept = np.asarray(kept, bool).copy()
    day = _day_key(index)
    out = {}
    if final["snow"] == "on" and ev["snow"].get("days"):
        m = kept & np.asarray(day.isin(pd.DatetimeIndex(ev["snow"]["days"])), bool)
        out["snow"] = m
        kept &= ~m
    if final["elevation"] is not None and elev is not None:
        m = kept & (np.nan_to_num(elev, nan=90.0) < float(final["elevation"]))
        out["elevation"] = m
        kept &= ~m
    if final["faults"]:
        inw = np.zeros(len(index), bool)
        for a, z in final["faults"]:
            inw |= np.asarray((day >= pd.Timestamp(a)) & (day <= pd.Timestamp(z)), bool)
        m = kept & inw
        out["faults"] = m
        kept &= ~m
    return out, kept


def run(df, irra, tmod=None, kept=None, lat=None, llm=None, overrides=None, geo=None):
    """Evidence -> auto decision -> user settings -> masks. Returns (info, masks,
    kept_after). `info` is JSON-safe for a dcc.Store; None when not checked."""
    t0 = time.perf_counter()
    ev, elev = evidence(df, irra, tmod, kept, lat, geo)
    if ev is None:
        return dict(checked=False, note=elev), {}, np.asarray(kept, bool)
    dec = decide(ev, llm)
    final = resolve(ev, dec, overrides)
    masks, after = removal_masks(df.index, elev, ev, final, kept)
    info = dict(checked=True, evidence=ev, auto=dec, final=final,
                removed={k: int(v.sum()) for k, v in masks.items()},
                secs=round(time.perf_counter() - t0, 2))
    return info, masks, after


# ----------------------------------------------------------------------------
# values: suggest them (rules or LLM), then apply whatever the user has set
# ----------------------------------------------------------------------------
def default_values():
    return {"snow": {"enabled": False, "rel": SNOW_REL, "tmod": SNOW_TMOD},
            "elevation": {"enabled": False, "deg": 10},
            "faults": {"enabled": False, "periods": []}}


def suggest(df, irra, tmod=None, kept=None, lat=None, llm=None, geo=None):
    """Suggested values for the three extra filters. Returns (values, info);
    values is None when the record could not be checked (info["note"] says why).
    info: suggested_by ("rules" or "llm:<model>"), reasons, caution, note, evidence."""
    ev, elev = evidence(df, irra, tmod, kept, lat, geo)
    if ev is None:
        return None, {"note": elev}
    dec = decide(ev, llm)
    vals = default_values()
    vals["snow"]["enabled"] = dec["snow"] == "on"
    vals["elevation"]["enabled"] = dec["elevation"] is not None
    if dec["elevation"] is not None:
        vals["elevation"]["deg"] = int(dec["elevation"])
    vals["faults"]["enabled"] = bool(dec["faults"])
    vals["faults"]["periods"] = [list(w) for w in dec["faults"]]
    by = "rules" if dec["decided_by"] == "rule" else dec["decided_by"]
    return vals, {"suggested_by": by, "reasons": dec.get("reason") or {}, "caution": dec.get("caution"),
                  "note": dec.get("note"), "evidence": ev}


def _num_or(v, default):
    try:
        v = float(v)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def apply_values(df, irra, tmod, kept, values, lat=None, geo=None):
    """Masks of the KEPT points each enabled extra filter removes, with the
    values given (typed by the user or suggested). Returns (info, masks, kept_after);
    info is JSON-safe and holds what the code export needs to replay it."""
    kept = np.asarray(kept, bool).copy()
    vals = values or default_values()
    day = _day_key(df.index)
    masks, notes = {}, []
    info = {"checked": True, "values": vals, "removed": {}, "notes": notes,
            "snow_days": [], "latitude": None, "solar_noon_h": None}
    s = vals.get("snow") or {}
    if s.get("enabled"):
        tmin = tmod_daily_min(df, tmod)
        if tmin is None:
            notes.append("Snow / frost days not applied: needs a module temperature column")
        else:
            d = daily_minimal(df, irra)
            if len(d) >= 30:
                rel = d / d.median()
                rr = _rel_roll(rel)
                cold = (tmin.reindex(rel.index) <= _num_or(s.get("tmod"), SNOW_TMOD)).fillna(False)
                days = rel.index[((rr < _num_or(s.get("rel"), SNOW_REL)) & cold).to_numpy()]
                info["snow_days"] = [str(x.date()) for x in days]
                m = kept & np.asarray(day.isin(days), bool)
                masks["snow"] = m
                kept &= ~m
    e = vals.get("elevation") or {}
    if e.get("enabled"):
        deg = _num_or(e.get("deg"), None)
        g = _num(df[irra]).to_numpy()
        if lat is None:
            gi, gg = (geo.index, _num(geo.iloc[:, 0]).to_numpy()) if geo is not None and len(geo) else (df.index, g)
            lat, why = estimate_latitude(gi, gg)
            if lat is None:
                notes.append(f"Low sun elevation not applied: the latitude could not be worked out ({why}); "
                             "give the site coordinates in the clear-sky settings")
        noon = solar_noon(df.index, g)
        if deg is None:
            notes.append("Low sun elevation not applied: no angle given")
        elif lat is not None and noon is not None:
            elev = sun_elevation(df.index, lat, noon)
            info["latitude"], info["solar_noon_h"] = round(float(lat), 2), round(float(noon), 3)
            m = kept & (np.nan_to_num(elev, nan=90.0) < deg)
            masks["elevation"] = m
            kept &= ~m
        elif lat is not None:
            notes.append("Low sun elevation not applied: the solar noon could not be found")
    f = vals.get("faults") or {}
    if f.get("enabled") and f.get("periods"):
        inw = np.zeros(len(df), bool)
        for a, z in f["periods"]:
            inw |= np.asarray((day >= pd.Timestamp(a)) & (day <= pd.Timestamp(z)), bool)
        m = kept & inw
        masks["faults"] = m
        kept &= ~m
    info["removed"] = {k: int(v.sum()) for k, v in masks.items()}
    return info, masks, kept


_DATE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def parse_periods(text):
    """'2018-02-14 to 2018-03-08' (one per line; a single date = one day) ->
    ([[start, end], ...], [bad lines])."""
    out, bad = [], []
    for line in str(text or "").splitlines():
        if not line.strip():
            continue
        ds = _DATE.findall(line)
        try:
            a = pd.Timestamp(ds[0])
            z = pd.Timestamp(ds[1]) if len(ds) > 1 else a
        except Exception:
            bad.append(line.strip())
            continue
        if z < a:
            a, z = z, a
        out.append([str(a.date()), str(z.date())])
    return out, bad


def format_periods(periods):
    return "\n".join(f"{a} to {z}" for a, z in periods or [])
