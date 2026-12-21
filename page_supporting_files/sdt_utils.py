"""
sdt_utils.py
============

Power-only degradation rate with Solar Data Tools (SDT) loss factor analysis.

PV-Copilot's main pipeline normalizes power by plane-of-array irradiance, so it
cannot run on a file without an irradiance column.  SDT estimates the rate from
the power signal alone: daily energy is decomposed into baseline (seasonal),
degradation, soiling, capacity-change and weather terms, and the rate is the
median year-on-year change of the degradation term.

    Miskovich et al., "Solar Data Tools: a Python library for automated analysis
    of unlabeled PV data", J. Open Source Softw. 10(110), 8478 (2025).

Validation (PV-Copilot paper, 23 field systems, power column only, SDT defaults):
mean absolute discrepancy 0.24 %/yr (single fit) against the published rates, versus
0.13 %/yr for the irradiance-based pipeline.  Use it as a fallback.

Install (see requirements_pkg.txt / Dockerfile):
    pip install cvxpy clarabel osqp scs qdldl seaborn
    pip install --no-deps solar-data-tools==2.1.5 sig-decomp qss spcqe

The SDT import is deferred to the first call (it pulls in cvxpy and takes a few
seconds), so importing this module is cheap.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd

SDT_SEED = 0                    # numpy seed for SDT's Monte Carlo interval
SDT_MIN_DAYS = 366              # SDT's rate needs more than one year of days
SDT_VALIDATION_MAD = 0.24       # %/yr, 23 field systems, single fit (paper, SI Table E2)
SDT_REFERENCE = ("Miskovich et al., Solar Data Tools, "
                 "J. Open Source Softw. 10(110), 8478 (2025)")

_PATCHED = False


def _patch_cvxpy():
    """cvxpy >= 1.6 makes a dense n x n copy of a sparse matrix inside its PSD
    check (cvxpy.utilities.linalg.is_diagonal).  For SDT's clipping problem
    n = number of daytime points, so 6 years of hourly data asks for 4.7 GiB
    and the process is killed.  This replacement gives the same answer without
    the dense copy.  Idempotent."""
    global _PATCHED
    if _PATCHED:
        return
    try:
        import scipy.sparse as sp
        import cvxpy.utilities.linalg as _la

        def _is_diagonal(A):
            if sp.issparse(A):
                off = (A - sp.diags_array(A.diagonal()) if hasattr(sp, "diags_array")
                       else A - sp.diags(A.diagonal())).tocsr()
                off.eliminate_zeros()
                return off.nnz == 0 or bool(np.allclose(off.data, 0))
            return bool(np.allclose(A - np.diag(np.diag(A)), 0))

        _la.is_diagonal = _is_diagonal
    except Exception:            # older cvxpy without this function: nothing to patch
        pass
    _PATCHED = True


def sdt_available():
    """(True, version) if solar-data-tools can be imported, else (False, reason)."""
    try:
        import solardatatools
        return True, getattr(solardatatools, "__version__", "")
    except Exception as e:      # pragma: no cover
        return False, f"{type(e).__name__}: {e}"


def sdt_prepare(df, power_key):
    """Hourly-mean power series as a one-column frame named 'power', the input
    SDT gets.  Only the power column (and the DatetimeIndex) is used."""
    if power_key not in df.columns:
        raise KeyError(f"power column {power_key!r} not in the data")
    if not pd.api.types.is_datetime64_any_dtype(df.index):
        raise ValueError("the data needs a datetime index")
    p = pd.to_numeric(df[power_key], errors="coerce")
    p = p[~p.index.isna()].sort_index()
    p = p[~p.index.duplicated()]
    if getattr(p.index, "tz", None) is not None:
        p.index = p.index.tz_localize(None)
    # Hourly means; data that is already coarser (e.g. block-averaged) keeps
    # its own step, so the resample leaves no empty bins between readings.
    step = pd.Series(p.index).diff().median() if len(p) > 2 else pd.Timedelta("1h")
    freq = "1h" if (pd.isna(step) or step <= pd.Timedelta("1h")) \
        else f"{int(round(step.total_seconds() / 60))}min"
    out = p.resample(freq).mean().to_frame("power")
    n_days = int(out["power"].notna().groupby(out.index.normalize()).any().sum())
    if n_days < SDT_MIN_DAYS:
        raise ValueError(f"Solar Data Tools needs more than one year of data; "
                         f"this record has {n_days} days with power.")
    return out


def _stage_wrapper(method, label, pct, progress):
    """Report (label, percent) to `progress`, then run the pipeline step."""
    def _run(*a, **k):
        try:
            progress(label, pct)
        except Exception:
            pass
        return method(*a, **k)
    return _run


def _hook_stages(dh, progress):
    """Report Solar Data Tools' pipeline steps as they start (plain attribute
    assignment on this one DataHandler, so other runs are not affected)."""
    dh.make_data_matrix = _stage_wrapper(dh.make_data_matrix,
                                         "Building the day-by-hour matrix and sunrise/sunset", 8, progress)
    dh.make_filled_data_matrix = _stage_wrapper(dh.make_filled_data_matrix,
                                                "Filling nights and gaps", 30, progress)
    dh.get_daily_scores = _stage_wrapper(dh.get_daily_scores, "Scoring data quality", 38, progress)
    dh.detect_clear_days = _stage_wrapper(dh.detect_clear_days, "Detecting clear days", 46, progress)
    dh.clipping_check = _stage_wrapper(dh.clipping_check, "Checking inverter clipping", 54, progress)
    dh.capacity_clustering = _stage_wrapper(dh.capacity_clustering,
                                            "Detecting capacity changes", 62, progress)
    dh.auto_fix_time_shifts = _stage_wrapper(dh.auto_fix_time_shifts,
                                             "Checking time shifts", 78, progress)


def sdt_pipeline(df, power_key, progress=None):
    """Run SDT's onboarding pipeline (cleaning, data quality, clear days,
    clipping and capacity-change detection).  Returns (DataHandler, summary).
    `progress(label, percent)` is called as each step starts, if given."""
    _patch_cvxpy()
    from solardatatools import DataHandler
    t0 = time.time()
    if progress is not None:
        progress("Reading the power column", 3)
    dfh = sdt_prepare(df, power_key)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dh = DataHandler(dfh)
        if progress is not None:
            _hook_stages(dh, progress)
        dh.run_pipeline(power_col="power", verbose=False)
    flags = dh.daily_flags
    summary = dict(
        n_days=int(dh.num_days),
        years=round(float(dh.num_days) / 365.25, 2),
        start=str(pd.Timestamp(dh.day_index[0]).date()),
        end=str(pd.Timestamp(dh.day_index[-1]).date()),
        quality_score=round(float(dh.data_quality_score), 3),
        clearness_score=round(float(dh.data_clearness_score), 3),
        n_good_days=int(np.sum(flags.no_errors)),
        n_clear_days=int(np.sum(flags.clear)),
        clipping=bool(dh.inverter_clipping),
        time_shifts=bool(dh.time_shifts),
        capacity_changes=bool(dh.capacity_changes),
        tz_correction_h=float(getattr(dh, "tz_correction", 0) or 0),
        pipeline_s=round(time.time() - t0, 1),
    )
    return dh, summary


def sdt_loss_factor(dh, seed=SDT_SEED, progress=None, monte_carlo=False):
    """Run SDT's loss factor analysis on a DataHandler that has run its
    pipeline.  Returns a JSON-serializable dict.

    monte_carlo=False (default): ONE fit at SDT's default settings (quantile
    0.9, soiling stiffness 0.5).  Deterministic and about 2 s.  On PV-Copilot's
    23 validation systems it is also closer to the published rates (mean
    absolute discrepancy 0.24 %/yr) than the Monte Carlo route (0.29).
    monte_carlo=True: SDT's run_loss_factor_analysis, which adds a 95%
    interval from 20-100 refits (1-6 min).  Its reported rate is the refit made
    after the sampling, which inherits a random setting, so it depends on the
    seed.  `progress(n_fits, elapsed_s)` is called after each fit."""
    _patch_cvxpy()
    from solardatatools.algorithms.loss_factor_analysis import LossFactorAnalysis
    t0 = time.time()
    _orig = LossFactorAnalysis.estimate_losses
    count = {"n": 0}

    def _counting(self, *a, **k):
        r = _orig(self, *a, **k)
        count["n"] += 1
        if progress is not None:
            try:
                progress(count["n"], time.time() - t0)
            except Exception:
                pass
        return r

    np.random.seed(seed)
    LossFactorAnalysis.estimate_losses = _counting
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if monte_carlo:
                dh.run_loss_factor_analysis(verbose=False)
                la = dh.loss_analysis
            else:
                la = LossFactorAnalysis(dh.daily_signals.energy,
                                        capacity_change_labels=dh.capacity_analysis.labels,
                                        outage_flags=~dh.daily_flags.no_errors)
                la.estimate_losses()
    finally:
        LossFactorAnalysis.estimate_losses = _orig
    em = np.asarray(la.energy_model, float)          # rows: baseline, degradation, soiling, capacity, weather
    days = pd.DatetimeIndex(dh.day_index)
    use = np.asarray(la.use_ixs, bool)
    energy = np.asarray(la.energy_data, float)
    samples = (la.MC_results["samples"]["deg"].to_numpy(float)
               if monte_carlo and la.MC_results is not None else np.array([]))
    return dict(
        rate=float(la.degradation_rate),
        lb=float(la.degradation_rate_lb) if la.degradation_rate_lb is not None else None,
        ub=float(la.degradation_rate_ub) if la.degradation_rate_ub is not None else None,
        n_mc=int(len(samples)),
        mc_median=float(np.median(samples)) if len(samples) else None,
        monte_carlo=bool(monte_carlo),
        seed=int(seed),
        n_used_days=int(use.sum()),
        soiling_loss_pct=float(la.soiling_percent * 100) if la.soiling_percent is not None else None,
        lfa_s=round(time.time() - t0, 1),
        dates=[d.strftime("%Y-%m-%d") for d in days],
        energy_kwh=[None if not np.isfinite(v) else round(v / 1000.0, 4) for v in energy],
        used=[bool(u) for u in use],
        model_no_weather_kwh=[round(v / 1000.0, 4) for v in np.prod(em[:4], axis=0)],
        degradation=[round(v, 6) for v in em[1]],
        soiling=[round(v, 6) for v in em[2]],
    )


def compute_sdt(df, power_key, seed=SDT_SEED, progress=None):
    """Pipeline + loss factor analysis in one call.  Returns the dict of
    sdt_loss_factor with the pipeline summary under 'summary'."""
    dh, summary = sdt_pipeline(df, power_key)
    res = sdt_loss_factor(dh, seed=seed, progress=progress)
    res["summary"] = summary
    try:
        import solardatatools
        res["sdt_version"] = getattr(solardatatools, "__version__", "")
    except Exception:
        res["sdt_version"] = ""
    return res


# ----------------------------------------------------------------------------- figures
def sdt_figures(res, height=368):
    """Plotly figure of daily energy (kWh when the power column is in W) with
    the Solar Data Tools model without weather and soiling, i.e. baseline x
    degradation x capacity changes.  No title (the page puts a heading above
    it); legend under the plot."""
    import plotly.graph_objects as go
    d = pd.to_datetime(res["dates"])
    e = np.array([np.nan if v is None else v for v in res["energy_kwh"]], float)
    used = np.array(res["used"], bool)
    soil = np.asarray(res["soiling"], float)
    model = np.asarray(res["model_no_weather_kwh"], float) / np.where(soil > 0, soil, 1.0)
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=d[used], y=e[used], mode="markers", name="Daily energy",
                               marker=dict(size=5, color="#9fcaf1", opacity=0.75),
                               hovertemplate="%{y:.3g} kWh<extra></extra>"))
    if (~used).any():
        fig.add_trace(go.Scattergl(x=d[~used], y=e[~used], mode="markers",
                                   name="Day excluded by Solar Data Tools",
                                   marker=dict(size=5, color="#D9CBEA", opacity=0.75),
                                   hovertemplate="%{y:.3g} kWh<extra></extra>"))
    fig.add_trace(go.Scatter(x=d, y=model, mode="lines",
                             name=f"SDT model, seasonal \u00d7 degradation ({res['rate']:+.2f} %/yr)",
                             line=dict(color="#0878c9", width=3),
                             hovertemplate="%{y:.3g} kWh<extra></extra>"))
    fig.update_layout(template="plotly_white", height=height, title=None,
                      margin=dict(l=66, r=24, t=14, b=110),
                      font=dict(family="Arial", size=12, color="#334155"),
                      legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.2, yanchor="top",
                                  bgcolor="rgba(0,0,0,0)"),
                      hovermode="x unified")
    fig.update_yaxes(title_text="Daily energy (kWh)")
    return fig
