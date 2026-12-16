"""Analyses added in response to the JCBI reviews (step 7). Each part writes its own table and skips itself
when that table already exists, so a rerun after a disconnect continues where it stopped.

T9   availability sensitivity: models using only fields that may have been known when the first estimate
     was made (no estimated duration; with and without function points)
T10  random cross-validation scored on the 108 time-ordered test projects, and a size-matched random control
T11  MdMRE differences and range coverage with intervals that allow for time dependence and repeated clients,
     plus an equivalence check at a +/-0.05 MdMRE margin
T12  prediction ranges: misses below and above, widths in hours, including ranges from the new feature sets
T13  80% range coverage by project type and start year
T6b  overrun warning: average precision with the no-skill reference and the historical base-rate predictor
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

import kosmo as K

AV_SETS = {  # feature sets for the availability check
    "F (flags only)": ["D", "P", "c2", "mEO"],
    "S (size, no duration)": K.FEATS["S"],
    "E (estimate + flags)": ["D", "P", "c2", "mEO", "lfe"],
    "H0 (hybrid, no duration)": K.FEATS["S"] + ["lfe"],
}
AV_MODELS = ["OLS", "Huber", "RF", "LightGBM"]
MARGIN = 0.05      # MdMRE difference treated as practically meaningful (authors' choice)
BLOCK = 10         # moving-block length for the time-ordered bootstrap (about sqrt(108))
B = 2000


def _mre(p, a):
    return np.abs(np.asarray(p, float) - a) / a


def _diff_cis(pm, pv, act, groups, rng):
    """MdMRE difference (model minus vendor): iid paired, moving-block (start order) and client-stratified
    bootstrap; 95% intervals, plus the 90% interval used for the equivalence check."""
    n = len(act); mm, mv = _mre(pm, act), _mre(pv, act)
    d0 = np.median(mm) - np.median(mv)
    out = {"diff_MdMRE": d0}
    iid = rng.integers(0, n, (B, n))
    nb = int(np.ceil(n / BLOCK)); starts = rng.integers(0, n, (B, nb))
    blk = ((starts[:, :, None] + np.arange(BLOCK)[None, None, :]) % n).reshape(B, -1)[:, :n]
    strat = np.empty((B, n), int); pos = 0
    for g in np.unique(groups):
        ix = np.where(groups == g)[0]
        strat[:, pos:pos + len(ix)] = ix[rng.integers(0, len(ix), (B, len(ix)))]; pos += len(ix)
    for name, idx in (("iid", iid), ("block", blk), ("client", strat)):
        d = np.median(mm[idx], 1) - np.median(mv[idx], 1)
        out[f"{name}_lo95"], out[f"{name}_hi95"] = np.percentile(d, [2.5, 97.5])
        out[f"{name}_lo90"], out[f"{name}_hi90"] = np.percentile(d, [5, 95])
    widest_lo = min(out["iid_lo90"], out["block_lo90"], out["client_lo90"])
    widest_hi = max(out["iid_hi90"], out["block_hi90"], out["client_hi90"])
    out["within_margin_all_90CIs"] = bool(widest_lo > -MARGIN and widest_hi < MARGIN)
    out["clearly_worse"] = bool(min(out["iid_lo95"], out["block_lo95"], out["client_lo95"]) > 0)
    return out


def r1_availability(df, out):
    """T9: time-ordered accuracy with feature sets that drop estimated duration (and function points)."""
    t, _, p = K._paths(out)
    f = os.path.join(t, "T9_availability.csv"); fp = os.path.join(p, "availability_predictions.csv")
    if K._done(f, fp):
        return pd.read_csv(f)
    X, y = K.design(df); av, test = K.availability(df); act = df.Effort.values[test].astype(float)
    vend = df.FirstEst.values[test].astype(float)
    v_err = np.round(np.abs(np.log(vend / act)), 12)
    P = {"Project": df.Project.values[test], "Actual": act, "Vendor": vend}
    rows = [{"feature_set": "vendor", "model": "Vendor", **K.acc(vend, act)}]
    rng = np.random.default_rng(K.SEED)
    for fs, cols in AV_SETS.items():
        for m in [x for x in AV_MODELS if x in K.model_names()]:
            pr = K.chrono_predict(df, X, y, av, test, cols, m)
            P[f"{m} [{fs.split()[0]}]"] = pr
            e = np.round(np.abs(np.log(pr / act)), 12)
            ci = _diff_cis(pr, vend, act, df.Client.values[test], rng)
            rows.append({"feature_set": fs, "model": m, **K.acc(pr, act),
                         "wilcoxon_p_unadjusted": stats.wilcoxon(e, v_err).pvalue,
                         "rank_biserial": K.rank_biserial_paired(e, v_err),
                         "diff_MdMRE": ci["diff_MdMRE"], "diff_lo95": ci["iid_lo95"], "diff_hi95": ci["iid_hi95"]})
    R = pd.DataFrame(rows); R.to_csv(f, index=False); pd.DataFrame(P).to_csv(fp, index=False)
    return R


def r2_cohort(df, out, reps=5):
    """T10: random 10-fold CV (5 repeats) scored on all 145 projects and on the 108 test projects, and a
    size-matched random control: each test project is predicted from a random set of other projects, past or
    future, of the same size as its time-ordered training set."""
    from sklearn.model_selection import RepeatedKFold
    from joblib import Parallel, delayed
    t, _, _ = K._paths(out)
    f = os.path.join(t, "T10_randomcv_common_cohort.csv")
    if K._done(f):
        return pd.read_csv(f)
    X, y = K.design(df); av, test = K.availability(df); act = df.Effort.values.astype(float)
    test = np.array(test); allp = np.arange(len(df))
    md = lambda p, ix: np.median(_mre(p[ix], act[ix]))
    chrono = pd.read_csv(os.path.join(t, "T2_chronological.csv")).set_index("model")
    rows = [{"model": "Vendor", "feature_set": "baseline", "randomCV_all145": md(df.FirstEst.values.astype(float), allp),
             "randomCV_on108": md(df.FirstEst.values.astype(float), test), "size_matched_on108": np.nan,
             "size_matched_sd": np.nan, "time_ordered_on108": chrono.loc["Vendor", "MdMRE"]}]
    for fs in ["S+D", "H"]:
        for m in K.model_names():
            rkf = RepeatedKFold(n_splits=10, n_repeats=5, random_state=K.SEED); pred = np.zeros((5, len(df)))
            for k, (tr, te) in enumerate(rkf.split(allp)):
                pred[k // 10, te] = np.exp(K._fit_predict(X, y, tr, te, K.FEATS[fs], m, K.SEED + k // 10))

            def one(r, i):
                rng = np.random.default_rng([K.SEED, r, int(df.Project[i])])
                others = np.setdiff1d(allp, [i]); tr = rng.choice(others, len(av[i]), replace=False)
                return np.exp(K._fit_predict(X, y, tr, [i], K.FEATS[fs], m, K.SEED + r)[0])
            sm = []
            for r in range(reps):
                pr = np.array(Parallel(n_jobs=2)(delayed(one)(r, i) for i in test))
                sm.append(np.median(_mre(pr, act[test])))
            rows.append({"model": m, "feature_set": fs,
                         "randomCV_all145": np.mean([md(pred[r], allp) for r in range(5)]),
                         "randomCV_on108": np.mean([md(pred[r], test) for r in range(5)]),
                         "size_matched_on108": np.mean(sm), "size_matched_sd": np.std(sm, ddof=1),
                         "time_ordered_on108": chrono.loc[f"{m} [{fs}]", "MdMRE"]})
    R = pd.DataFrame(rows)
    R["gap_time_order_vs_size_matched"] = R.time_ordered_on108 - R.size_matched_on108
    R["gap_time_order_vs_randomCV_on108"] = R.time_ordered_on108 - R.randomCV_on108
    R.to_csv(f, index=False)
    return R


KEY = ["Vendor bias-corrected", "OLS [H]", "Huber [H]", "RF [H]", "LightGBM [H]", "RF [S+D]", "Huber [S+D]"]


def r3_robust(df, out):
    """T11: MdMRE differences against the vendor with iid, moving-block and client-stratified bootstrap
    intervals, and range coverage with iid (Wilson) and moving-block intervals."""
    t, _, p = K._paths(out)
    f = os.path.join(t, "T11_robust_intervals.csv")
    if K._done(f):
        return pd.read_csv(f)
    P = pd.read_csv(os.path.join(p, "chrono_predictions.csv"))
    av, test = K.availability(df); grp = df.Client.values[test]
    act = P.Actual.values.astype(float); rng = np.random.default_rng(K.SEED); rows = []
    A = pd.read_csv(os.path.join(p, "availability_predictions.csv"))
    for k in KEY + ["Huber [H0]", "RF [H0]"]:
        src = P if k in P.columns else A
        rows.append({"kind": "MdMRE difference vs vendor", "item": k,
                     **_diff_cis(src[k].values, P.Vendor.values, act, grp, rng)})
    C = pd.read_csv(os.path.join(p, "conformal_intervals.csv"))
    C2 = os.path.join(p, "ranges_new_sets.csv")
    if os.path.exists(C2):
        C = pd.concat([C, pd.read_csv(C2)], ignore_index=True)
    for (meth, lev), d in C.groupby(["method", "level"], sort=False):
        cov = d.covered.values.astype(float); n = len(cov)
        nb = int(np.ceil(n / BLOCK)); starts = rng.integers(0, n, (B, nb))
        blk = ((starts[:, :, None] + np.arange(BLOCK)[None, None, :]) % n).reshape(B, -1)[:, :n]
        bc = cov[blk].mean(1) * 100; lo, hi = K.wilson(cov.sum(), n)
        rows.append({"kind": "coverage", "item": f"{meth} | {lev}", "coverage": cov.mean() * 100,
                     "wilson_lo": lo, "wilson_hi": hi,
                     "block_lo95": np.percentile(bc, 2.5), "block_hi95": np.percentile(bc, 97.5)})
    R = pd.DataFrame(rows); R.to_csv(f, index=False)
    return R


def r4_ranges(df, out):
    """Ranges from random forests on the sets without estimated duration (H0 hybrid; S size only), then T12
    with misses below and above every range."""
    from joblib import Parallel, delayed
    t, _, p = K._paths(out)
    f, fc = os.path.join(t, "T12_range_misses.csv"), os.path.join(p, "ranges_new_sets.csv")
    if K._done(f, fc):
        return pd.read_csv(f)
    X, y = K.design(df); av, test = K.availability(df)
    new = {"RF hybrid without duration (H0), jackknife+-after-bootstrap": AV_SETS["H0 (hybrid, no duration)"],
           "RF size-based without duration (S), jackknife+-after-bootstrap": K.FEATS["S"]}
    recs = []
    for name, cols in new.items():
        res = Parallel(n_jobs=2)(delayed(K.rf_jab)(X, y, av[i], i, cols) for i in test)
        for (mu_te, rr, _), i in zip(res, test):
            for alpha in (0.2, 0.1):
                lo, hi = K.jab_interval(mu_te, rr, alpha)
                recs.append({"method": name, "level": int(round((1 - alpha) * 100)), "lo": np.exp(lo), "hi": np.exp(hi),
                             "center": np.exp(np.median(mu_te)), "Project": df.Project[i], "Actual": df.Effort[i],
                             "FirstEst": df.FirstEst[i], "Type": df.TypeG[i], "Year": df.Year[i],
                             "Start": df.Start.dt.date[i]})
    N = pd.DataFrame(recs)
    N["covered"] = (N.lo <= N.Actual) & (N.Actual <= N.hi)
    N["width_ratio"] = N.hi / N.lo; N["width_hours"] = N.hi - N.lo
    N.to_csv(fc, index=False)
    C = pd.concat([pd.read_csv(os.path.join(p, "conformal_intervals.csv")), N], ignore_index=True)
    C["below"] = C.Actual < C.lo; C["above"] = C.Actual > C.hi
    T = C.groupby(["method", "level"], sort=False).agg(
        n=("covered", "size"), covered_n=("covered", "sum"), missed_below=("below", "sum"),
        missed_above=("above", "sum"), median_width_ratio=("width_ratio", "median"),
        median_width_hours=("width_hours", "median")).reset_index()
    T["coverage"] = T.covered_n / T.n * 100
    T.to_csv(f, index=False)
    return T


def r5_type_year(df, out):
    """T13: 80% range coverage by project type and start year (vendor split conformal and RF hybrid)."""
    t, _, p = K._paths(out)
    f = os.path.join(t, "T13_coverage_type_year.csv")
    if K._done(f):
        return pd.read_csv(f)
    C = pd.read_csv(os.path.join(p, "conformal_intervals.csv"))
    C = C[(C.level == 80) & C.method.isin(["Vendor estimate, split conformal", "RF hybrid, jackknife+-after-bootstrap"])]
    T = C.groupby(["method", "Type", "Year"]).covered.agg(n="size", covered_n="sum").reset_index()
    T["coverage"] = T.covered_n / T.n * 100
    T.to_csv(f, index=False)
    return T


def r6_overrun(df, out):
    """T6b: T6 with the precision-recall measure named average precision, the no-skill reference
    (prevalence) and the historical base-rate predictor's scores shown beside each model."""
    t, _, _ = K._paths(out)
    f = os.path.join(t, "T6b_overrun_average_precision.csv")
    if K._done(f):
        return pd.read_csv(f)
    T = pd.read_csv(os.path.join(t, "T6_overrun.csv")).rename(columns={"PR_AUC": "average_precision"})
    T["AP_no_skill"] = T.positives_test / T.n_test
    base = T[T.model == "Base rate"].set_index("threshold")
    T["base_rate_AUC"] = T.threshold.map(base.AUC); T["base_rate_AP"] = T.threshold.map(base.average_precision)
    T["base_rate_Brier"] = T.threshold.map(base.Brier)
    T.to_csv(f, index=False)
    return T


def step7(df, out):
    import time
    for fn in (r1_availability, r4_ranges, r2_cohort, r3_robust, r5_type_year, r6_overrun):
        t0 = time.time(); fn(df, out); print(f"{fn.__name__}: {time.time() - t0:.1f} s", flush=True)
