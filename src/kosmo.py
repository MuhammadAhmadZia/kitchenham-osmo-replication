"""Vendor estimates versus machine learning on the Kitchenham (CSC) dataset.

Reproduces every table and result figure of the study. Each step writes its
outputs to an output folder and is skipped on a rerun when its outputs exist.

Usage (command line):
    python src/kosmo.py --data data/kitchenham.arff --out results --steps 1 2 3a 3b 3c 3d 4 5 7 6
"""
import argparse
import hashlib
import io
import json
import os
import platform
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

SEED = 42
SEEDS = [42, 43, 44, 45, 46]
MIN_TRAIN = 20
SHA_ORIGINAL = "0832342b248418cca324cebe77d86d2f90ae223c1119af9360783bdbad0b2ac0"  # with UTF-8 BOM
SHA_NO_BOM = "ef1c416a35b7165da71efd7d4c23ff15534111f128b005441e57f1f6136efeb5"    # same file, BOM stripped
DATA_URL = ("https://raw.githubusercontent.com/Derek-Jones/Software-estimation-datasets/"
            "e3fbd4faa2a5aec94b06535369664c3ebbcbac39/kitchenham.arff")

FEATS = {
    "S": ["lafp", "D", "P", "c2", "mEO"],
    "S+D": ["lafp", "D", "P", "c2", "mEO", "lestdur"],
    "H": ["lafp", "D", "P", "c2", "mEO", "lestdur", "lfe"],
}

try:
    import lightgbm as lgb  # optional
    HAS_LGB = True
except Exception:  # pragma: no cover
    HAS_LGB = False

# ----------------------------------------------------------------------------- helpers

def _paths(out):
    t, f, p = os.path.join(out, "tables"), os.path.join(out, "figures"), os.path.join(out, "preds")
    for d in (t, f, p):
        os.makedirs(d, exist_ok=True)
    return t, f, p


def _done(*files):
    return all(os.path.exists(x) for x in files)


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def check_hash(path):
    h = sha256(path)
    if h == SHA_ORIGINAL:
        return h, "matches the published SHA-256 (original file with BOM)"
    if h == SHA_NO_BOM:
        return h, "same content as the published file with the 3-byte BOM stripped"
    raise ValueError(f"Unexpected SHA-256 {h}; this is not the expected Kitchenham file")


def load(path):
    lines = [l for l in open(path, encoding="utf-8-sig") if l[:1].isdigit()]
    df = pd.read_csv(io.StringIO("".join(lines)), header=None, na_values=["?"],
                     names=["Project", "Client", "Type", "Start", "Duration", "Effort",
                            "AFP", "EstEnd", "FirstEst", "Method"])
    df["Start"] = pd.to_datetime(df.Start)
    df["EstEnd"] = pd.to_datetime(df.EstEnd)
    df["EstDur"] = (df.EstEnd - df.Start).dt.days
    df["End"] = df.Start + pd.to_timedelta(df.Duration, unit="D")
    df["ratio"] = df.Effort / df.FirstEst
    df["log_effort"] = np.log(df.Effort)
    df["log_afp"] = np.log(df.AFP)
    df["log_first_est"] = np.log(df.FirstEst)
    df["TypeG"] = np.where(df.Type.isin(["D", "P"]), df.Type, "Other")
    df["MethodG"] = np.where(df.Method.isin(["EO", "A"]), df.Method, "Other")
    df["Year"] = df.Start.dt.year
    df = df.sort_values(["Start", "Project"], kind="mergesort").reset_index(drop=True)
    return df


def design(df):
    X = pd.DataFrame({
        "lafp": np.log(df.AFP), "lfe": np.log(df.FirstEst),
        "D": (df.Type == "D").astype(int), "P": (df.Type == "P").astype(int),
        "mEO": (df.Method == "EO").astype(int), "c2": (df.Client == 2).astype(int),
        "lestdur": np.log(df.EstDur.clip(lower=1)),  # NaN kept; filled from past projects only
    })
    return X, np.log(df.Effort)


def availability(df, keep=None):
    """Training rows for each project: finished strictly before it starts."""
    keep = np.ones(len(df), bool) if keep is None else np.asarray(keep)
    av = [np.where(keep & (df.End < df.Start[i]).values)[0] for i in range(len(df))]
    test = [i for i in range(len(df)) if keep[i] and len(av[i]) >= MIN_TRAIN]
    return av, test


def fill_past(Xtr, Xte):
    med = Xtr.median()
    return Xtr.fillna(med), Xte.fillna(med)


def acc(pred, act):
    pred, act = np.asarray(pred, float), np.asarray(act, float)
    ae = np.abs(pred - act); mre = ae / act; le = np.log(pred) - np.log(act)
    return {"n": len(act), "MAE": ae.mean(), "MdAE": np.median(ae), "MdMRE": np.median(mre),
            "Pred25": np.mean(mre <= 0.25) * 100, "MeanAbsLogErr": np.abs(le).mean(),
            "MedLogBias": np.median(le), "MeanLogBias": le.mean(), "PctUnder": np.mean(pred < act) * 100}


def boot_ci(pred, act, B=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    pred, act = np.asarray(pred, float), np.asarray(act, float)
    mre = np.abs(pred - act) / act
    idx = rng.integers(0, len(act), (B, len(act)))
    md = np.median(mre[idx], axis=1); p25 = np.mean(mre[idx] <= 0.25, axis=1) * 100
    return (*np.percentile(md, [2.5, 97.5]), *np.percentile(p25, [2.5, 97.5]))


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum(); lt = (a[:, None] < b[None, :]).sum()
    return (gt - lt) / (len(a) * len(b))


def cliff_label(d):
    d = abs(d)
    return "negligible" if d < 0.147 else "small" if d < 0.33 else "medium" if d < 0.474 else "large"


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


# ----------------------------------------------------------------------------- models

def make_model(name, seed=SEED):
    from sklearn.linear_model import LinearRegression, HuberRegressor
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if name == "OLS":
        return LinearRegression()
    if name == "Huber":
        return make_pipeline(StandardScaler(), HuberRegressor(max_iter=1000))
    if name.startswith("kNN"):
        return make_pipeline(StandardScaler(), KNeighborsRegressor(int(name[-1])))
    if name == "CART":
        return DecisionTreeRegressor(min_samples_leaf=5, random_state=seed)
    if name == "RF":
        return RandomForestRegressor(300, min_samples_leaf=3, random_state=seed, n_jobs=1)
    if name == "LightGBM":
        return lgb.LGBMRegressor(n_estimators=200, num_leaves=7, learning_rate=0.05,
                                 min_child_samples=5, random_state=seed, n_jobs=1, verbose=-1)
    raise ValueError(name)


def model_names():
    m = ["OLS", "Huber", "kNN1", "kNN3", "kNN5", "CART", "RF"]
    return m + (["LightGBM"] if HAS_LGB else [])


def _fit_predict(X, y, tr, te, cols, name, seed):
    Xtr, Xte = fill_past(X.loc[tr, cols], X.loc[te, cols])
    return make_model(name, seed).fit(Xtr, y[tr]).predict(Xte)


def chrono_predict(df, X, y, av, test, cols, name, seed=SEED, window=None, n_jobs=2):
    from joblib import Parallel, delayed
    def one(i):
        tr = av[i] if window is None else av[i][np.argsort(df.End.values[av[i]])][-window:]
        return _fit_predict(X, y, tr, [i], cols, name, seed)[0]
    out = Parallel(n_jobs=n_jobs)(delayed(one)(i) for i in test)
    return np.exp(np.array(out))


def baselines(df, av, test, window=None):
    out = {"Vendor": [], "Vendor bias-corrected": [], "Median productivity": []}
    for i in test:
        tr = av[i] if window is None else av[i][np.argsort(df.End.values[av[i]])][-window:]
        out["Vendor"].append(df.FirstEst[i])
        out["Vendor bias-corrected"].append(df.FirstEst[i] * np.median(df.ratio.values[tr]))
        out["Median productivity"].append(df.AFP[i] * np.median((df.Effort / df.AFP).values[tr]))
    return {k: np.array(v) for k, v in out.items()}


def sa_effect(pred, act, pools, runs=1000, seed=SEED):
    """Standardized accuracy (Shepperd and MacDonell 2012), random guessing drawn from past projects."""
    rng = np.random.default_rng(seed)
    act = np.asarray(act, float); mae = np.abs(np.asarray(pred) - act).mean()
    mae_p0 = np.mean([np.abs(pool - a).mean() for pool, a in zip(pools, act)])
    guesses = np.mean([np.abs(pool[rng.integers(0, len(pool), runs)] - a) for pool, a in zip(pools, act)], axis=0)
    return (1 - mae / mae_p0) * 100, (mae - guesses.mean()) / guesses.std(ddof=1)


# ----------------------------------------------------------------------------- steps

def step1(data_path, out):
    t, _, _ = _paths(out)
    f = os.path.join(t, "T0_data_summary.csv")
    h, note = check_hash(data_path)
    df = load(data_path)
    fpp = os.path.join(t, "T0b_preprocessing.csv")
    if not _done(fpp):
        raw = df
        pp = [
            ("Client.code", int(raw.Client.isna().sum()), "none", "flag: client 2 = 1, else 0", "none (fixed rule)"),
            ("Project.type", int(raw.Type.isna().sum()), "none", "flags: D, P; other codes and missing = both 0 (Other)", "none (fixed rule)"),
            ("Actual.start.date", int(raw.Start.isna().sum()), "none", "orders projects; defines training sets", "none"),
            ("Actual.duration", int(raw.Duration.isna().sum()), f"{int((raw.Duration <= 0).sum())} non-positive",
             "end date = start + duration; used only for past projects", "none"),
            ("Actual.effort", int(raw.Effort.isna().sum()), f"{int((raw.Effort <= 0).sum())} non-positive",
             "target; natural log for learners", "none"),
            ("Adjusted.function.points", int(raw.AFP.isna().sum()), f"{int((raw.AFP <= 0).sum())} non-positive",
             "natural log", "none"),
            ("Estimated.completion.date", int(raw.EstEnd.isna().sum()),
             f"{int((raw.EstDur <= 0).sum())} on or before start date (clipped to 1 day)",
             "log(estimated completion - start, min 1 day); missing filled with median of training projects",
             "median of the training projects of each prediction"),
            ("First.estimate", int(raw.FirstEst.isna().sum()), f"{int((raw.FirstEst <= 0).sum())} non-positive",
             "natural log in set H; baseline and range center", "none"),
            ("First.estimate.method", int(raw.Method.isna().sum()), "none", "flag: EO = 1, else 0", "none (fixed rule)"),
            ("Standardization (Huber, kNN, logistic regression)", 0, "none",
             "zero mean, unit variance inside a scikit-learn pipeline", "training projects of each prediction"),
        ]
        pd.DataFrame(pp, columns=["attribute", "missing", "invalid_values", "transformation_or_encoding",
                                  "statistics_fitted_on"]).to_csv(fpp, index=False)
    if not _done(f):
        rows = [("rows", len(df)), ("sha256", h), ("sha256_note", note),
                ("client2_projects", int((df.Client == 2).sum()))]
        rows += [(f"type_{k}", int(v)) for k, v in df.Type.value_counts(dropna=False).items()]
        rows += [(f"method_{k}", int(v)) for k, v in df.Method.value_counts(dropna=False).items()]
        rows += [(f"client_{k}", int(v)) for k, v in df.Client.value_counts().sort_index().items()]
        rows += [("missing_type", int(df.Type.isna().sum())), ("missing_est_completion", int(df.EstEnd.isna().sum())),
                 ("effort_median", df.Effort.median()), ("effort_min", df.Effort.min()), ("effort_max", df.Effort.max()),
                 ("afp_median", df.AFP.median()), ("first_est_median", df.FirstEst.median()),
                 ("start_min", str(df.Start.min().date())), ("start_max", str(df.Start.max().date())),
                 ("est_completion_before_start", int((df.EstDur < 0).sum())),
                 ("corr_log_first_est_log_effort", np.corrcoef(df.log_first_est, df.log_effort)[0, 1])]
        pd.DataFrame(rows, columns=["item", "value"]).to_csv(f, index=False)
    return df


def step2(df, out):
    t, fg, _ = _paths(out)
    f1, f2, f3 = (os.path.join(t, "T1_vendor_accuracy.csv"), os.path.join(t, "T1b_vendor_tests.csv"),
                  os.path.join(fg, "F1_vendor_ratio_by_year_type.png"))
    if _done(f1, f2, f3):
        return
    groups = [("All", "all", np.ones(len(df), bool))]
    groups += [("Type", g, (df.TypeG == g).values) for g in ["D", "P", "Other"]]
    groups += [("Method", g, (df.MethodG == g).values) for g in ["EO", "A", "Other"]]
    groups += [("Client", "2", (df.Client == 2).values), ("Client", "others", (df.Client != 2).values)]
    groups += [("Year", str(y), (df.Year == y).values) for y in sorted(df.Year.unique())]
    rows = []
    for k, g, m in groups:
        r = {"breakdown": k, "group": g, **acc(df.FirstEst[m], df.Effort[m])}
        r.update(dict(zip(["MdMRE_lo", "MdMRE_hi", "Pred25_lo", "Pred25_hi"], boot_ci(df.FirstEst[m], df.Effort[m]))))
        rows.append(r)
    pd.DataFrame(rows).to_csv(f1, index=False)
    alr = np.abs(np.log(df.ratio))
    kt = stats.kruskal(*[alr[df.TypeG == g] for g in ["D", "P", "Other"]])
    km = stats.kruskal(*[alr[df.MethodG == g] for g in ["EO", "A", "Other"]])
    sp = stats.spearmanr(df.Start.map(pd.Timestamp.toordinal), alr)
    pd.DataFrame([("Kruskal-Wallis |log ratio| by type (D,P,Other)", kt.statistic, kt.pvalue),
                  ("Kruskal-Wallis |log ratio| by method (EO,A,Other)", km.statistic, km.pvalue),
                  ("Spearman |log ratio| vs start date", sp.statistic, sp.pvalue)],
                 columns=["test", "statistic", "p_value"]).to_csv(f2, index=False)
    fig_vendor_ratio(df, f3)


def rank_biserial_paired(a, b):
    """Matched-pairs rank-biserial correlation for paired samples a and b (positive: a larger)."""
    d = np.asarray(a) - np.asarray(b); d = d[d != 0]
    r = stats.rankdata(np.abs(d))
    wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return (wp - wm) / (wp + wm)


def rb_label(r):
    r = abs(r)
    return "negligible" if r < 0.1 else "small" if r < 0.3 else "medium" if r < 0.5 else "large"


def paired_diff_ci(e_model, e_vendor, pred_m, pred_v, act, B=2000, seed=SEED):
    """Paired bootstrap 95% CIs for (model minus vendor) in mean |log error| and in MdMRE."""
    rng = np.random.default_rng(seed); n = len(act)
    idx = rng.integers(0, n, (B, n))
    dmean = (e_model[idx] - e_vendor[idx]).mean(1)
    mre_m, mre_v = np.abs(pred_m - act) / act, np.abs(pred_v - act) / act
    dmd = np.median(mre_m[idx], 1) - np.median(mre_v[idx], 1)
    return (*np.percentile(dmean, [2.5, 97.5]), *np.percentile(dmd, [2.5, 97.5]))


def chrono_predictions(df, out):
    """Per-project time-ordered predictions of every baseline and learner (cached)."""
    _, _, p = _paths(out)
    f_pred = os.path.join(p, "chrono_predictions.csv")
    if _done(f_pred):
        return pd.read_csv(f_pred)
    X, y = design(df); av, test = availability(df)
    preds = baselines(df, av, test)
    for fs, cols in FEATS.items():
        for m in model_names():
            preds[f"{m} [{fs}]"] = chrono_predict(df, X, y, av, test, cols, m)
    P = pd.DataFrame(preds); P.insert(0, "Project", df.Project.values[test]); P.insert(1, "Actual", df.Effort.values[test])
    P.to_csv(f_pred, index=False)
    return P


def step3a(df, out):
    """Main time-ordered comparison (T2, T3, F2).
    Holm family: every predictor in T2 compared with the vendor estimate (26 tests)."""
    t, fg, _ = _paths(out)
    files = [os.path.join(t, x) for x in ("T2_chronological.csv", "T3_tests_vs_vendor.csv")] + \
            [os.path.join(fg, "F2_abs_log_error_box.png")]
    P = chrono_predictions(df, out)
    if _done(*files):
        return
    av, test = availability(df)
    act = P.Actual.values.astype(float)
    pools = [df.Effort.values[av[i]] for i in test]
    preds = {c: P[c].values for c in P.columns[2:]}
    rows, tests = [], []
    # errors rounded to 12 decimals so that exact ties (zero differences) survive a CSV round trip
    v_err = np.round(np.abs(np.log(preds["Vendor"] / act)), 12)
    for k, pr in preds.items():
        r = {"model": k, "feature_set": k.split("[")[-1][:-1] if "[" in k else "baseline", **acc(pr, act)}
        r["SA"], r["SA_effect_size"] = sa_effect(pr, act, pools)
        rows.append(r)
        if k != "Vendor":
            e = np.round(np.abs(np.log(pr / act)), 12); w = stats.wilcoxon(e, v_err)
            lo1, hi1, lo2, hi2 = paired_diff_ci(e, v_err, pr, preds["Vendor"], act)
            tests.append({"model": k, "median_abs_log_err": np.median(e), "vendor_median_abs_log_err": np.median(v_err),
                          "wilcoxon_p": w.pvalue, "rank_biserial": rank_biserial_paired(e, v_err),
                          "cliffs_delta": cliffs_delta(e, v_err),
                          "diff_mean_abs_log_err": (e - v_err).mean(), "diff_mean_abs_log_err_lo": lo1,
                          "diff_mean_abs_log_err_hi": hi1,
                          "diff_MdMRE": np.median(np.abs(pr - act) / act) - np.median(np.abs(preds["Vendor"] - act) / act),
                          "diff_MdMRE_lo": lo2, "diff_MdMRE_hi": hi2})
    pd.DataFrame(rows).to_csv(files[0], index=False)
    T3 = pd.DataFrame(tests); T3["holm_p"] = holm(T3.wilcoxon_p); T3["holm_family_size"] = len(T3)
    T3["rb_magnitude"] = T3.rank_biserial.map(rb_label)
    T3["cliff_magnitude"] = T3.cliffs_delta.map(cliff_label)
    T3["direction"] = np.where(T3.rank_biserial > 0, "model worse", "model better")
    T3.to_csv(files[1], index=False)
    fig_abs_log_error(P, files[2])


def step3b(df, out):
    """Seed spread for RF and LightGBM, and random 10-fold CV versus time-ordered (T2b, T4)."""
    from sklearn.model_selection import RepeatedKFold
    t, _, _ = _paths(out)
    f_seed, f_cv = os.path.join(t, "T2b_seed_spread.csv"), os.path.join(t, "T4_randomcv_vs_chrono.csv")
    X, y = design(df); av, test = availability(df); act = df.Effort.values[test]
    if not _done(f_seed):
        rows = []
        for m in [x for x in ["RF", "LightGBM"] if x in model_names()]:
            for fs in ["S+D", "H"]:
                for s in SEEDS:
                    pr = chrono_predict(df, X, y, av, test, FEATS[fs], m, seed=s)
                    rows.append({"model": m, "feature_set": fs, "seed": s, **acc(pr, act)})
        R = pd.DataFrame(rows)
        R.to_csv(f_seed, index=False)
    if not _done(f_cv):
        chrono = pd.read_csv(os.path.join(t, "T2_chronological.csv")).set_index("model")
        rows = []
        all_i = np.arange(len(df))
        for fs in ["S+D", "H"]:
            for m in model_names():
                mds, p25s = [], []
                rkf = RepeatedKFold(n_splits=10, n_repeats=5, random_state=SEED)
                pred = np.zeros((5, len(df)))
                for k, (tr, te) in enumerate(rkf.split(all_i)):
                    pred[k // 10, te] = np.exp(_fit_predict(X, y, tr, te, FEATS[fs], m, SEED + k // 10))
                for r_ in range(5):
                    a = acc(pred[r_], df.Effort.values); mds.append(a["MdMRE"]); p25s.append(a["Pred25"])
                c = chrono.loc[f"{m} [{fs}]"]
                rows.append({"model": m, "feature_set": fs, "randomCV_MdMRE_mean": np.mean(mds),
                             "randomCV_MdMRE_sd": np.std(mds, ddof=1), "randomCV_Pred25_mean": np.mean(p25s),
                             "chrono_MdMRE": c.MdMRE, "chrono_Pred25": c.Pred25,
                             "MdMRE_gap_chrono_minus_cv": c.MdMRE - np.mean(mds)})
        a = acc(df.FirstEst, df.Effort); c = chrono.loc["Vendor"]
        rows.append({"model": "Vendor", "feature_set": "baseline", "randomCV_MdMRE_mean": a["MdMRE"],
                     "randomCV_MdMRE_sd": 0.0, "randomCV_Pred25_mean": a["Pred25"], "chrono_MdMRE": c.MdMRE,
                     "chrono_Pred25": c.Pred25, "MdMRE_gap_chrono_minus_cv": c.MdMRE - a["MdMRE"]})
        pd.DataFrame(rows).to_csv(f_cv, index=False)


HP_GRID = {
    "RF": [dict(min_samples_leaf=l, max_features=m) for l in (1, 3, 5) for m in (1.0, 0.33)],
    "LightGBM": [dict(num_leaves=nl, learning_rate=lr) for nl in (3, 7, 15) for lr in (0.03, 0.05, 0.1)],
    "Huber": [dict(epsilon=e) for e in (1.1, 1.35, 1.75, 2.5)],
}


def _hp_model(family, kw, seed=SEED):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import HuberRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if family == "RF":
        return RandomForestRegressor(300, random_state=seed, n_jobs=1, **kw)
    if family == "LightGBM":
        return lgb.LGBMRegressor(n_estimators=200, min_child_samples=5, random_state=seed, n_jobs=1, verbose=-1, **kw)
    return make_pipeline(StandardScaler(), HuberRegressor(max_iter=1000, **kw))


def step3d(df, out):
    """Hyperparameter sensitivity (T2c). Every configuration is scored time-ordered on the 108 test projects;
    the best one per family and set is an optimistic bound, since it is chosen with hindsight on the test set."""
    from joblib import Parallel, delayed
    t, _, _ = _paths(out)
    f = os.path.join(t, "T2c_hyperparameter_sensitivity.csv")
    if _done(f):
        return
    X, y = design(df); av, test = availability(df); act = df.Effort.values[test].astype(float)
    vend = df.FirstEst.values[test].astype(float); ev = np.abs(np.log(vend / act))
    rows = []
    for fam, grid in HP_GRID.items():
        if fam == "LightGBM" and not HAS_LGB:
            continue
        for fs in ["S+D", "H"]:
            cols = FEATS[fs]
            for kw in grid:
                def one(i):
                    Xtr, Xte = fill_past(X.loc[av[i], cols], X.loc[[i], cols])
                    return _hp_model(fam, kw).fit(Xtr, y[av[i]]).predict(Xte)[0]
                pr = np.exp(np.array(Parallel(n_jobs=2)(delayed(one)(i) for i in test)))
                e = np.abs(np.log(pr / act)); lo1, hi1, lo2, hi2 = paired_diff_ci(e, ev, pr, vend, act)
                rows.append({"model": fam, "feature_set": fs, "config": json.dumps(kw), **acc(pr, act),
                             "wilcoxon_p_vs_vendor": stats.wilcoxon(e, ev).pvalue,
                             "rank_biserial": rank_biserial_paired(e, ev),
                             "diff_MdMRE_lo": lo2, "diff_MdMRE_hi": hi2})
    pd.DataFrame(rows).to_csv(f, index=False)


SENS_MODELS = [("Vendor", None), ("Vendor bias-corrected", None), ("Median productivity", None),
               ("OLS", "S+D"), ("Huber", "S+D"), ("RF", "S+D"), ("OLS", "H"), ("Huber", "H"), ("RF", "H")]


def _sens_block(df, label, keep=None, window=None, test_override=None):
    X, y = design(df); av, test = availability(df, keep)
    if test_override is not None:
        test = [i for i in test if i in test_override]
    act = df.Effort.values[test]; base = baselines(df, av, test, window)
    v = np.abs(np.log(base["Vendor"] / act)); rows = []
    for m, fs in SENS_MODELS:
        pr = base[m] if fs is None else chrono_predict(df, X, y, av, test, FEATS[fs], m, window=window)
        e = np.abs(np.log(pr / act))
        rows.append({"scenario": label, "model": m if fs is None else f"{m} [{fs}]", **acc(pr, act),
                     "wilcoxon_p_vs_vendor": np.nan if m == "Vendor" else stats.wilcoxon(e, v).pvalue})
    return rows


def step3c(df, out):
    """Sensitivity checks (T5)."""
    t, _, _ = _paths(out)
    f = os.path.join(t, "T5_sensitivity.csv")
    if _done(f):
        return
    _, test_full = availability(df)
    rows = []
    for w in [20, 30, 40]:
        rows += _sens_block(df, f"moving window last {w}", window=w, test_override=set(test_full))
    big = df.Effort.values != df.Effort.max()
    rows += _sens_block(df, "excluding largest project", keep=big)
    rows += _sens_block(df, "client 2 only", keep=(df.Client == 2).values)
    pd.DataFrame(rows).to_csv(f, index=False)


def _auc_fast(y, p):
    """ROC AUC via the Mann-Whitney statistic (ties get half credit)."""
    r = stats.rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def overrun_probs(df, X, av, test, lab, cols, n_jobs=2):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from joblib import Parallel, delayed
    lprod_past = np.log(df.Effort / df.AFP).values

    def one(i):
        tr = av[i]; Z = X.copy(); Z["prod_gap"] = Z.lprod_est - np.median(lprod_past[tr])
        Xtr, Xte = fill_past(Z.loc[tr, cols], Z.loc[[i], cols]); ytr = lab[tr]; br = ytr.mean()
        if ytr.min() == ytr.max():
            return br, br, br
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xtr, ytr)
        rf = RandomForestClassifier(300, min_samples_leaf=3, random_state=SEED, n_jobs=1).fit(Xtr, ytr)
        return br, lr.predict_proba(Xte)[0, 1], rf.predict_proba(Xte)[0, 1]
    out = np.array(Parallel(n_jobs=n_jobs)(delayed(one)(i) for i in test))
    return {"Base rate": out[:, 0], "LogReg L2": out[:, 1], "RF": out[:, 2]}


def step4(df, out, cols=None, fname="T6_overrun.csv"):
    """Overrun warning (T6). Features: set H plus the gap between the estimate's implied
    productivity (log first estimate per function point) and the median past actual productivity."""
    from sklearn.metrics import average_precision_score, brier_score_loss
    t, _, _ = _paths(out)
    f = os.path.join(t, fname)
    if _done(f):
        return
    X, y = design(df); av, test = availability(df)
    X = X.copy(); X["lprod_est"] = np.log(df.FirstEst / df.AFP)
    cols = cols or FEATS["H"] + ["prod_gap"]
    rng = np.random.default_rng(SEED); rows = []
    for k in [1.10, 1.25, 1.50]:
        lab = (df.Effort > k * df.FirstEst).astype(int).values
        yt = lab[test]; probs = overrun_probs(df, X, av, test, lab, cols)
        idx = rng.integers(0, len(yt), (2000, len(yt)))
        ok = [j for j in idx if 0 < yt[j].sum() < len(j)]
        for m, pr in probs.items():
            bs = [_auc_fast(yt[j], pr[j]) for j in ok]
            base_brier = brier_score_loss(yt, probs["Base rate"])
            rows.append({"threshold": f">{k:.2f}x first estimate", "base_rate_all": lab.mean() * 100,
                         "base_rate_test": yt.mean() * 100, "n_test": len(yt), "positives_test": int(yt.sum()),
                         "model": m, "AUC": _auc_fast(yt, pr), "AUC_lo": np.percentile(bs, 2.5),
                         "AUC_hi": np.percentile(bs, 97.5), "PR_AUC": average_precision_score(yt, pr),
                         "Brier": brier_score_loss(yt, pr),
                         "Brier_skill_vs_base_rate": 1 - brier_score_loss(yt, pr) / base_brier})
    pd.DataFrame(rows).to_csv(f, index=False)


def conf_q(scores, alpha):
    """Split-conformal quantile: the ceil((1 - alpha)(n + 1))-th smallest score (inf if that exceeds n)."""
    s = np.sort(np.asarray(scores, float)); n = len(s); k = int(np.ceil((1 - alpha) * (n + 1)))
    return s[k - 1] if k <= n else np.inf


def jab_interval(mu_test, resid, alpha):
    """Jackknife+-after-bootstrap interval (Kim, Xu and Barber 2020) on the log scale.
    mu_test[j]: aggregate of the trees that did not see training project j, evaluated at the test project.
    resid[j]: |y_j - out-of-bag prediction for j|."""
    n = len(resid)
    lo_s, hi_s = np.sort(mu_test - resid), np.sort(mu_test + resid)
    k_lo, k_hi = int(np.floor(alpha * (n + 1))), int(np.ceil((1 - alpha) * (n + 1)))
    lo = lo_s[k_lo - 1] if k_lo >= 1 else -np.inf
    hi = hi_s[k_hi - 1] if k_hi <= n else np.inf
    return lo, hi


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h) * 100, (c + h) * 100


def rf_jab(X, y, tr, i, cols):
    """Random forest on the training projects tr; returns, for each training project j, the prediction at
    project i from the trees that did not see j, the out-of-bag residual of j, and the fewest such trees."""
    from sklearn.ensemble import RandomForestRegressor
    Xtr, Xte = fill_past(X.loc[tr, cols], X.loc[[i], cols]); ytr = np.asarray(y)[tr]; n = len(ytr)
    m = RandomForestRegressor(300, min_samples_leaf=3, random_state=SEED, n_jobs=1).fit(Xtr, ytr)
    tr_pred = np.array([e.predict(Xtr.values) for e in m.estimators_])          # trees x n
    te_pred = np.array([e.predict(Xte.values)[0] for e in m.estimators_])       # trees
    oob = np.ones((len(m.estimators_), n), bool)
    for b, idx in enumerate(m.estimators_samples_):
        oob[b, np.unique(idx)] = False
    cnt = oob.sum(0)
    mu_tr = (tr_pred * oob).sum(0) / cnt
    mu_te = (te_pred[:, None] * oob).sum(0) / cnt
    return mu_te, np.abs(ytr - mu_tr), int(cnt.min())


CONF_METHODS = ["Vendor estimate, split conformal", "Vendor estimate, Mondrian by type",
                "Vendor estimate, bias-adjusted split", "Vendor estimate, in-sample median (historical residual)",
                "RF size-based, jackknife+-after-bootstrap", "RF hybrid, jackknife+-after-bootstrap"]


def step5(df, out):
    """Time-ordered prediction ranges (T7, T7b, F3).

    Main method: split-conformal prediction with the vendor's first estimate as a fixed predictor.
    The estimate is not fitted to any project in the data, so every past finished project is a calibration
    point and the score |log(actual / estimate)| gives the finite-sample guarantee P(cover) >= 1 - alpha
    under exchangeability. The range is centered (geometrically) on the original estimate.
    Variants: Mondrian (class-conditional) by project type; a bias-adjusted split version whose center
    exp(b) E_i is fitted on the older half of past projects and calibrated on the newer half; the in-sample
    median version of the first draft (no formal guarantee, kept for transparency); and random forests with
    jackknife+-after-bootstrap, which uses each tree only where it did not see the calibration project
    (guarantee 1 - 2 alpha, typically close to 1 - alpha in practice)."""
    from sklearn.ensemble import RandomForestRegressor
    from joblib import Parallel, delayed
    t, fg, p = _paths(out)
    f, f2, ff, fp = (os.path.join(t, "T7_conformal.csv"), os.path.join(t, "T7b_conformal_by_group.csv"),
                     os.path.join(fg, "F3_conformal_ranges.png"), os.path.join(p, "conformal_intervals.csv"))
    if _done(f, f2, ff, fp):
        return
    X, y = design(df); av, test = availability(df)
    lr = np.log(df.ratio.values); tg = df.TypeG.values; end = df.End.values

    rf_s = Parallel(n_jobs=2)(delayed(rf_jab)(X, y, av[i], i, FEATS["S+D"]) for i in test)
    rf_h = Parallel(n_jobs=2)(delayed(rf_jab)(X, y, av[i], i, FEATS["H"]) for i in test)

    recs = []
    for j, i in enumerate(test):
        r = lr[av[i]]; E = df.FirstEst[i]
        order = av[i][np.argsort(end[av[i]], kind="mergesort")]
        half = len(order) // 2
        older, newer = lr[order[:half]], lr[order[half:]]
        b_split = np.median(older)
        same = r[tg[av[i]] == tg[i]]
        for alpha in (0.2, 0.1):
            lev = int(round((1 - alpha) * 100))
            q = conf_q(np.abs(r), alpha)
            recs.append((CONF_METHODS[0], lev, i, E * np.exp(-q), E * np.exp(q), E))
            qm = conf_q(np.abs(same), alpha) if len(same) >= 10 else q
            recs.append((CONF_METHODS[1], lev, i, E * np.exp(-qm), E * np.exp(qm), E))
            qs = conf_q(np.abs(newer - b_split), alpha)
            recs.append((CONF_METHODS[2], lev, i, E * np.exp(b_split - qs), E * np.exp(b_split + qs), E * np.exp(b_split)))
            b = np.median(r); qi = _q_insample(np.abs(r - b), alpha)
            recs.append((CONF_METHODS[3], lev, i, E * np.exp(b - qi), E * np.exp(b + qi), E * np.exp(b)))
            for name, (mu_te, res, _) in ((CONF_METHODS[4], rf_s[j]), (CONF_METHODS[5], rf_h[j])):
                lo, hi = jab_interval(mu_te, res, alpha)
                recs.append((name, lev, i, np.exp(lo), np.exp(hi), np.exp(np.median(mu_te))))
    C = pd.DataFrame(recs, columns=["method", "level", "row", "lo", "hi", "center"])
    C["Project"] = df.Project.values[C.row]; C["Actual"] = df.Effort.values[C.row]
    C["FirstEst"] = df.FirstEst.values[C.row]; C["Type"] = df.TypeG.values[C.row]; C["Year"] = df.Year.values[C.row]
    C["Start"] = df.Start.dt.date.values[C.row]
    C["covered"] = (C.lo <= C.Actual) & (C.Actual <= C.hi)
    C["width_ratio"] = C.hi / C.lo; C["width_hours"] = C.hi - C.lo
    C.drop(columns="row").to_csv(fp, index=False)
    T = C.groupby(["method", "level"], sort=False).agg(
        n=("covered", "size"), covered_n=("covered", "sum"), coverage=("covered", "mean"),
        median_width_ratio=("width_ratio", "median"), median_width_hours=("width_hours", "median"),
        mean_width_ratio=("width_ratio", "mean")).reset_index()
    T["coverage"] *= 100
    ci = [wilson(k, n) for k, n in zip(T.covered_n, T.n)]
    T["coverage_lo"], T["coverage_hi"] = [c[0] for c in ci], [c[1] for c in ci]
    T["min_oob_trees"] = np.nan
    T.loc[T.method == CONF_METHODS[4], "min_oob_trees"] = min(x[2] for x in rf_s)
    T.loc[T.method == CONF_METHODS[5], "min_oob_trees"] = min(x[2] for x in rf_h)
    T.to_csv(f, index=False)
    G = pd.concat([C.groupby(["method", "level", "Type"], sort=False).covered.agg(["mean", "size", "sum"]).reset_index()
                   .rename(columns={"Type": "group"}).assign(breakdown="type"),
                   C.groupby(["method", "level", "Year"], sort=False).covered.agg(["mean", "size", "sum"]).reset_index()
                   .rename(columns={"Year": "group"}).assign(breakdown="year")])
    G = G.rename(columns={"mean": "coverage", "size": "n", "sum": "covered_n"}); G["coverage"] *= 100
    ci = [wilson(k, n) for k, n in zip(G.covered_n, G.n)]
    G["coverage_lo"], G["coverage_hi"] = [c[0] for c in ci], [c[1] for c in ci]
    G["median_width_ratio"] = [C[(C.method == r.method) & (C.level == r.level) &
                                 ((C.Type if r.breakdown == "type" else C.Year) == r.group)].width_ratio.median()
                               for r in G.itertuples()]
    G[["breakdown", "method", "level", "group", "n", "coverage", "coverage_lo", "coverage_hi",
       "median_width_ratio"]].to_csv(f2, index=False)
    fig_conformal(C, ff)


def _q_insample(scores, alpha):
    """Quantile used in the first draft (median center from the same data; no formal guarantee)."""
    n = len(scores)
    return np.quantile(scores, min(1.0, (1 - alpha) * (1 + 1 / n)))


def step6(df, data_path, out):
    """environment.json; RESULTS_SUMMARY.md is written separately from the tables."""
    import sklearn, matplotlib, scipy, joblib
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
           "pandas": pd.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
           "matplotlib": matplotlib.__version__, "joblib": joblib.__version__,
           "lightgbm": lgb.__version__ if HAS_LGB else "not installed", "seed": SEED, "repeat_seeds": SEEDS,
           "min_training_projects": MIN_TRAIN, "data_sha256": sha256(data_path),
           "data_sha256_published": SHA_ORIGINAL, "data_url": DATA_URL}
    json.dump(env, open(os.path.join(out, "environment.json"), "w"), indent=2)
    return env


# ----------------------------------------------------------------------------- figures

PAL = {"D": "#1f5f8b", "P": "#e07b39", "Other": "#7a8b99", "vendor": "#1f5f8b", "rf": "#c0504d",
       "ink": "#22313f", "grid": "#d9dee3"}


def _style():
    import matplotlib as mpl
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
                         "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": PAL["ink"],
                         "axes.labelcolor": PAL["ink"], "xtick.color": PAL["ink"], "ytick.color": PAL["ink"],
                         "savefig.dpi": 300, "figure.dpi": 100})


def fig_vendor_ratio(df, path):
    import matplotlib.pyplot as plt
    _style(); rng = np.random.default_rng(SEED)
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    years = sorted(df.Year.unique()); offs = {"D": -0.22, "P": 0.0, "Other": 0.22}
    for g in ["D", "P", "Other"]:
        m = df.TypeG == g
        x = df.Year[m] + offs[g] + rng.uniform(-0.07, 0.07, m.sum())
        # same sign as Eq. (3) and the bias in Table 3: log(estimate / actual), positive = overestimate
        ax.scatter(x, -np.log(df.ratio[m]), s=12, alpha=0.8, color=PAL[g], edgecolor="white", linewidth=0.4,
                   label=f"{g} (n = {m.sum()})", zorder=3)
    med = df.groupby("Year").ratio.apply(lambda r: np.median(-np.log(r)))
    ax.plot(med.index, med.values, color=PAL["ink"], lw=1.2, marker="D", ms=3.5, label="Yearly median", zorder=4)
    ax.axhline(0, color="#555555", lw=0.8, ls="--", zorder=2)
    ax.set_xticks(years); ax.set_xlabel("Start year"); ax.set_ylabel("log(first estimate / actual effort)")
    ax.set_title("Vendor estimate error by year and project type")
    ax.grid(axis="y", color=PAL["grid"], lw=0.5)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, columnspacing=1.0)
    ax.text(0.99, 0.97, "above 0: overestimated", transform=ax.transAxes, ha="right", va="top",
            fontsize=6.5, color="#555555")
    fig.tight_layout(); fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03); plt.close(fig)


def fig_abs_log_error(P, path):
    import matplotlib.pyplot as plt
    _style()
    show = [("Vendor", "Vendor"), ("Vendor bias-corrected", "Vendor bias-corr."), ("Median productivity", "Median prod."),
            ("OLS [S+D]", "OLS"), ("Huber [S+D]", "Huber"), ("kNN3 [S+D]", "kNN k=3"), ("CART [S+D]", "CART"),
            ("RF [S+D]", "RF"), ("LightGBM [S+D]", "LightGBM"), ("Huber [H]", "Huber hybrid"),
            ("RF [H]", "RF hybrid"), ("LightGBM [H]", "LightGBM hybrid")]
    show = [s for s in show if s[0] in P.columns]
    data = [np.abs(np.log(P[k] / P.Actual)) for k, _ in show]
    cols = ["#1f5f8b" if k.startswith("Vendor") else "#7a8b99" if "[" not in k else
            "#c0504d" if "[S+D]" in k else "#3a9a7a" for k, _ in show]
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=True,
                    flierprops=dict(marker="o", ms=2, alpha=0.5, mec="none", mfc="#555555"),
                    medianprops=dict(color="black", lw=1))
    for b, c in zip(bp["boxes"], cols):
        b.set_facecolor(c); b.set_alpha(0.8); b.set_edgecolor(PAL["ink"]); b.set_linewidth(0.6)
    ax.axhline(np.median(data[0]), color="#1f5f8b", lw=0.8, ls="--")
    ax.set_xticks(range(1, len(show) + 1)); ax.set_xticklabels([l for _, l in show], rotation=30, ha="right")
    ax.set_ylabel("|log(predicted / actual)|"); ax.set_title(
        "Time-ordered absolute log error on 108 projects, vendor versus models")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc="#1f5f8b", alpha=.8, label="Vendor based"), Patch(fc="#7a8b99", alpha=.8, label="Size baseline"),
                       Patch(fc="#c0504d", alpha=.8, label="ML, size and duration"), Patch(fc="#3a9a7a", alpha=.8, label="ML hybrid")],
              frameon=False, ncol=4, loc="upper center", borderaxespad=0.2)
    top = np.concatenate(data).max()
    ax.set_ylim(0, top * 1.22)  # room for the legend above every point
    ax.grid(axis="y", color=PAL["grid"], lw=0.5)
    fig.tight_layout(); fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03); plt.close(fig)


def fig_conformal(C, path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    _style()
    M1, M3, M2 = ("Vendor estimate, split conformal", "RF hybrid, jackknife+-after-bootstrap",
                  "RF size-based, jackknife+-after-bootstrap")
    sel = C[(C.level == 80) & C.method.isin([M1, M2, M3])]
    ylo = min(sel.lo.min(), sel.Actual.min()) * 0.7; yhi = max(sel.hi.max(), sel.Actual.max()) * 1.4
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 6.6), sharex=True, sharey=True)
    for ax, tag, (meth, col, lab) in zip(axes, "abc", [(M1, PAL["vendor"], "Range around the vendor estimate"),
                                                   (M3, "#3a9a7a", "Range from the hybrid random forest (uses the estimate)"),
                                                   (M2, PAL["rf"], "Range from the size-based random forest")]):
        d = C[(C.method == meth) & (C.level == 80)].reset_index(drop=True); x = np.arange(len(d))
        ax.vlines(x, d.lo, d.hi, color=col, alpha=0.5, lw=2.2)
        cov = d.covered.values; below = (d.Actual < d.lo).sum(); above = (d.Actual > d.hi).sum()
        ax.scatter(x[cov], d.Actual[cov], s=7, color=PAL["ink"], zorder=3)
        ax.scatter(x[~cov], d.Actual[~cov], s=12, marker="x", color="#d62728", zorder=4, lw=0.9)
        ax.set_yscale("log"); ax.set_ylim(ylo, yhi); ax.grid(axis="y", color=PAL["grid"], lw=0.5)
        ax.set_title(f"({tag}) {lab}: coverage {cov.mean()*100:.1f}%, {below} below and {above} above, "
                     f"median width {d.width_hours.median():,.0f} h", loc="left", fontsize=7.5, color=PAL["ink"])
        ax.set_ylabel("Effort (person-hours)")
    axes[-1].set_xlabel("Test projects in start-date order"); axes[-1].set_xlim(-1.5, len(d) + 0.5)
    handles = [Line2D([], [], color=PAL["vendor"], lw=2.2, alpha=0.6, label="Vendor based"),
               Line2D([], [], color="#3a9a7a", lw=2.2, alpha=0.6, label="RF hybrid"),
               Line2D([], [], color=PAL["rf"], lw=2.2, alpha=0.6, label="RF size based"),
               Line2D([], [], color=PAL["ink"], marker="o", ls="none", ms=3, label="Actual inside range"),
               Line2D([], [], color="#d62728", marker="x", ls="none", ms=4, label="Actual outside range")]
    fig.suptitle("Time-ordered 80% prediction ranges on 108 projects", fontsize=9)
    fig.legend(handles=handles, frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03); plt.close(fig)


# ----------------------------------------------------------------------------- main

def run(data_path, out, steps):
    os.makedirs(out, exist_ok=True)
    df = step1(data_path, out)
    for s in steps:
        t0 = time.time()
        if s == "2": step2(df, out)
        elif s == "3a": step3a(df, out)
        elif s == "3b": step3b(df, out)
        elif s == "3c": step3c(df, out)
        elif s == "3d": step3d(df, out)
        elif s == "4": step4(df, out)
        elif s == "5": step5(df, out)
        elif s == "6": step6(df, data_path, out)
        elif s == "7":
            import revision
            revision.step7(df, out)
        print(f"step {s}: {time.time() - t0:.1f} s", flush=True)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/kitchenham.arff")
    ap.add_argument("--out", default="results")
    ap.add_argument("--steps", nargs="*", default=["1", "2", "3a", "3b", "3c", "3d", "4", "5", "7", "6"])
    a = ap.parse_args()
    run(a.data, a.out, a.steps)
