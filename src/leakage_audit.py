"""Leakage audit: shows in code that no prediction uses information from the future.

For every test project, every attribute that is not known when project i starts is corrupted:
the actual effort and actual duration of project i itself, and every attribute of every project that had
not finished by then (their durations are only lengthened, so they stay unfinished). Every prediction,
overrun probability and prediction range for project i is then recomputed. If any of them changes, the
pipeline was using future information. The result is written to T8_leakage_audit.csv.

Covered outputs: every baseline and every learner on sets S, S+D and H, the revision's sets F, S, E and H0,
overrun probabilities at 1.10, 1.25 and 1.50 times the estimate, and the endpoints of every range method
(vendor split, Mondrian, bias-adjusted and in-sample; random-forest ranges on S+D, H, H0 and S) at 80% and 90%.

Usage: python src/leakage_audit.py --data data/kitchenham.arff --out results
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kosmo as K  # noqa: E402
import revision as R  # noqa: E402


def corrupt(df, i, av_i, rng):
    d = df.copy()
    for c in ("Effort", "Duration", "AFP", "FirstEst"):
        d[c] = d[c].astype(float)
    future = np.setdiff1d(np.arange(len(d)), np.append(av_i, i))
    # project i: outcome not known at its start
    d.loc[i, "Effort"] = d.loc[i, "Effort"] * rng.uniform(3, 10)
    d.loc[i, "Duration"] = d.loc[i, "Duration"] + rng.integers(100, 500)
    # unfinished projects: everything about them is unknown when project i starts
    k = len(future)
    d.loc[future, "Effort"] = d.loc[future, "Effort"].values * rng.uniform(0.1, 10, k)
    d.loc[future, "Duration"] = d.loc[future, "Duration"].values + rng.integers(1, 400, k)
    d.loc[future, "AFP"] = d.loc[future, "AFP"].values * rng.uniform(0.2, 5, k)
    d.loc[future, "FirstEst"] = d.loc[future, "FirstEst"].values * rng.uniform(0.2, 5, k)
    d.loc[future, "Type"] = rng.choice(["D", "P", "A"], k)
    d.loc[future, "Method"] = rng.choice(["EO", "A", "W"], k)
    d.loc[future, "Client"] = rng.choice([1, 2, 3], k)
    d.loc[future, "EstEnd"] = d.loc[future, "Start"] + pd.to_timedelta(rng.integers(10, 900, k), unit="D")
    # recompute derived columns exactly as load() does
    d["EstDur"] = (d.EstEnd - d.Start).dt.days
    d["End"] = d.Start + pd.to_timedelta(d.Duration, unit="D")
    d["ratio"] = d.Effort / d.FirstEst
    d["TypeG"] = np.where(d.Type.isin(["D", "P"]), d.Type, "Other")
    return d


def outputs(df, i):
    """Everything the study computes for project i, as a flat dict of numbers."""
    X, y = K.design(df); av, _ = K.availability(df); tr = av[i]; o = {}
    base = K.baselines(df, av, [i])
    for k, v in base.items():
        o[k] = v[0]
    for fs, cols in K.FEATS.items():
        for m in K.model_names():
            o[f"{m} [{fs}]"] = float(np.exp(K._fit_predict(X, y, tr, [i], cols, m, K.SEED)[0]))
    # feature sets added in the revision (no estimated duration; with and without function points)
    for fs, cols in R.AV_SETS.items():
        for m in R.AV_MODELS:
            if m in K.model_names():
                o[f"{m} [{fs}]"] = float(np.exp(K._fit_predict(X, y, tr, [i], cols, m, K.SEED)[0]))
    Xo = X.copy(); Xo["lprod_est"] = np.log(df.FirstEst / df.AFP)
    for thr in (1.10, 1.25, 1.50):  # every overrun threshold
        lab = (df.Effort > thr * df.FirstEst).astype(int).values
        pr = K.overrun_probs(df, Xo, av, [i], lab, K.FEATS["H"] + ["prod_gap"], n_jobs=1)
        for k, v in pr.items():
            o[f"overrun {thr:.2f} {k}"] = float(v[0])
    # every range method, computed exactly as in step 5 and in revision.r4_ranges
    r = np.log(df.ratio.values[tr]); tg = df.TypeG.values
    order = tr[np.argsort(df.End.values[tr], kind="mergesort")]; half = len(order) // 2
    lr = np.log(df.ratio.values); b_split = np.median(lr[order[:half]]); newer = lr[order[half:]]
    same = r[tg[tr] == tg[i]]
    rf = {name: K.rf_jab(X, y, tr, i, cols) for name, cols in (
        ("RF size-based S+D", K.FEATS["S+D"]), ("RF hybrid H", K.FEATS["H"]),
        ("RF hybrid H0", R.AV_SETS["H0 (hybrid, no duration)"]), ("RF size-based S", K.FEATS["S"]))}
    for alpha in (0.2, 0.1):
        o[f"vendor split conformal q {alpha}"] = K.conf_q(np.abs(r), alpha)
        o[f"vendor Mondrian q {alpha}"] = K.conf_q(np.abs(same), alpha) if len(same) >= 10 else K.conf_q(np.abs(r), alpha)
        o[f"vendor bias-adjusted q {alpha}"] = K.conf_q(np.abs(newer - b_split), alpha) + b_split
        b = np.median(r); o[f"vendor in-sample q {alpha}"] = K._q_insample(np.abs(r - b), alpha) + b
        for name, (mu, res, _) in rf.items():
            lo, hi = K.jab_interval(mu, res, alpha)
            o[f"{name} J+aB lo {alpha}"], o[f"{name} J+aB hi {alpha}"] = lo, hi
    # negative control: a deliberately leaky model trained on all other projects, as random CV would do;
    # the audit must detect that this one changes
    others = np.setdiff1d(np.arange(len(df)), [i])
    o["CONTROL leaky RF [S+D] on all other projects"] = float(np.exp(
        K._fit_predict(X, y, others, [i], K.FEATS["S+D"], "RF", K.SEED)[0]))
    return o, tr


def _audit_one(df, i, seed):
    """Audit one test project; its own random stream keeps results independent of run order."""
    rng = np.random.default_rng([seed, int(df.Project[i])])
    a, tr = outputs(df, i)
    d2 = corrupt(df, i, tr, rng)
    b, tr2 = outputs(d2, i)
    same_tr = np.array_equal(np.sort(tr), np.sort(tr2))
    return [{"project": int(df.Project[i]), "start": str(df.Start[i].date()), "n_train": len(tr),
             "output": k, "original": a[k], "after_corruption": b[k], "training_set_unchanged": same_tr,
             "identical": bool(same_tr and np.isclose(a[k], b[k], rtol=1e-9, atol=1e-12)),
             "expected_identical": not k.startswith("CONTROL")} for k in a]


def audit(data, out, seed=K.SEED, time_budget=None, n_jobs=2, batch=8):
    """Audit every test project. Each finished project is saved at once under preds/leakage_audit/, so an
    interrupted run resumes where it stopped; time_budget (seconds) stops early, and a rerun continues."""
    import time
    from joblib import Parallel, delayed
    t, _, p = K._paths(out)
    f = os.path.join(t, "T8_leakage_audit.csv")
    if K._done(f):
        return pd.read_csv(f)
    parts = os.path.join(p, "leakage_audit"); os.makedirs(parts, exist_ok=True)
    df = K.load(data); _, test = K.availability(df)
    todo = [i for i in test if not os.path.exists(os.path.join(parts, f"{int(df.Project[i])}.csv"))]
    t0 = time.time()
    for b0 in range(0, len(todo), batch):
        if time_budget is not None and time.time() - t0 > time_budget:
            break
        chunk = todo[b0:b0 + batch]
        res = Parallel(n_jobs=n_jobs)(delayed(_audit_one)(df, i, seed) for i in chunk)
        for i, rows in zip(chunk, res):
            pd.DataFrame(rows).to_csv(os.path.join(parts, f"{int(df.Project[i])}.csv"), index=False)
    done = [os.path.join(parts, f"{int(df.Project[i])}.csv") for i in test]
    if not all(os.path.exists(x) for x in done):
        n = sum(os.path.exists(x) for x in done)
        print(f"Audited {n} of {len(test)} projects; run again to continue.")
        return None
    R = pd.concat([pd.read_csv(x) for x in done], ignore_index=True)
    R.to_csv(f, index=False)
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/kitchenham.arff")
    ap.add_argument("--out", default="results")
    ap.add_argument("--time-budget", type=float, default=None)
    a = ap.parse_args()
    R = audit(a.data, a.out, time_budget=a.time_budget)
    if R is None:
        sys.exit(0)
    real, ctrl = R[R.expected_identical], R[~R.expected_identical]
    print(f"Study outputs identical after corrupting future information: {real.identical.sum()} of {len(real)} "
          f"({R.project.nunique()} projects, {real.output.nunique()} outputs each)")
    print(f"Leaky control detected as changed: {(~ctrl.identical).sum()} of {len(ctrl)}")
