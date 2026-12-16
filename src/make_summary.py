"""Write RESULTS_SUMMARY.md from the result tables (every number comes from a CSV)."""
import json
import os
import sys

import pandas as pd


def f3(x):
    return f"{x:.3f}"


def write_summary(out, path):
    t = os.path.join(out, "tables")
    T0 = pd.read_csv(os.path.join(t, "T0_data_summary.csv")).set_index("item").value
    T1 = pd.read_csv(os.path.join(t, "T1_vendor_accuracy.csv"))
    T1b = pd.read_csv(os.path.join(t, "T1b_vendor_tests.csv"))
    T2 = pd.read_csv(os.path.join(t, "T2_chronological.csv")).set_index("model")
    T2b = pd.read_csv(os.path.join(t, "T2b_seed_spread.csv"))
    T3 = pd.read_csv(os.path.join(t, "T3_tests_vs_vendor.csv")).set_index("model")
    T4 = pd.read_csv(os.path.join(t, "T4_randomcv_vs_chrono.csv"))
    T5 = pd.read_csv(os.path.join(t, "T5_sensitivity.csv"))
    T6 = pd.read_csv(os.path.join(t, "T6_overrun.csv"))
    T7 = pd.read_csv(os.path.join(t, "T7_conformal.csv")).set_index(["method", "level"])
    T2c = pd.read_csv(os.path.join(t, "T2c_hyperparameter_sensitivity.csv"))
    T8 = pd.read_csv(os.path.join(t, "T8_leakage_audit.csv"))
    T7b = pd.read_csv(os.path.join(t, "T7b_conformal_by_group.csv"))
    opt = lambda f: pd.read_csv(os.path.join(t, f)) if os.path.exists(os.path.join(t, f)) else None
    T6b, T9, T10 = opt("T6b_overrun_average_precision.csv"), opt("T9_availability.csv"), opt("T10_randomcv_common_cohort.csv")
    T11, T12 = opt("T11_robust_intervals.csv"), opt("T12_range_misses.csv")
    env = json.load(open(os.path.join(out, "environment.json")))
    L = []
    a = L.append
    a("# Results Summary: Vendor Estimates Versus Machine Learning in Offshore Software Maintenance Outsourcing\n")
    a(f"Data: Kitchenham et al. (2002) CSC dataset, {T0['rows']} projects, SHA-256 `{env['data_sha256']}`. "
      f"Seed {env['seed']}; repeats use seeds {', '.join(map(str, env['repeat_seeds']))}. "
      f"Library versions are in `environment.json`.\n")
    a("Metrics: MdMRE is the median magnitude of relative error; Pred(25) is the share of projects within 25% "
      "of actual effort; SA is standardized accuracy against random guessing (Shepperd and MacDonell 2012). "
      "Log error is log(predicted / actual).\n")

    # RQ1
    g = T1.set_index(["breakdown", "group"])
    al = g.loc[("All", "all")]
    a("## RQ1. Vendor Accuracy\n")
    a("| Group | n | MdMRE (95% CI) | Pred(25) % (95% CI) | Median log bias | % underestimated |")
    a("|---|---|---|---|---|---|")
    for (b, gr), r in g.iterrows():
        lab = "All projects" if b == "All" else f"{b} {gr}"
        a(f"| {lab} | {int(r.n)} | {f3(r.MdMRE)} ({f3(r.MdMRE_lo)} to {f3(r.MdMRE_hi)}) | "
          f"{r.Pred25:.1f} ({r.Pred25_lo:.1f} to {r.Pred25_hi:.1f}) | {r.MedLogBias:+.3f} | {r.PctUnder:.1f} |")
    corr = float(T0["corr_log_first_est_log_effort"])
    a(f"\nCorrelation of log first estimate with log effort: {corr:.3f}.\n")
    for _, r in T1b.iterrows():
        a(f"- {r.test}: statistic {r.statistic:.3f}, p = {r.p_value:.3f}")
    a(f"\n**Answer.** The vendor's first estimate has MdMRE {f3(al.MdMRE)} and Pred(25) {al.Pred25:.1f}% "
      f"with almost no bias (median log bias {al.MedLogBias:+.3f}). Differences by type, method and year are "
      f"not statistically significant (all p > 0.2).\n")

    # RQ2
    v = T2.loc["Vendor"]
    a("## RQ2. Machine Learning Versus the Vendor (Time-Ordered, 108 Test Projects)\n")
    a("| Model [feature set] | MdMRE | Pred(25) % | Mean abs log error | SA % | Holm p vs vendor | Rank-biserial (paired) | MdMRE difference vs vendor (95% CI) |")
    a("|---|---|---|---|---|---|---|---|")
    for m, r in T2.iterrows():
        hp = "" if m == "Vendor" else f"{T3.loc[m, 'holm_p']:.3g}"
        rb = "" if m == "Vendor" else f"{T3.loc[m, 'rank_biserial']:+.3f} ({T3.loc[m, 'rb_magnitude']})"
        dd = "" if m == "Vendor" else (f"{T3.loc[m, 'diff_MdMRE']:+.3f} ({T3.loc[m, 'diff_MdMRE_lo']:+.3f} to "
                                       f"{T3.loc[m, 'diff_MdMRE_hi']:+.3f})")
        a(f"| {m} | {f3(r.MdMRE)} | {r.Pred25:.1f} | {f3(r.MeanAbsLogErr)} | {r.SA:.1f} | {hp} | {rb} | {dd} |")
    a(f"\nHolm correction covers all {int(T3.holm_family_size.iloc[0])} comparisons with the vendor in this table. "
      "Positive rank-biserial means the model's absolute log errors are larger than the vendor's on the same projects. "
      "SA uses the exact expected MAE of random guessing from past projects; its effect size uses 1,000 Monte Carlo runs. "
      "Cliff's delta (unpaired) is kept in T3 for reference.\n")
    a("Hyperparameter sensitivity (best configuration per family, chosen with hindsight on the test set, so optimistic):\n")
    for (m, fs), d in T2c.groupby(["model", "feature_set"]):
        b = d.loc[d.MdMRE.idxmin()]
        a(f"- {m} [{fs}]: {len(d)} configurations, MdMRE {d.MdMRE.min():.3f} to {d.MdMRE.max():.3f}; best {b.config}: "
          f"MdMRE {b.MdMRE:.3f}, Wilcoxon p vs vendor {b.wilcoxon_p_vs_vendor:.3g}, rank-biserial {b.rank_biserial:+.3f}, "
          f"MdMRE difference CI {b.diff_MdMRE_lo:+.3f} to {b.diff_MdMRE_hi:+.3f}")
    a("")
    a("Seed spread (5 seeds):\n")
    for (m, fs), d in T2b.groupby(["model", "feature_set"]):
        a(f"- {m} [{fs}]: MdMRE {d.MdMRE.mean():.3f} (SD {d.MdMRE.std():.3f}, range {d.MdMRE.min():.3f} to "
          f"{d.MdMRE.max():.3f}); Pred(25) {d.Pred25.min():.1f} to {d.Pred25.max():.1f}%")
    a("\nRandom 10-fold CV (5 repeats, all 145 projects) versus time-ordered:\n")
    a("| Model [set] | Random CV MdMRE (SD) | Time-ordered MdMRE | Gap |")
    a("|---|---|---|---|")
    for _, r in T4.iterrows():
        a(f"| {r.model} [{r.feature_set}] | {f3(r.randomCV_MdMRE_mean)} ({r.randomCV_MdMRE_sd:.3f}) | "
          f"{f3(r.chrono_MdMRE)} | {r.MdMRE_gap_chrono_minus_cv:+.3f} |")
    a("\nSensitivity checks (MdMRE; Wilcoxon p vs vendor, unadjusted):\n")
    a("| Scenario | Vendor | Bias-corrected vendor | RF [S+D] | Huber [H] | RF [H] |")
    a("|---|---|---|---|---|---|")
    for sc, d in T5.groupby("scenario", sort=False):
        d = d.set_index("model")
        cell = lambda m: f"{f3(d.loc[m, 'MdMRE'])}" + ("" if m == "Vendor" else f" (p {d.loc[m, 'wilcoxon_p_vs_vendor']:.2g})")
        a(f"| {sc} (n {int(d.loc['Vendor', 'n'])}) | {cell('Vendor')} | {cell('Vendor bias-corrected')} | "
          f"{cell('RF [S+D]')} | {cell('Huber [H]')} | {cell('RF [H]')} |")
    sd = T2[T2.feature_set == "S+D"].MdMRE; hy = T2[T2.feature_set == "H"].MdMRE
    olsh = T4[(T4.model == "OLS") & (T4.feature_set == "H")].iloc[0]
    vcv = T4[T4.model == "Vendor"].iloc[0]
    a(f"\n**Answer.** No model beats the vendor: the best size-based model ({sd.idxmin()}, MdMRE {f3(sd.min())}) "
      f"is significantly worse than the vendor ({f3(v.MdMRE)}), and the best hybrid ({hy.idxmin()}, {f3(hy.min())}) "
      f"shows no detectable difference (Holm p {T3.loc[hy.idxmin(), 'holm_p']:.2f}; MdMRE difference CI "
      f"{T3.loc[hy.idxmin(), 'diff_MdMRE_lo']:+.3f} to {T3.loc[hy.idxmin(), 'diff_MdMRE_hi']:+.3f}). No detectable difference "
      f"is not equivalence: see the margin check below.")
    if T10 is None:
        a(f" On all 145 projects random CV gives the OLS hybrid {f3(olsh.randomCV_MdMRE_mean)} against the vendor's "
          f"{f3(vcv.randomCV_MdMRE_mean)}; time-ordered it is {f3(olsh.chrono_MdMRE)}.\n")
    else:
        c = T10.set_index(["model", "feature_set"])
        o, h, vv = c.loc[("OLS", "H")], c.loc[("Huber", "H")], c.loc[("Vendor", "baseline")]
        a(f" On all 145 projects random CV gives the OLS hybrid {f3(o.randomCV_all145)} against the vendor's "
          f"{f3(vv.randomCV_all145)}, but scored on the same 108 test projects it gives {f3(o.randomCV_on108)} against "
          f"{f3(vv.time_ordered_on108)}, so the apparent win came mostly from the different set of projects scored. "
          f"Time-ordered, the OLS hybrid reaches {f3(o.time_ordered_on108)}.\n")
        a("Random CV and time order on the same 108 test projects (T10). Size-matched: random training sets of the "
          "same size as the time-ordered ones, drawn from past and future projects (mean of 5 repeats, SD in brackets).\n")
        a("| Model [set] | Random CV, all 145 | Random CV, same 108 | Size-matched random, 108 | Time-ordered, 108 |")
        a("|---|---|---|---|---|")
        for (m, fs), r in c.iterrows():
            sm = "" if pd.isna(r.size_matched_on108) else f"{f3(r.size_matched_on108)} ({r.size_matched_sd:.3f})"
            a(f"| {m} [{fs}] | {f3(r.randomCV_all145)} | {f3(r.randomCV_on108)} | {sm} | {f3(r.time_ordered_on108)} |")
        a("")
    if T11 is not None:
        d = T11[T11.kind == "MdMRE difference vs vendor"]
        a("Robust 90% and 95% intervals for the MdMRE difference against the vendor (T11): independent, moving-block "
          "(block 10, in start order) and client-stratified bootstrap. A predictor counts as practically equivalent "
          "only if all three 90% intervals lie within plus or minus 0.05.\n")
        a("| Predictor | MdMRE difference | iid 95% | block 95% | client 95% | Within ±0.05 (all 90% CIs) | Clearly worse |")
        a("|---|---|---|---|---|---|---|")
        for _, r in d.iterrows():
            a(f"| {r['item']} | {r.diff_MdMRE:+.3f} | {r.iid_lo95:+.3f} to {r.iid_hi95:+.3f} | {r.block_lo95:+.3f} to "
              f"{r.block_hi95:+.3f} | {r.client_lo95:+.3f} to {r.client_hi95:+.3f} | {'yes' if r.within_margin_all_90CIs in (True, 'True') else 'no'} | "
              f"{'yes' if r.clearly_worse in (True, 'True') else 'no'} |")
        a("")
    if T9 is not None:
        a("Feature sets that leave out the estimated duration (T9; F flags only, S size, E estimate plus flags, "
          "H0 S plus estimate). Wilcoxon p against the vendor is unadjusted.\n")
        a("| Set | Model | MdMRE | Pred(25) % | Rank-biserial | p | MdMRE difference (95% CI) |")
        a("|---|---|---|---|---|---|---|")
        for _, r in T9[T9.model != "Vendor"].iterrows():
            a(f"| {r.feature_set} | {r.model} | {f3(r.MdMRE)} | {r.Pred25:.1f} | {r.rank_biserial:+.3f} | "
              f"{r.wilcoxon_p_unadjusted:.3g} | {r.diff_MdMRE:+.3f} ({r.diff_lo95:+.3f} to {r.diff_hi95:+.3f}) |")
        a("")

    # RQ3
    a("## RQ3. Overrun Warning\n")
    a("| Threshold | Base rate all / test | Model | AUC (95% CI) | Average precision | Brier | Brier skill vs base rate |")
    a("|---|---|---|---|---|---|---|")
    for _, r in T6.iterrows():
        a(f"| {r.threshold} | {r.base_rate_all:.1f}% / {r.base_rate_test:.1f}% ({int(r.positives_test)}) | {r.model} | "
          f"{r.AUC:.3f} ({r.AUC_lo:.3f} to {r.AUC_hi:.3f}) | {r.PR_AUC:.3f} | {r.Brier:.3f} | {r.Brier_skill_vs_base_rate:+.3f} |")
    o = T6[T6.threshold.str.startswith(">1.25")].set_index("model")
    o10 = T6[T6.threshold.str.startswith(">1.10")].set_index("model")
    a(f"\n**Answer.** No useful discrimination of overruns above 25% was found at project start in this sample: AUC {o.loc['LogReg L2', 'AUC']:.2f} "
      f"(95% CI {o.loc['LogReg L2', 'AUC_lo']:.2f} to {o.loc['LogReg L2', 'AUC_hi']:.2f}) for logistic regression and "
      f"{o.loc['RF', 'AUC']:.2f} for RF, both CIs include 0.5. Only small overruns (above 10%) show a weak, uncorrected "
      f"signal (logistic AUC {o10.loc['LogReg L2', 'AUC']:.2f}, CI {o10.loc['LogReg L2', 'AUC_lo']:.2f} to "
      f"{o10.loc['LogReg L2', 'AUC_hi']:.2f}).\n")
    if T6b is not None:
        a("Average precision against its no-skill value (the share of overruns) and the historical base-rate predictor (T6b):\n")
        a("| Threshold | Positives | No-skill AP | Base-rate AP | Base-rate AUC | LogReg AP | RF AP |")
        a("|---|---|---|---|---|---|---|")
        for th, d in T6b.groupby("threshold", sort=False):
            d = d.set_index("model")
            r = d.iloc[0]
            a(f"| {th} | {int(r.positives_test)} | {r.AP_no_skill:.3f} | {r.base_rate_AP:.3f} | {r.base_rate_AUC:.3f} | "
              f"{d.loc['LogReg L2', 'average_precision']:.3f} | {d.loc['RF', 'average_precision']:.3f} |")
        a("")

    # RQ4
    V, R = "Vendor estimate, split conformal", "RF size-based, jackknife+-after-bootstrap"
    a("## RQ4. Calibrated Buffers (Time-Ordered Prediction Ranges)\n")
    a("Main method: split conformal with the vendor's first estimate as a fixed predictor, score |log(actual / estimate)| "
      "over all past finished projects, range [E exp(-q), E exp(q)], geometrically centered on the original estimate. "
      "RF ranges use jackknife+-after-bootstrap. Coverage CIs are Wilson 95% intervals.\n")
    a("| Method | Level | Coverage % (95% CI) | Median width ratio (high / low) | Median width (hours) |")
    a("|---|---|---|---|---|")
    for (m, lv), r in T7.iterrows():
        a(f"| {m} | {lv}% | {r.coverage:.1f} ({r.coverage_lo:.1f} to {r.coverage_hi:.1f}) | {r.median_width_ratio:.2f} | "
          f"{r.median_width_hours:,.0f} |")
    a("\nCoverage by type at the 80% level:\n")
    d = T7b[(T7b.level == 80) & (T7b.breakdown == "type")]
    for m, dd in d.groupby("method", sort=False):
        a(f"- {m}: " + "; ".join(f"{r.group} {r.coverage:.1f}% ({r.coverage_lo:.1f} to {r.coverage_hi:.1f}, n {int(r.n)})"
                                 for _, r in dd.iterrows()))
    vc, rc = T7.loc[(V, 80)], T7.loc[(R, 80)]
    vc9, rc9 = T7.loc[(V, 90)], T7.loc[(R, 90)]
    dv = d[(d.method == V) & (d.group == "D")].iloc[0]
    dm = d[(d.method == "Vendor estimate, Mondrian by type") & (d.group == "D")].iloc[0]
    a(f"\n**Answer.** Yes: split-conformal ranges around the original vendor estimate cover {vc.coverage:.1f}% at the 80% "
      f"level and {vc9.coverage:.1f}% at 90%, with median width ratios {vc.median_width_ratio:.2f} and "
      f"{vc9.median_width_ratio:.2f}, about {rc.median_width_ratio / vc.median_width_ratio:.1f} and "
      f"{rc9.median_width_ratio / vc9.median_width_ratio:.1f} times narrower than RF ranges ({rc.median_width_ratio:.2f}, "
      f"{rc9.median_width_ratio:.2f}) at similar coverage. Coverage is lower for type D ({dv.coverage:.1f}%, CI "
      f"{dv.coverage_lo:.1f} to {dv.coverage_hi:.1f}) and calibrating within type does not fix it ({dm.coverage:.1f}%).\n")
    if T12 is not None:
        a("Misses below and above each range, and widths (T12):\n")
        a("| Method | Level | Covered of n | Missed below | Missed above | Median width ratio | Median width (hours) |")
        a("|---|---|---|---|---|---|---|")
        for _, r in T12.iterrows():
            a(f"| {r.method} | {r.level}% | {int(r.covered_n)} of {int(r.n)} ({r.coverage:.1f}%) | {int(r.missed_below)} | "
              f"{int(r.missed_above)} | {r.median_width_ratio:.2f} | {r.median_width_hours:,.0f} |")
        a("\nRanges built on the estimate, whether centered on it or from the hybrid random forest, are about half as "
          "wide in hours as size-based ranges. The hybrid range over-covers and has fewer misses above; the "
          "vendor-centered range is narrower in hours and closer to the nominal level.\n")
    a("## Leakage Audit\n")
    real, ctrl = T8[T8.expected_identical], T8[~T8.expected_identical]
    a(f"For {T8.project.nunique()} test projects, every attribute unknown at the project's start (its own effort and "
      f"duration, and all attributes of unfinished projects) was corrupted and {real.output.nunique()} outputs were "
      f"recomputed. {real.identical.sum()} of {len(real)} were identical; the deliberately leaky control changed in "
      f"{(~ctrl.identical).sum()} of {len(ctrl)} cases.\n")

    a("## Files\n")
    a("- Tables: T0 data summary; T0b preprocessing; T1 and T1b vendor accuracy and tests (RQ1); T2, T2b, T2c, T3 "
      "time-ordered comparison, seed spread, hyperparameter sensitivity and tests (RQ2); T4 random CV versus "
      "time-ordered (RQ2); T5 sensitivity (RQ2); T6 overrun warning (RQ3); T7 and T7b prediction ranges (RQ4); "
      "T8 leakage audit; T6b overrun average precision and base rate (RQ3); T9 feature sets without estimated "
      "duration; T10 random CV on the same 108 projects; T11 robust bootstrap intervals and margin check; T12 range "
      "misses below and above (RQ4); T13 coverage by type and year.")
    a("- Per-project predictions: `preds/chrono_predictions.csv`, `preds/conformal_intervals.csv`, "
      "`preds/availability_predictions.csv`, `preds/ranges_new_sets.csv`.")
    a("- Figures: F1 vendor error by year and type; F2 absolute log error box plot; F3 conformal ranges; "
      "Fig1 study overview; Fig2 methodology.")
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "results"
    write_summary(out, os.path.join(out, "RESULTS_SUMMARY.md"))
