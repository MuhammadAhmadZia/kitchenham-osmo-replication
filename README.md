# Vendor Estimates Versus Machine Learning in Offshore Software Maintenance Outsourcing: Replication Package

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24635273.svg)](https://doi.org/10.5281/zenodo.24635273)

Archived on Zenodo. All versions (always resolves to the latest): [10.5281/zenodo.24635273](https://doi.org/10.5281/zenodo.24635273). Version 1.0.0 (submitted manuscript): [10.5281/zenodo.24635274](https://doi.org/10.5281/zenodo.24635274). Each later version has its own DOI, listed on the Zenodo page.

This repository reproduces every table and figure of the paper below. The study asks whether machine learning (ML), trained only on projects already finished when a new project starts, can beat an outsourcing vendor's own first effort estimate or flag its overruns, and whether the vendor's own past errors can put a calibrated range (a buffer) around that estimate.

## The Paper

**Vendor Estimates Versus Machine Learning in Offshore Software Maintenance Outsourcing**

Authors: Atif Ikram<sup>1,2</sup>, Masita Jalil<sup>2,*</sup>, Ahmad Salman Khan<sup>3</sup>, Muhammad Hassan<sup>4,5</sup> and Asef Mohammad Ali Al Khateeb<sup>6</sup>

1. Department of Computer Science & IT, The University of Lahore, Lahore 54600, Pakistan
2. Faculty of Computer Science and Mathematics, Universiti Malaysia Terengganu, Kuala Terengganu, Malaysia
3. Department of Software Engineering, University of Lahore, Lahore 54600, Pakistan
4. Faculty of Computing, Universiti Teknologi Malaysia, Johor Bahru 81310, Malaysia
5. Arabian Drilling Company, Al-Khobar 34434, Saudi Arabia
6. Department of Computer Science, Faculty of Computer Science and Information Technology, Jerash University, Jerash 26150, Jordan

\* Corresponding author: Masita Jalil (masita@umt.edu.my)

Status: manuscript under review (revised after the first round of reviews). The full reference will be added here once the paper is published. Version 1.1.1 of this package matches the revised manuscript; see Version History.

## Maintainer

This repository is maintained by **Muhammad Ahmad Zia** ([ahmadzia.com](https://ahmadzia.com), ORCID [0000-0002-3208-6246](https://orcid.org/0000-0002-3208-6246)), The University of Lahore.

The maintainer is **not an author of the paper**. He maintains the code, the notebook and the result files in this repository with the authors' permission. All credit for the research belongs to the authors listed above.

- Questions about the paper: contact the corresponding author.
- Questions about running the code, or problems with this repository: open an issue here or contact the maintainer through [ahmadzia.com](https://ahmadzia.com).

## Contents

| Path | What it is |
|---|---|
| `notebooks/Kitchenham_OSMO_Colab.ipynb` | Self-contained Google Colab notebook. Runs every step, saves each result to Google Drive as it finishes, skips finished steps on a rerun, and downloads a results zip at the end. |
| `src/kosmo.py` | Study code: data loading, the time-ordered evaluation, all models, statistics, Steps 1 to 7 and figures F1 to F3. |
| `src/revision.py` | Step 7, the analyses added in the revision: feature sets without estimated duration (T9), random CV on the same 108 projects with a size-matched control (T10), block and client bootstrap intervals with a margin check (T11), range misses below and above (T12), coverage by type and year (T13) and overrun average precision against a historical base rate (T6b). |
| `src/method_figs.py` | The two methodology figures (Fig. 1 overview, Fig. 2 methodology). Fig. 1 reads its numbers from the result tables. |
| `src/make_summary.py` | Writes `RESULTS_SUMMARY.md` from the result tables. |
| `src/leakage_audit.py` | Leakage audit: corrupts everything unknown at a project's start and checks that no prediction, probability or range changes (writes T8). |
| `data/kitchenham.arff` | The dataset, byte-identical to the pinned GitHub copy (see Data). |
| `results/tables/` | All result tables as CSV (T0 to T13). |
| `results/preds/` | Per-project predictions and ranges, for checking any number: `chrono_predictions.csv`, `conformal_intervals.csv`, `availability_predictions.csv` (sets F, S, E, H0) and `ranges_new_sets.csv` (random forest ranges on sets H0 and S). The per-project leakage-audit rows are all in `results/tables/T8_leakage_audit.csv`. |
| `results/figures/` | Result figures F1 to F3 and methodology figures Fig. 1 and Fig. 2, all 300 dpi PNG. |
| `results/environment.json` | Library versions, seeds and the data SHA-256 used for the reported results. |
| `results/RESULTS_SUMMARY.md` | Every key number and a short answer to each research question. |
| `requirements.txt` | Exact library versions used. |

## Data

- Kitchenham dataset: B. Kitchenham, S. L. Pfleeger, B. McColl, and S. Eagan, "An empirical study of maintenance and development estimation accuracy," *Journal of Systems and Software*, vol. 64, no. 1, pp. 57 to 77, 2002. 145 projects from Computer Sciences Corporation, started 1994 to 1998.
- Source used here: `https://raw.githubusercontent.com/Derek-Jones/Software-estimation-datasets/e3fbd4faa2a5aec94b06535369664c3ebbcbac39/kitchenham.arff`. Another copy is on Zenodo (PROMISE record 268457).
- SHA-256: `0832342b248418cca324cebe77d86d2f90ae223c1119af9360783bdbad0b2ac0`. The file starts with a UTF-8 byte-order mark. Some upload tools strip those 3 bytes, which gives `ef1c416a35b7165da71efd7d4c23ff15534111f128b005441e57f1f6136efeb5` for the same content; the code accepts both and rejects anything else.
- No login or credentials are needed.

## Research Questions and Where the Answers Are

| Question | Tables | Figures |
|---|---|---|
| RQ1. How accurate are the vendor's first estimates by project type, estimation method and year? | T1, T1b | F1 |
| RQ2. Trained only on projects finished before a new one starts, does ML beat the vendor? Does a hybrid that uses the estimate help? How does random cross-validation compare on the same test projects? | T2, T2b, T2c, T3, T4, T5, T9, T10, T11 | F2 |
| RQ3. Can information known at project start flag estimates that will overrun by more than 25%? | T6, T6b | |
| RQ4. Can conformal prediction place a range around the vendor estimate that covers actual effort at 80% and 90%, and how wide is it compared with ML-based ranges? | T7, T7b, T12, T13 | F3 |
| Data preparation and leakage checks | T0, T0b, T8 | |

## How to Run

### Option A: Google Colab (no installation)

1. Go to [colab.research.google.com](https://colab.research.google.com) and sign in with a Google account.
2. Click **File > Upload notebook** and choose `notebooks/Kitchenham_OSMO_Colab.ipynb` from this package.
3. Click **Runtime > Run all**.
4. When asked, click **Connect to Google Drive** and allow access. Results are saved to `MyDrive/Kitchenham_OSMO/` as each step finishes.
5. Wait about 25 to 30 minutes. No GPU is needed.
6. `Kitchenham_OSMO_results.zip` downloads at the end; a copy stays in the Drive folder.

If Colab disconnects, run all cells again. Finished steps are skipped. To redo one step, delete its CSV or PNG from the Drive folder and run again.

Colab uses its own library versions, so a few numbers may differ in the third decimal from `results/`. For exact reproduction use Option B with `requirements.txt`.

### Option B: Local Python (3.11 or newer)

Run these commands from the folder that contains this README:

```bash
python -m venv .venv
source .venv/bin/activate            # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/kosmo.py --data data/kitchenham.arff --out results_new --steps 1 2 3a 3b 3c 3d 4 5 7 6
python src/leakage_audit.py --data data/kitchenham.arff --out results_new
python src/method_figs.py results_new/tables results_new/figures
python src/make_summary.py results_new
```

Outputs go to `results_new/`, which you can compare with `results/`. Each step skips itself when its outputs already exist.

Measured run times on a 2-core machine: Step 1 and Step 2 under 1 s each, Step 3a 45 s, Step 3b 139 s, Step 3c 108 s, Step 3d 150 s, Step 4 45 s, Step 5 33 s, Step 7 296 s, leakage audit 486 s (resumable; `--time-budget` limits one run); about 23 minutes in all.

## Method in Brief

- **Time-ordered rule.** For each project, models are trained only on projects whose end date (start plus actual duration) is before that project's start date. A project is scored only when at least 20 such projects exist, which gives 108 test projects; the first starts on 1 October 1995. Missing estimated durations (3 projects) are filled with the median of past projects only.
- **Feature sets** (all known at project start). S: log adjusted function points, type D and P flags, client 2 flag, estimation method EO flag. S+D: S plus log estimated duration (estimated completion date minus start date, at least 1 day). H (hybrid): S+D plus log first estimate. Checks without the estimated duration, in case it was fixed after the first estimate: F (the flags of S only), E (F plus log first estimate) and H0 (S plus log first estimate).
- **Baselines.** The vendor's first estimate; the estimate multiplied by the median past ratio of actual effort to first estimate; median past hours per function point times function points.
- **Learners** (fitted on log effort). OLS; Huber regression; kNN with k = 1, 3, 5 on standardized features; CART (minimum leaf 5); random forest (300 trees, minimum leaf 3); LightGBM (200 trees, 7 leaves, learning rate 0.05, minimum child samples 5).
- **Accuracy and tests.** MAE, MdAE, MdMRE, Pred(25), mean absolute log error, standardized accuracy against random guessing from past projects (Shepperd and MacDonell 2012; exact expected MAE of random guessing, effect size from 1,000 Monte Carlo runs); Wilcoxon signed-rank test on absolute log error against the vendor, with Holm correction over all 26 comparisons in T3; matched-pairs rank-biserial correlation as the paired effect size (Cliff's delta kept for reference); paired bootstrap 95% CIs (2,000 resamples) for the difference in MdMRE and in mean absolute log error. Random forest and LightGBM are repeated with 5 seeds. A hyperparameter grid (RF 6, LightGBM 9, Huber 4 configurations) gives an optimistic, hindsight-best bound (T2c). Random 10-fold cross-validation (5 repeats) is run for comparison and scored both on all 145 projects and on the same 108 test projects; a size-matched control trains each test project on a random set of other projects, past or future, of the same size as its time-ordered training set (5 repeats). Robust intervals for the MdMRE difference use a moving-block bootstrap (block 10, circular, in start order) and a client-stratified bootstrap besides the independent one; a predictor counts as practically equivalent to the vendor only if all three 90% intervals lie within plus or minus 0.05. Sensitivity: moving windows of the last 20, 30 and 40 finished projects; excluding the largest project; client 2 only.
- **Overrun warning.** Labels for actual effort above 1.10, 1.25 and 1.50 times the first estimate; L2 logistic regression and random forest on set H plus the productivity gap, log(first estimate / adjusted FP) minus the median past log(effort / adjusted FP) (positive when the estimate allows more hours per function point than history); AUC with a 95% percentile bootstrap CI (2,000 resamples of the 108 test projects, with replacement, not stratified by outcome; single-class resamples are dropped, and none occurred), average precision (`average_precision_score`; its no-skill value is the share of overruns), and Brier score. The historical base-rate predictor (the past share of overruns) is reported with its own AUC and average precision (T6b).
- **Prediction ranges.** Main method: split-conformal prediction with the vendor's first estimate as a fixed predictor. The estimate is not fitted to any project in the data, so all past finished projects are calibration points; the score is |log(actual / estimate)|, q is its ceil((1 - α)(n + 1))-th smallest value, and the range [E exp(-q), E exp(q)] is geometrically centered on the original estimate, with coverage at least 1 - α under exchangeability. Variants: Mondrian (within project type); a bias-adjusted split version whose center is fitted on the older half of past projects and calibrated on the newer half; and the in-sample median version of the first draft, which has no formal guarantee and is kept for transparency. ML ranges: random forests on sets S+D and H, and on S and H0 without the estimated duration, with jackknife+-after-bootstrap (Kim, Xu and Barber 2020), which pairs each calibration residual only with trees that did not see that project. Like the vendor range, it is built for the nominal level 1 - α; its worst-case guarantee is 1 - 2α (with a random number of trees), so the comparison between the two rests on their empirical coverage. α = 0.2 and 0.1; coverage CIs are Wilson intervals, with moving-block bootstrap intervals as a check. Misses below and above each range and median widths in hours are in T12.
- **Leakage audit.** For every one of the 108 test projects, the project's own effort and duration and every attribute of every unfinished project are corrupted, and all 76 outputs for that project are recomputed: every baseline and learner prediction on sets S, S+D, H, F, E and H0, overrun probabilities at the three thresholds, the vendor's split, Mondrian, bias-adjusted and in-sample range widths, and the random forest range limits on S+D, H, H0 and S at both levels. All must stay identical. A deliberately leaky model trained on all other projects is included as a control and must change.
- **Seeds.** 42 for every random step; repeats use 42 to 46.

## Notes for Readers

- The meanings of the project-type codes other than D and P, and of the estimation-method codes, follow Kitchenham et al. (2002). The analysis only uses D, P and Other for types, and EO, A and Other for methods.
- One project (Project 141) has an estimated completion date before its start date; its estimated duration is clipped to 1 day.
- LightGBM results do not vary with the seed, because no row or column subsampling is used.

## Version History

- **v1.1.1** Keeps the paper's original title, which the journal does not allow to change during revision; the paper's text now describes the data as a historical software outsourcing case. No code or result changes.
- **v1.1.0** (revision after the first round of reviews). New Step 7 (`src/revision.py`) with tables T6b and T9 to T13; leakage audit extended from 36 to 76 outputs per project; overrun results report average precision and a historical base-rate predictor; Figure F1 now plots log(first estimate / actual effort), so values above zero are overestimates; Figure F3 adds the hybrid random forest range; Fig. 1 and Fig. 2 updated. All results of v1.0.0 are reproduced unchanged.
- **v1.0.0** First release, with the submitted manuscript.

## License

Code, notebook, tables and figures: MIT License (see `LICENSE`). The dataset keeps its own terms and is credited to Kitchenham et al. (2002). The paper's text and findings belong to its authors.

---

Repository maintained by Muhammad Ahmad Zia, [ahmadzia.com](https://ahmadzia.com) (maintainer only, not an author of the paper).
