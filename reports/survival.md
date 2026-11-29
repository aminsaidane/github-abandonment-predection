# How long do repositories keep going? Cox survival analysis (step 6)

The classifier answers "abandoned: yes or no?". This asks **how soon**, and it handles the exposure-time
problem by design: a repository created in 2023 has had less time to be abandoned than one from 2012, and
repositories still active at the snapshot are *censored* (known to have lasted at least that long) instead of
being treated as successes. Reproduce with `python -m src.survival` (about 3 minutes; `--n-boot 50` for a quick
check). Tables are in `reports/tables/survival_*.csv`, figures in `reports/figures/survival_*.png`, every
number below in `reports/survival_summary.json`.

## Set-up

- **Same inputs, same split.** The 14 inputs of the classifier, prepared with the same fitted transformer
  (log1p, standardised, language one-hot), and the classifier's train/test split (3,936 / 985 repositories).
  The test split is used only for evaluation.
- **Clock starts at month 6** (a "landmark"). The inputs describe months 0-6, so nothing after month 6 can
  leak into them. Plots show repo age in years.
- **Event.** A repository is abandoned once it has had no push for 365 days, the classifier's label. The event
  time is therefore *last push + 365 days*, so the earliest possible event is age 1 year (the curves are flat
  until then). Repositories still active at the snapshot (2025-09-13) are censored there. Nobody can be
  abandoned before month 6, so no repository is dropped (3,304 events in training, 827 in test).
- **Model.** Cox proportional hazards with a ridge penalty chosen by 5-fold cross-validation (0.1; the cross-validated
  C-index barely moves across the grid, 0.710-0.714). A **hazard ratio** (HR) is per +1 standard deviation of an
  input, other inputs held fixed: above 1 means abandonment comes sooner. Intervals are 95% bootstrap intervals
  (500 refits, all converged; the standardisation is kept fixed).
- **C-index** is the survival version of ROC AUC: the share of comparable pairs of repositories in which the one
  with the higher score is abandoned first. 0.5 is chance. It is **not** comparable to the classifier's AUC of
  0.779, so section 2 puts both on the same repositories.

## 1. What brings abandonment sooner

| Input | HR per +1 SD (95% interval) | Interval excludes 1 | HR on its own |
|---|---|---|---|
| Days since the last commit (at month 6) | 1.37 (1.33–1.43) | yes | 1.66 |
| Contributors * | 1.09 (1.04–1.14) | yes | 0.78 |
| Forks * | 1.06 (1.02–1.11) | yes | 0.92 |
| Pull requests opened * | 1.01 (0.97–1.05) | no | 0.75 |
| Contributors other than the owner * | 1.01 (0.97–1.05) | no | 0.74 |
| Issues and PRs closed | 0.99 (0.96–1.03) | no | 0.73 |
| Issues opened | 0.96 (0.93–1.00) | yes | 0.76 |
| Commits in the first 6 months | 0.96 (0.92–1.01) | no | 0.71 |
| Commits in the last 30 days of the window | 0.96 (0.92–1.00) | yes | 0.67 |
| Commits before creation (imported history) | 0.95 (0.92–0.98) | yes | 0.89 |
| Active weeks (out of 26) | 0.91 (0.88–0.95) | yes | 0.62 |
| People other than the owner who opened issues or PRs | 0.88 (0.84–0.92) | yes | 0.73 |
| Owned by an organization | 0.86 (0.83–0.89) | yes | 0.76 |

\* On its own this input goes with *later* abandonment; the sign flips once the overlapping inputs are held fixed,
exactly as in the classifier (contributors, forks and pull requests move together). Do not read these as
"more contributors speeds up abandonment". Language is one block of 16 terms (likelihood-ratio test
chi-square 51.2, p = 1.5e-5); against Python, shell (HR 0.74) and PHP (0.75) are later, Swift (1.27) and Jupyter
Notebook (1.21) sooner, and most intervals include 1 (`survival_language.csv`).

The picture matches the classifier: silence at the end of month 6 dominates (1 SD, about 69 days, raises the hazard
by 37%), then few active weeks, no outside issue or PR authors, and a personal rather than an organisation account.
Figure: `survival_hazard_ratios.png`.

## 2. Does it rank better than the classifier? No.

Test split, same 985 repositories, 95% bootstrap intervals (1,000 resamples):

| Score | C-index (time to abandonment) | ROC AUC (abandoned yes/no) |
|---|---|---|
| Cox score | 0.715 (0.697-0.735) | 0.771 |
| Classifier (logistic regression) | 0.709 (0.691-0.729) | 0.779 |
| Single rule: days since the last commit | 0.717 (0.696-0.739) | 0.737 |

The paired differences in C-index are within noise (Cox minus classifier: -0.001 to +0.012; Cox minus single rule:
-0.014 to +0.009). So the survival view **does not improve the ranking**; what it adds is the timing and the
treatment of censoring. The single rule matches both models on the time-to-event scale but falls behind on the yes/no scale
(0.737 against 0.771 and 0.779), the question the classifier was built for.

## 3. Where the model is right and wrong

**Risk groups (test, split at the training terciles of the Cox score).** Share of repositories not yet abandoned
at a given age, observed (Kaplan-Meier) against predicted. Figure: `survival_curves.png`.

| Risk group | Repo age | Repos still at risk | Observed | Predicted |
|---|---|---|---|---|
| lower risk | 2 years | 278 | 81.5% | 72.6% |
| lower risk | 3 years | 234 | 72.2% | 63.7% |
| lower risk | 5 years | 133 | 49.6% | 48.1% |
| middle | 2 years | 164 | 53.1% | 49.9% |
| middle | 3 years | 116 | 40.6% | 37.4% |
| middle | 5 years | 65 | 24.1% | 20.0% |
| higher risk | 2 years | 107 | 31.5% | 33.9% |
| higher risk | 3 years | 75 | 23.7% | 21.7% |
| higher risk | 5 years | 35 | 12.3% | 8.2% |

The ordering is clear and large: by age 3, 72% of the lower-risk group is still going against 24% of the higher-risk
group. The model is too pessimistic for the lower-risk group at ages 2-3 (81.5% observed against 72.6% predicted
at age 2). For the other cells the prediction is within about 4 points of the observed value, except the higher-risk
group at age 5 (12.3% against 8.2%, based on 35 repositories).

**The effect of early silence fades (proportional hazards fails).** 5 of 29 inputs violate the proportional-hazards
test after Bonferroni correction (days since last commit, commits, commits in the last 30 days, outside
issue or PR authors, organisation); the first is by far the strongest (chi-square 181). Refitting on events
before and after age 2 years (1,823 and 1,481 events):

| Input | HR before age 2 | HR after age 2 |
|---|---|---|
| Days since the last commit | 1.53 | 1.11 |
| Active weeks | 0.85 | 0.93 |
| Outside issue or PR authors | 0.86 | 0.95 |
| Organisation | 0.84 | 0.90 |
| Contributors | 1.08 | 1.04 |

So one hazard ratio per input is an average. Early signals mostly decide *who stops soon*; their pull weakens as a
repository ages. This probably contributes to the lower-risk miscalibration above.

**Exposure time does not change the message.** The test C-index by creation period is 0.70 (up to 2017),
0.69 (2018-19), 0.76 (2020-21) and 0.74 (2022-23), with no downward trend for the recent repositories. Refitting
stratified by creation period moves no coefficient by more than 0.03 on the log scale (correlation with the main
coefficients 0.996).

## 4. Among repositories that kept going, the first six months predict little

The alternative clock measures time to the **last push** and keeps only repositories still pushed to after
month 6 (63% of training; it conditions on a later push, so it is a check, not a replacement). Test C-index
**0.601 (0.572-0.630)**, against 0.583 for the single rule. Days since the last commit still has HR 1.12
(1.05-1.19), and the coefficients correlate 0.80 with the main model (`survival_hazard_ratios_stopped.csv`).
In other words, most of the predictive power comes from separating the repositories that stop almost at once from
those that do not; once a repository is past that point, its first six months say much less about how long it lasts.

## Limits

- The event time is last push + 365 days, so abandonment is only recognised a year after the last push, and
  repositories that went dormant but came back are counted by their final silence only.
- Active repositories with a last push 1-12 months before the snapshot are censored at the snapshot although some
  have already stopped; the label has the same blind spot.
- The proportional-hazards assumption fails for the strongest input, so hazard ratios are averages over time (section 3).
- The Kaplan-Meier values at age 5 for the higher-risk group rest on 35 repositories.
- Same population as everywhere else: public repositories with 5+ stars, created 2009-2023.
