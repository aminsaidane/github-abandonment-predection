"""Step 6: survival (Cox) analysis -- how long does a repository keep going, and what shortens it?

The classifier answers "abandoned: yes or no?". This asks "how soon?", and it handles the exposure-time
problem by design: a repo created in 2023 has had less time to be abandoned than one from 2012, and
censoring (repos still active at the snapshot) is part of the model instead of being ignored.

Run from the repo root:

    python -m src.survival                  # ~5 min (500 bootstrap refits for each of two models)
    python -m src.survival --n-boot 50      # quick check

Set-up (read this before the numbers)
    Inputs      the same 14 inputs as the classifier (first 6 months + facts known at creation), prepared with
                the same fitted transformer (log1p, standardised, language one-hot). The train/test split is the
                classifier's split (same seed), and the test split is touched only for evaluation.
    Clock       starts at month 6 (a "landmark"): the inputs describe months 0-6, so nothing after month 6 can leak
                into them. Time is measured in days after month 6, the plots show repo age in years.
    Event       a repo is abandoned once it has had no push for 365 days (the classifier's label). The event time
                is therefore  last push + 365 days  (earliest possible event: age 1 year). Repos still active at the
                snapshot are censored at the snapshot. Nobody can be abandoned before month 6, so nobody is dropped.
    Model       Cox proportional hazards with a ridge penalty chosen by 5-fold cross-validation on the training split.
                exp(coef) is the hazard ratio per +1 standard deviation: > 1 means abandonment comes sooner.
    Check       "alternative clock": time = age at the LAST PUSH, for repos still pushed to after month 6 only. That drops
                the 37% that stopped inside month 6 (and so conditions on a later push); it asks what shortens life
                among repos that got going, and shows the main result is not only the early stoppers.

Outputs (reports/)
    tables/survival_hazard_ratios.csv        one row per input (language grouped), 95% bootstrap interval
    tables/survival_language.csv             the language effects (vs the reference language)
    tables/survival_comparison.csv           test C-index and AUC of the Cox score, the classifier and the single rule
    tables/survival_groups.csv               observed vs predicted survival by risk group at ages 2, 3 and 5 years
    tables/survival_periods.csv              test C-index by creation period + stratified-fit check
    tables/survival_ph_test.csv              proportional-hazards test (Schoenfeld residuals)
    tables/survival_split_time.csv           hazard ratios of the top inputs before and after age 2 years
    tables/survival_hazard_ratios_stopped.csv  the same table for the alternative clock
    survival_summary.json                    every number quoted in reports/survival.md
    figures/survival_hazard_ratios.png, survival_curves.png
"""
import argparse
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import concordance_index
from scipy.stats import chi2
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from dashboard.features import LABELS
from src import config
from src.predict import load_final_model
from src.preprocess import get_early_train_test

warnings.filterwarnings("ignore")
SEED = config.RANDOM_STATE
LANDMARK = 182          # days: end of the 6-month window, time zero of the clock
GAP = 365               # days without a push that define "abandoned"
LANG_PREFIX = "language_group_"
PENALIZER_GRID = [0.0, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
SPLIT_AGE = 730         # days: age 2 years, for the early/late hazard-ratio check
HORIZONS = {"2 years": 730, "3 years": 1095, "5 years": 1826}   # repo age
MIN_AT_RISK = 30        # do not quote a Kaplan-Meier value backed by fewer repos than this
PERIODS = [("<= 2017", 0, 2017), ("2018-2019", 2018, 2019), ("2020-2021", 2020, 2021), ("2022-2023", 2022, 2023)]
RISK_NAMES = ["lower risk", "middle", "higher risk"]


def label(name):
    return LABELS.get(name, name)


# ------------------------------------------------------------------ data
def last_push_age(X):
    """Age in days at the last push (imported repos pushed before their creation date are clipped to 0)."""
    return (X["repo_age_days"] - X["days_since_last_push"]).clip(lower=0)


def survival_times(X, y, clock="declared"):
    """(duration after month 6 in days, event 0/1, keep-mask) for one of the two clocks."""
    stop, age, ev = last_push_age(X).values, X["repo_age_days"].values, y.values
    if clock == "declared":
        T = np.where(ev == 1, stop + GAP, age) - LANDMARK
        keep = np.ones(len(X), dtype=bool)
    else:                                   # "stopped": age at the last push, repos still pushed to after month 6
        keep = stop > LANDMARK
        T = np.where(ev == 1, stop, age) - LANDMARK
    return pd.Series(T, index=X.index), pd.Series(ev, index=X.index), keep


def prepare(pipe, cols, X_tr, X_te):
    """Final model's transformer, fitted on the training split. One language column is dropped as the reference
    (Cox has no intercept, so the full one-hot set would be redundant)."""
    prep = clone(pipe.named_steps["prep"]).fit(X_tr[cols])
    names = prep.get_feature_names_out()
    Z_tr = pd.DataFrame(prep.transform(X_tr[cols]), columns=names, index=X_tr.index)
    Z_te = pd.DataFrame(prep.transform(X_te[cols]), columns=names, index=X_te.index)
    lang = [c for c in names if c.startswith(LANG_PREFIX)]
    ref = Z_tr[lang].sum().idxmax()
    return Z_tr.drop(columns=[ref]), Z_te.drop(columns=[ref]), ref


def frame(Z, T, E):
    d = Z.copy()
    d["T"], d["E"] = T.values, E.values
    return d


def fit_cox(d, penalizer, **kw):
    return CoxPHFitter(penalizer=penalizer).fit(d, "T", "E", **kw)


def numeric_cols(Z):
    return [c for c in Z.columns if not c.startswith(LANG_PREFIX)]


def language_cols(Z):
    return [c for c in Z.columns if c.startswith(LANG_PREFIX)]


# ------------------------------------------------------------------ fitting
def choose_penalizer(d, n_splits=5):
    """5-fold cross-validated C-index on the training split, over a small grid."""
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=SEED)
    rows = []
    for pen in PENALIZER_GRID:
        cs = []
        for tr, va in skf.split(d, d["E"]):
            m = fit_cox(d.iloc[tr], pen)
            cs.append(concordance_index(d["T"].iloc[va], -m.predict_log_partial_hazard(d.iloc[va].drop(columns=["T", "E"])),
                                        d["E"].iloc[va]))
        rows.append(dict(penalizer=pen, cv_c_index=np.mean(cs), cv_sd=np.std(cs)))
    cv = pd.DataFrame(rows)
    return float(cv.loc[cv["cv_c_index"].idxmax(), "penalizer"]), cv


def _boot_fit(d, penalizer, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), len(d))
    try:
        return fit_cox(d.iloc[idx], penalizer).params_
    except Exception:
        return None


def bootstrap_coefs(d, penalizer, n_boot):
    """Refit the Cox model on bootstrap resamples of the training rows (the standardisation is kept fixed)."""
    seeds = np.random.SeedSequence(SEED).generate_state(n_boot)
    out = Parallel(n_jobs=2)(delayed(_boot_fit)(d, penalizer, int(s)) for s in seeds)
    ok = [o for o in out if o is not None]
    print(f"  bootstrap: {len(ok)}/{n_boot} refits converged")
    return pd.DataFrame(ok)


def hazard_table(cph, d, boot, penalizer):
    """One row per numeric input: HR per +1 SD with a 95% bootstrap interval, plus the stand-alone direction."""
    Z = d.drop(columns=["T", "E"])
    rows = []
    for f in numeric_cols(Z):
        lo, hi = boot[f].quantile([0.025, 0.975])
        alone = fit_cox(d[[f, "T", "E"]], 0.0).params_[f]          # the feature on its own
        coef = float(cph.params_[f])
        rows.append(dict(feature=f, label=label(f), coef=coef, hazard_ratio=np.exp(coef),
                         hr_low=np.exp(lo), hr_high=np.exp(hi), excludes_one=bool(lo > 0 or hi < 0),
                         alone_hazard_ratio=np.exp(alone), sign_flips_vs_alone=bool(np.sign(alone) != np.sign(coef)),
                         share_boot_same_sign=float((np.sign(boot[f]) == np.sign(coef)).mean())))
    return pd.DataFrame(rows).sort_values("coef", ascending=False)


def language_effects(cph, d, ref, boot):
    Z = d.drop(columns=["T", "E"])
    n_ref = len(Z) - int(Z[language_cols(Z)].sum().sum())      # the one-hot columns sum to 1, so the rest is the reference
    rows = [dict(language=ref[len(LANG_PREFIX):] + " (reference)", n=n_ref, coef=0.0, hazard_ratio=1.0, ci_low=np.nan, ci_high=np.nan)]
    for f in language_cols(Z):
        lo, hi = boot[f].quantile([0.025, 0.975])
        rows.append(dict(language=f[len(LANG_PREFIX):], n=int(Z[f].sum()), coef=float(cph.params_[f]),
                         hazard_ratio=float(np.exp(cph.params_[f])), ci_low=float(np.exp(lo)), ci_high=float(np.exp(hi))))
    return pd.DataFrame(rows).sort_values("coef", ascending=False)


def language_lr_test(d):
    """Likelihood-ratio test of the 16 language terms (unpenalised fits, so the test is valid)."""
    full = fit_cox(d, 0.0)
    red = fit_cox(d.drop(columns=language_cols(d.drop(columns=["T", "E"]))), 0.0)
    stat = 2 * (full.log_likelihood_ - red.log_likelihood_)
    df = len(language_cols(d.drop(columns=["T", "E"])))
    return dict(lr_stat=float(stat), df=int(df), p_value=float(chi2.sf(stat, df)))


# ------------------------------------------------------------------ evaluation
def boot_c_indices(T, E, scores, n_boot=1000):
    """Test-set bootstrap of the C-index for several risk scores on the SAME resamples (so differences are paired)."""
    rng = np.random.default_rng(SEED)
    T, E = np.asarray(T), np.asarray(E)
    out = {k: [] for k in scores}
    for _ in range(n_boot):
        idx = rng.integers(0, len(T), len(T))
        for k, s in scores.items():
            out[k].append(concordance_index(T[idx], -np.asarray(s)[idx], E[idx]))
    return {k: np.array(v) for k, v in out.items()}


def comparison_table(T, E, y, scores, n_boot=1000):
    """Test C-index (time-to-event view) and ROC AUC (yes/no view) of each score, on the same repos."""
    boots = boot_c_indices(T, E, scores, n_boot)
    rows = []
    for k, s in scores.items():
        c = concordance_index(T, -np.asarray(s), E)
        lo, hi = np.percentile(boots[k], [2.5, 97.5])
        rows.append(dict(score=k, c_index=c, c_low=lo, c_high=hi, roc_auc_abandoned=roc_auc_score(y, s)))
    t = pd.DataFrame(rows)
    keys = list(scores)
    diffs = {f"{keys[0]} - {k}": np.percentile(boots[keys[0]] - boots[k], [2.5, 97.5]).tolist() for k in keys[1:]}
    return t, diffs


def group_table(cph, d_te, cuts):
    """Observed (Kaplan-Meier) vs Cox-predicted survival by risk group, at repo ages of 2, 3 and 5 years."""
    Z_te = d_te.drop(columns=["T", "E"])
    risk = cph.predict_log_partial_hazard(Z_te)
    g = pd.cut(risk, [-np.inf, *cuts, np.inf], labels=RISK_NAMES)
    rows = []
    for name in RISK_NAMES:
        m = (g == name).values
        km = KaplanMeierFitter().fit(d_te["T"][m], d_te["E"][m])
        for hname, age in HORIZONS.items():
            t = age - LANDMARK
            at_risk = int((d_te["T"][m] >= t).sum())
            pred = float(predicted_survival(cph, Z_te[m], [t]).mean(axis=1).iloc[0])
            obs = float(km.predict(t)) if at_risk >= MIN_AT_RISK else np.nan
            rows.append(dict(risk_group=name, horizon=hname, n=int(m.sum()), n_at_risk=at_risk,
                             observed_survival=obs, predicted_survival=pred))
    return pd.DataFrame(rows), g


def period_table(cph, d_te, created_year):
    Z_te = d_te.drop(columns=["T", "E"])
    risk = cph.predict_log_partial_hazard(Z_te)
    rows = []
    for name, lo, hi in PERIODS:
        m = ((created_year >= lo) & (created_year <= hi)).values
        rows.append(dict(created=name, n=int(m.sum()), events=int(d_te["E"][m].sum()),
                         c_index=concordance_index(d_te["T"][m], -risk[m], d_te["E"][m])))
    return pd.DataFrame(rows)


def stratified_check(d, created_year, penalizer, base_params):
    """Same model stratified by creation period: does the exposure-time mix change what the inputs say?"""
    d2 = d.copy()
    d2["period"] = pd.cut(created_year, [0, 2017, 2019, 2021, 2100], labels=False).values
    m = CoxPHFitter(penalizer=penalizer).fit(d2, "T", "E", strata=["period"])
    feats = numeric_cols(d.drop(columns=["T", "E"]))
    diff = (m.params_[feats] - base_params[feats]).abs()
    return dict(max_abs_log_hr_change=float(diff.max()), feature_of_max_change=diff.idxmax(),
                corr_of_coefficients=float(np.corrcoef(m.params_[feats], base_params[feats])[0, 1]))


def ph_test(d):
    """Schoenfeld-residual test on the unpenalised fit (the assumption concerns the model, not the penalty)."""
    m = fit_cox(d, 0.0)
    r = proportional_hazard_test(m, d, time_transform="rank").summary
    return r.rename_axis("covariate").reset_index()[["covariate", "test_statistic", "p"]]


def split_time_check(d, penalizer, features):
    """Hazard ratios of the main inputs in two periods: events before age 2 years, and after (left-truncated)."""
    cut = SPLIT_AGE - LANDMARK
    early = d.copy()
    early["E"] = ((d["T"] <= cut) & (d["E"] == 1)).astype(int)
    early["T"] = d["T"].clip(upper=cut)
    late = d[d["T"] > cut].copy()
    late["entry"] = cut
    m_e = fit_cox(early, penalizer)
    m_l = CoxPHFitter(penalizer=penalizer).fit(late, "T", "E", entry_col="entry")
    rows = [dict(feature=f, label=label(f), hr_before_age2=float(np.exp(m_e.params_[f])), hr_after_age2=float(np.exp(m_l.params_[f])))
            for f in features]
    return pd.DataFrame(rows), int(early["E"].sum()), int(late["E"].sum()), len(late)


# ------------------------------------------------------------------ figures
def fig_hazard_ratios(t, path, title_extra=""):
    t = t.sort_values("coef")
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    y = np.arange(len(t))
    colors = np.where(t["coef"] > 0, "#c8412f", "#2f6db5")
    ax.hlines(y, t["hr_low"], t["hr_high"], color=colors, lw=2, alpha=0.55)
    ax.scatter(t["hazard_ratio"], y, c=colors, s=45, zorder=3)
    ax.axvline(1, color="grey", lw=1, ls="--")
    names = [f"{l}{' *' if f else ''}{'' if e else '  (interval includes 1)'}"
             for l, e, f in zip(t["label"], t["excludes_one"], t["sign_flips_vs_alone"])]
    ax.set_yticks(y, names)
    ax.set_xlabel("Hazard ratio of abandonment per +1 standard deviation, other inputs held fixed")
    ax.set_title("What brings abandonment sooner" + title_extra + "\n(Cox model, training split, 95% bootstrap interval)", fontsize=11)
    ax.text(0.99, 0.01, "left: abandonment comes later   |   right: abandonment comes sooner", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color="grey")
    fig.text(0.01, 0.005, "* On its own this input goes with LATER abandonment; the sign flips only once the other inputs are held fixed (they overlap).",
             fontsize=8, color="dimgrey")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def predicted_survival(cph, Z, times):
    """Cox survival curves. lifelines returns the first event's value for times before the first event; the true
    survival there is 1 (nobody can be abandoned before the earliest event time), so set it explicitly."""
    times = np.asarray(times)
    sf = cph.predict_survival_function(Z, times=times)
    sf.loc[times < cph.baseline_survival_.index.min()] = 1.0
    return sf


def _age_years(t_days):
    return (np.asarray(t_days) + LANDMARK) / 365.25


def _what_if(cph, base, feature, values_z, labels, ax, times):
    """Predicted survival curve of a typical repo (all inputs at the training average) changing one input."""
    rows = base.copy()
    rows = pd.concat([rows] * len(values_z), ignore_index=True)
    rows[feature] = values_z
    sf = predicted_survival(cph, rows, times)
    for i, lab in enumerate(labels):
        ax.step(_age_years(times), sf.iloc[:, i].values, where="post", label=lab, lw=1.8)


def fig_curves(cph, d_tr, d_te, groups, raw_days, path):
    Z_tr = d_tr.drop(columns=["T", "E"])
    times = np.unique(np.linspace(1, d_te["T"].max(), 400).astype(int))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    ax = axes[0]
    colors = {"lower risk": "#2f6db5", "middle": "#8c8c8c", "higher risk": "#c8412f"}
    for name in RISK_NAMES:
        m = (groups == name).values
        km = KaplanMeierFitter().fit(d_te["T"][m], d_te["E"][m])
        grid = np.array([t for t in times if (d_te["T"][m] >= t).sum() >= MIN_AT_RISK])
        ax.step(_age_years(grid), km.predict(grid).values, where="post", color=colors[name], lw=2, label=f"{name} (observed, n={m.sum()})")
        pred = predicted_survival(cph, d_te.drop(columns=["T", "E"])[m], grid).mean(axis=1)
        ax.step(_age_years(grid), pred.values, where="post", color=colors[name], lw=1.4, ls="--", label=f"{name} (predicted)")
    ax.set_title("Test repos by predicted risk\nsolid: observed, dashed: Cox prediction", fontsize=10)
    ax.set_ylabel("Share not yet abandoned")
    base = pd.DataFrame([Z_tr.mean()])
    sd_days, mu_days = raw_days.std(ddof=0), raw_days.mean()      # the transformer standardises this column as it is (no log)
    days = [0, 60, 120, 175]
    _what_if(cph, base, "days_since_last_commit_6m", [(v - mu_days) / sd_days for v in days],
             [f"last commit {v} days before month 6" for v in days], axes[1], times)
    axes[1].set_title("A typical repo, changing only the\ndays since its last commit (month 6)", fontsize=10)
    _what_if(cph, base, "is_org", [d_tr["is_org"].min(), d_tr["is_org"].max()],
             ["personal account", "organisation"], axes[2], times)
    axes[2].set_title("A typical repo: personal account\nversus organisation", fontsize=10)
    for a in axes:
        a.set_xlim(0.5, 9)
        a.set_ylim(0, 1.02)
        a.set_xlabel("Repo age (years)")
        a.grid(alpha=0.25)
        a.legend(fontsize=7.5, loc="upper right" if a is axes[0] else "lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-boot", type=int, default=500)
    args = ap.parse_args()

    bundle = load_final_model()
    pipe, cols = bundle["model"], bundle["input_columns"]
    X_tr, X_te, y_tr, y_te = get_early_train_test()
    Z_tr, Z_te, ref = prepare(pipe, cols, X_tr, X_te)
    T_tr, E_tr, _ = survival_times(X_tr, y_tr)
    T_te, E_te, _ = survival_times(X_te, y_te)
    d_tr, d_te = frame(Z_tr, T_tr, E_tr), frame(Z_te, T_te, E_te)
    print(f"Train {len(d_tr)} repos ({int(E_tr.sum())} abandoned), test {len(d_te)} ({int(E_te.sum())}); "
          f"reference language: {ref[len(LANG_PREFIX):]}")

    S = dict(n_train=len(d_tr), n_test=len(d_te), events_train=int(E_tr.sum()), events_test=int(E_te.sum()),
             reference_language=ref[len(LANG_PREFIX):], median_followup_days_after_month6=float(T_tr.median()))

    # 1) penalty, fit, hazard ratios
    pen, cv = choose_penalizer(d_tr)
    S["penalizer"], S["cv_table"] = pen, cv.round(5).to_dict("records")
    print(f"Penalty chosen by 5-fold CV: {pen}\n{cv.round(4).to_string(index=False)}")
    cph = fit_cox(d_tr, pen)
    print(f"Bootstrap ({args.n_boot} refits) ...")
    boot = bootstrap_coefs(d_tr, pen, args.n_boot)
    S["bootstrap_converged"] = len(boot)
    hr = hazard_table(cph, d_tr, boot, pen)
    lang = language_effects(cph, d_tr, ref, boot)
    S["language_lr_test"] = language_lr_test(d_tr)

    # 2) evaluation on the test split
    risk_te = cph.predict_log_partial_hazard(Z_te)
    clf_te = pipe.decision_function(X_te[cols])
    rule_te = X_te["days_since_last_commit_6m"].values
    scores = {"Cox score": risk_te.values, "Classifier (logistic regression)": clf_te, "Single rule: days since last commit": rule_te}
    comp, diffs = comparison_table(T_te, E_te, y_te, scores)
    S["comparison_diff_ci"] = diffs
    S["train_c_index_in_sample"] = float(cph.concordance_index_)
    risk_tr = cph.predict_log_partial_hazard(Z_tr)
    cuts = [float(risk_tr.quantile(1 / 3)), float(risk_tr.quantile(2 / 3))]
    groups_tbl, groups = group_table(cph, d_te, cuts)
    created_te = pd.to_datetime(X_te["createdAt"], utc=True).dt.year
    created_tr = pd.to_datetime(X_tr["createdAt"], utc=True).dt.year
    periods = period_table(cph, d_te, created_te)
    S["stratified_by_period"] = stratified_check(d_tr, created_tr, pen, cph.params_)

    # 3) assumption check and time-split
    ph = ph_test(d_tr)
    top = hr.assign(a=hr["coef"].abs()).sort_values("a", ascending=False)["feature"].head(5).tolist()
    split, ev_e, ev_l, n_l = split_time_check(d_tr, pen, top)
    S["split_time"] = dict(events_before_age2=ev_e, events_after_age2=ev_l, repos_after_age2=n_l)

    # 4) alternative clock
    Ts_tr, Es_tr, k_tr = survival_times(X_tr, y_tr, "stopped")
    Ts_te, Es_te, k_te = survival_times(X_te, y_te, "stopped")
    ds_tr, ds_te = frame(Z_tr[k_tr], Ts_tr[k_tr], Es_tr[k_tr]), frame(Z_te[k_te], Ts_te[k_te], Es_te[k_te])
    pen_s, cv_s = choose_penalizer(ds_tr)
    cph_s = fit_cox(ds_tr, pen_s)
    boot_s = bootstrap_coefs(ds_tr, pen_s, args.n_boot)
    hr_s = hazard_table(cph_s, ds_tr, boot_s, pen_s)
    r_s = cph_s.predict_log_partial_hazard(ds_te.drop(columns=["T", "E"]))
    y_s = y_te[k_te]
    c_s = concordance_index(ds_te["T"], -r_s, ds_te["E"])
    cb = boot_c_indices(ds_te["T"], ds_te["E"], {"s": r_s.values})["s"]
    rule_s = concordance_index(ds_te["T"], -X_te.loc[k_te, "days_since_last_commit_6m"].values, ds_te["E"])
    S["alt_clock"] = dict(n_train=len(ds_tr), n_test=len(ds_te), share_kept_train=float(k_tr.mean()), events_train=int(Es_tr[k_tr].sum()),
                          penalizer=pen_s, test_c_index=float(c_s), c_low=float(np.percentile(cb, 2.5)), c_high=float(np.percentile(cb, 97.5)),
                          single_rule_c_index=float(rule_s), corr_coef_with_main=float(np.corrcoef(
                              hr.set_index("feature")["coef"], hr_s.set_index("feature")["coef"].reindex(hr["feature"]))[0, 1]))

    # 5) save
    tables, figs = config.REPORTS_DIR / "tables", config.FIGURES_DIR
    tables.mkdir(parents=True, exist_ok=True)
    hr.round(5).to_csv(tables / "survival_hazard_ratios.csv", index=False)
    lang.round(5).to_csv(tables / "survival_language.csv", index=False)
    comp.round(5).to_csv(tables / "survival_comparison.csv", index=False)
    groups_tbl.round(5).to_csv(tables / "survival_groups.csv", index=False)
    periods.round(5).to_csv(tables / "survival_periods.csv", index=False)
    ph.round(5).to_csv(tables / "survival_ph_test.csv", index=False)
    split.round(5).to_csv(tables / "survival_split_time.csv", index=False)
    hr_s.round(5).to_csv(tables / "survival_hazard_ratios_stopped.csv", index=False)
    fig_hazard_ratios(hr, figs / "survival_hazard_ratios.png")
    fig_curves(cph, d_tr, d_te, groups, X_tr["days_since_last_commit_6m"], figs / "survival_curves.png")
    (config.REPORTS_DIR / "survival_summary.json").write_text(json.dumps(S, indent=2, default=float))

    pd.set_option("display.width", 200, "display.max_columns", 20)
    print("\nHazard ratios per +1 SD:\n", hr[["label", "hazard_ratio", "hr_low", "hr_high", "excludes_one", "alone_hazard_ratio", "sign_flips_vs_alone"]].round(3).to_string(index=False))
    print("\nLanguage LR test:", S["language_lr_test"])
    print("\nTest comparison:\n", comp.round(4).to_string(index=False), "\n", {k: np.round(v, 4) for k, v in diffs.items()})
    print("\nRisk groups:\n", groups_tbl.round(3).to_string(index=False))
    print("\nBy creation period:\n", periods.round(3).to_string(index=False))
    print("\nStratified check:", S["stratified_by_period"])
    print("\nProportional-hazards test (smallest p first):\n", ph.sort_values("p").head(8).to_string(index=False))
    print("\nBefore/after age 2:\n", split.round(3).to_string(index=False), S["split_time"])
    print("\nAlternative clock:", S["alt_clock"])
    print("\nWrote tables and figures to", config.REPORTS_DIR)


if __name__ == "__main__":
    main()
