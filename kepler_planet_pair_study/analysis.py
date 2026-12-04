"""Estimate radius ordering as a function of period ratio in observed Kepler pairs."""

import hashlib
import json
from pathlib import Path
from shutil import copyfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

STUDY = Path(__file__).resolve().parent
SEED = 20261123
SIMPLE = ["x_gap"]
ADJUSTED = ["x_gap", "x_inner", "x_mag", "x_temp"]
COLUMNS = [
    "kepid", "kepoi_name", "koi_disposition", "koi_period", "koi_depth",
    "koi_duration", "koi_prad", "koi_steff", "koi_kepmag",
]


def load_snapshot():
    """Read the archived nine-column CSV after verifying its identity."""
    path = STUDY / "data" / "kepler_koi_cumulative.csv"
    metadata = json.loads((path.parent / "download_metadata.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["sha256"]:
        raise ValueError("Snapshot checksum differs from download_metadata.json.")
    raw = pd.read_csv(path)
    if list(raw) != COLUMNS or raw[["kepoi_name", "kepid"]].isna().any().any():
        raise ValueError("Unexpected schema or missing object identifier.")
    if not raw.kepoi_name.is_unique:
        raise ValueError("Duplicate KOI identifier.")
    return raw, metadata


def eligible_planets(raw, statuses=("CONFIRMED",)):
    values = raw[["koi_period", "koi_prad"]]
    usable = (np.isfinite(values) & (values > 0)).all(axis=1)
    return raw.loc[raw.koi_disposition.isin(statuses) & usable]


def make_pairs(planets):
    """Pair successive eligible records within each host, before dropping ties."""
    fields = {
        "kepoi_name": "name", "koi_period": "period", "koi_prad": "radius",
        "koi_kepmag": "mag", "koi_steff": "temp",
    }
    ordered = planets.sort_values(["kepid", "koi_period", "kepoi_name"])
    inner = ordered[list(fields)].rename(columns=fields)
    # After sorting by period, the next row within this host is the outer neighbor.
    outer = inner.groupby(ordered.kepid).shift(-1)
    pairs = pd.concat(
        [ordered.kepid, inner.add_prefix("inner_"), outer.add_prefix("outer_")], axis=1
    ).dropna(subset=["outer_name"]).reset_index(drop=True)
    if len(pairs) != len(planets) - planets.kepid.nunique():
        raise ValueError("Each host with k eligible planets must contribute k - 1 pairs.")
    pairs["period_ratio"] = pairs.outer_period / pairs.inner_period
    pairs["radius_ratio"] = pairs.outer_radius / pairs.inner_radius
    pairs["tie_period"] = pairs.outer_period.eq(pairs.inner_period)
    pairs["tie_radius"] = pairs.outer_radius.eq(pairs.inner_radius)
    pairs["outer_larger"] = pairs.outer_radius.gt(pairs.inner_radius).astype(int)
    pairs["x_gap"] = np.log2(pairs.period_ratio)
    pairs["x_inner"] = np.log2(pairs.inner_period / 10)
    pairs["x_mag"] = pairs.inner_mag - 14
    pairs["x_temp"] = (pairs.inner_temp - 5700) / 1000
    return pairs


def non_tied(pairs):
    return pairs.loc[~pairs.tie_period & ~pairs.tie_radius].copy()


def sample_counts(raw, planets, pairs, main, complete):
    return {
        "confirmed": int(raw.koi_disposition.eq("CONFIRMED").sum()),
        "valid_planets": len(planets), "pairs": len(pairs),
        "stars_pairs": pairs.kepid.nunique(),
        "outer_larger": int(pairs.outer_larger.sum()),
        "inner_larger": int(pairs.inner_radius.gt(pairs.outer_radius).sum()),
        "radius_ties": int(pairs.tie_radius.sum()), "period_ties": int(pairs.tie_period.sum()),
        "main_pairs": len(main), "main_stars": main.kepid.nunique(),
        "adjusted_pairs": len(complete), "adjusted_stars": complete.kepid.nunique(),
    }


def prepare_sample(raw):
    planets = eligible_planets(raw)
    pairs = make_pairs(planets)
    # Drop ties after pairing to avoid reconnecting neighbors across a discarded pair.
    main = non_tied(pairs)
    main["period_tertile"] = pd.qcut(main.period_ratio, 3, labels=["low", "middle", "high"])
    complete = main.loc[np.isfinite(main[ADJUSTED]).all(axis=1)].copy()
    return planets, pairs, main, complete


def host_draws(n_hosts, replicates, seed):
    # Each replicate draws H positions independently from the list of H hosts.
    # Repeated positions select the same host again; some hosts are absent.
    # The seed makes the sequence of replicates reproducible.
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        yield rng.integers(0, n_hosts, size=n_hosts)


def describe_tertiles(main):
    rows = []
    for index, (label, group) in enumerate(main.groupby("period_tertile", observed=True)):
        # Within this fixed tertile, store each host's count of larger outer planets
        # and its total number of pairs. These two counts suffice for a fraction.
        hosts = group.groupby("kepid").outer_larger.agg(["sum", "size"]).to_numpy()
        fractions = []
        for draw in host_draws(len(hosts), 1200, SEED + index):
            # Repeated indices repeat both counts. Pool them first so each sampled
            # pair contributes equal weight to the fraction.
            successes, total = hosts[draw].sum(axis=0)
            fractions.append(successes / total)
        # These percentiles describe one group. Hosts may appear in several groups.
        lower, upper = np.quantile(fractions, [0.025, 0.975])
        rows.append({
            "period_tertile": str(label), "outer_larger": int(group.outer_larger.sum()),
            "n_pairs": len(group), "n_stars": len(hosts), "minimum_ratio": group.period_ratio.min(),
            "maximum_ratio": group.period_ratio.max(), "fraction": group.outer_larger.mean(),
            "lower": lower, "upper": upper, "bootstrap_valid": len(fractions),
        })
    return pd.DataFrame(rows)


def design(data, features):
    return np.column_stack((np.ones(len(data)), data[features].to_numpy(dtype=float)))


def fit_logit(x, y, weights=None):
    """Fit a weighted Bernoulli likelihood with an unpenalized intercept."""
    weights = np.ones(len(y)) if weights is None else np.asarray(weights)
    if np.unique(y).size != 2 or np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError("Both outcome classes and a full-rank design are required.")

    def objective(beta):
        score = x @ beta
        # The signed score gives the negative log likelihood for either outcome.
        # expit(score) is the fitted probability of a larger outer planet.
        loss = weights @ np.logaddexp(0, (1 - 2 * y) * score)
        gradient = x.T @ (weights * (expit(score) - y))
        return loss, gradient

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="BFGS",
                   options={"gtol": 1e-7, "maxiter": 1200})
    if (not np.isfinite(fit.fun) or not np.all(np.isfinite(fit.x))
            or not np.all(np.isfinite(fit.jac)) or np.max(np.abs(fit.jac)) > 1e-3):
        raise ValueError("Logistic fit did not reach a finite stationary point.")
    return fit.x


def estimate_model(data, features, seed):
    x = design(data, features)
    y = data.outer_larger.to_numpy(dtype=float)
    # Estimate the reported coefficients once using the original pair sample.
    beta = fit_logit(x, y)
    # hosts[i] contains all positional row indices for one kepid in x and y.
    # Adjacent pairs may share a planet, so each host forms one cluster.
    hosts = list(data.groupby("kepid", sort=True).indices.values())
    estimates = []
    failures = 0
    for draw in host_draws(len(hosts), 1500, seed):
        # If A owns rows [0, 1] and B owns [2], drawing [A, A, B] gives
        # [0, 1, 0, 1, 2]. Keep duplicates. Pair counts can vary by replicate.
        rows = np.concatenate([hosts[i] for i in draw])
        try:
            # Refit all coefficients on the selected predictor and outcome rows.
            estimates.append(fit_logit(x[rows], y[rows]))
        except (ValueError, np.linalg.LinAlgError):
            failures += 1
    # Require at least 90% successful fits to report a percentile interval.
    if len(estimates) < 1350:
        raise RuntimeError(f"Only {len(estimates)} of 1500 bootstrap fits succeeded.")
    # Each row is one successful fit. Column 0 holds the intercept and
    # column 1 holds x_gap, the log odds ratio per doubling of period ratio.
    # Exponentiating its percentile endpoints puts the interval on the OR scale.
    draws = np.stack(estimates)
    result = {
        "features": ["intercept", *features], "coef": beta.tolist(), "OR": np.exp(beta[1]),
        "ci": np.exp(np.quantile(draws[:, 1], [0.025, 0.975])).tolist(),
        "bootstrap_valid": len(draws), "bootstrap_fail": failures,
    }
    return result, draws


def standardized_predictions(complete, result, draws):
    x = design(complete, ADJUSTED)
    predictions = []
    for ratio in (1.5, 2, 3):
        x[:, 1] = np.log2(ratio)
        # Each column contains one refit's probabilities for the original pairs.
        # Average within columns first, then take percentiles across refits.
        lower, upper = np.quantile(expit(x @ draws.T).mean(axis=0), [0.025, 0.975])
        predictions.append({"period_ratio": ratio, "probability": expit(x @ result["coef"]).mean(),
                            "lower": lower, "upper": upper})
    return predictions


def sensitivity_checks(raw, planets, pairs, main, complete):
    checks = {}

    def record(name, data, features=SIMPLE, weights=None):
        y = data.outer_larger.to_numpy(dtype=float)
        beta = fit_logit(design(data, features), y, weights)
        checks[name] = {"pairs": len(data), "stars": data.kepid.nunique(),
                        "OR": np.exp(beta[1]), "outer_larger": np.average(y, weights=weights)}

    record("main", main)
    # Select the innermost pair before checking ties to avoid replacing it.
    first = pairs.groupby("kepid", sort=False).head(1)
    record("first_observed_pair_per_star", non_tied(first))
    record("equal_star_weight", main, weights=1 / main.groupby("kepid").kepid.transform("size"))
    record("period_ratio_at_most_5", main.loc[main.period_ratio <= 5])
    counts = planets.groupby("kepid").size()
    record("two_valid_confirmed_planets", main.loc[main.kepid.isin(counts[counts == 2].index)])
    record("radius_ties_count_as_not_outer_larger", pairs.loc[~pairs.tie_period])
    extended = eligible_planets(raw, ("CONFIRMED", "CANDIDATE"))
    record("confirmed_plus_unresolved_candidates", non_tied(make_pairs(extended)))

    matches = (complete.inner_temp - complete.outer_temp).abs() <= 1e-6
    record("adjusted_matching_temperatures", complete.loc[matches], ADJUSTED)
    outer = complete.loc[np.isfinite(complete.outer_temp)].copy()
    outer["x_temp"] = (outer.outer_temp - 5700) / 1000
    record("adjusted_using_outer_temperature", outer, ADJUSTED)

    # Working-independence AIC is descriptive because pairs can share a host.
    y = main.outer_larger.to_numpy(dtype=float)
    quadratic = main.assign(x_gap_sq=main.x_gap ** 2)
    shape = {}
    for name, terms in [("simple", SIMPLE), ("quadratic", ["x_gap", "x_gap_sq"])]:
        x = design(quadratic, terms)
        beta = fit_logit(x, y)
        loss = np.logaddexp(0, (1 - 2 * y) * (x @ beta)).sum()
        shape[f"aic_{name}_naive"] = 2 * (len(beta) + loss)
        if name == "quadratic":
            shape["coef"] = beta.tolist()
    checks["quadratic_logistic"] = shape
    return checks


def plot_results(main, tertiles, model, draws):
    color = "#286b86"
    fig1, ax = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
    for j, row in enumerate(tertiles.itertuples()):
        ax.errorbar(j, row.fraction, yerr=[[row.fraction - row.lower], [row.upper - row.fraction]],
                    fmt="o", capsize=5, color=color)
        ax.annotate(f"{row.outer_larger}/{row.n_pairs}", (j, row.upper), xytext=(0, 6),
                    textcoords="offset points", ha="center")
    ax.set(xticks=range(3), xticklabels=["Lower period ratio", "Middle period ratio", "Higher period ratio"],
           xlim=(-0.35, 2.35), ylim=(0, 1), ylabel="Fraction with larger outer planet",
           title="Size ordering in observed adjacent pairs")

    fig2, (scatter, curve) = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    scatter.scatter(main.period_ratio, main.radius_ratio, s=8, alpha=0.22, color=color)
    scatter.axhline(1, color="black", linestyle="--", lw=1)
    scatter.set(xscale="log", yscale="log", xlabel="Outer / inner period",
                ylabel="Outer / inner inferred radius", title="Observed adjacent pairs")
    grid = np.linspace(*main.x_gap.quantile([0.05, 0.95]), 100)
    x = np.column_stack([np.ones(len(grid)), grid])
    # Take percentiles across unadjusted refits at each grid point. This gives
    # a pointwise interval for the fitted probability.
    lower, upper = np.quantile(expit(x @ draws.T), [0.025, 0.975], axis=1)
    curve.plot(2 ** grid, expit(x @ model["coef"]), color=color)
    curve.fill_between(2 ** grid, lower, upper, color=color, alpha=0.18)
    curve.set(xscale="log", ylim=(0, 1), xlabel="Outer / inner period",
              ylabel="Predicted outer-larger fraction", title="Unadjusted logistic model")
    return fig1, fig2


def save_results(metadata, raw, sample, main, tertiles, model1, model2, checks, figures):
    tables = STUDY / "tables"
    plots = STUDY / "figures"
    tables.mkdir(exist_ok=True)
    plots.mkdir(exist_ok=True)
    main.to_csv(tables / "planet_pairs.csv", index=False)
    tertiles.to_csv(tables / "descriptive_tertiles.csv", index=False)
    for figure, name in zip(figures, ["01_period_groups.png", "02_pairs_and_model.png"], strict=True):
        figure.savefig(plots / name, dpi=180, bbox_inches="tight")
    # Keep the stand-alone LaTeX project portable and its figure in sync.
    paper_plots = STUDY / "report_revised" / "figures"
    paper_plots.mkdir(parents=True, exist_ok=True)
    copyfile(plots / "01_period_groups.png", paper_plots / "period_groups.png")
    result = {
        "source": {"rows": len(raw), "stars": raw.kepid.nunique(), "sha256": metadata["sha256"],
                   "date_retrieved": metadata["retrieved_utc"]},
        "sample": sample, "model1": model1, "model2": model2, "sensitivity": checks,
        "tertiles": tertiles.to_dict("records"), "seed": SEED,
    }
    (STUDY / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def run():
    raw, metadata = load_snapshot()
    planets, pairs, main, complete = prepare_sample(raw)
    sample = sample_counts(raw, planets, pairs, main, complete)
    tertiles = describe_tertiles(main)
    model1, draws1 = estimate_model(main, SIMPLE, SEED)
    model2, draws2 = estimate_model(complete, ADJUSTED, SEED + 1)
    model2["predictions"] = standardized_predictions(complete, model2, draws2)
    checks = sensitivity_checks(raw, planets, pairs, main, complete)
    figures = plot_results(main, tertiles, model1, draws1)
    save_results(metadata, raw, sample, main, tertiles, model1, model2, checks, figures)
    for figure in figures:
        plt.close(figure)
    print(f"Saved results for {len(main)} pairs from {main.kepid.nunique()} hosts to {STUDY}.")


if __name__ == "__main__":
    run()
