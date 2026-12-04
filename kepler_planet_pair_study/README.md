# Kepler planet pairs · code and reproduction guide

[中文说明](README.zh-CN.md)

Among adjacent confirmed planets in the Kepler catalog, does a larger orbital period ratio correspond to higher odds that the outer planet has the larger estimated radius? The unit of analysis is one pair. The project estimates an association and its uncertainty. Confirmation status determines which records enter the sample.

## 1. What to share and how to run it

Share the entire `kepler_planet_pair_study/` folder. It contains the notebook, code and data. Open a terminal inside that folder and run these commands in a Python 3.11+ environment.

```sh
python -m pip install -r requirements.txt
python -m jupyterlab 09_Kepler_Exoplanets_starter.ipynb
```

Select the kernel for that environment and choose **Restart Kernel and Run All Cells**. Sections 1–2 reproduce the starter's catalog overview. Section 3 runs the pair analysis, displays the numerical evidence and saves the outputs. After installation, the analysis runs offline. To regenerate the same tables, figures and JSON without Jupyter, run `python analysis.py`. Both entry points overwrite the generated outputs. Importing the module only defines its functions.

| Path inside the shared folder | Purpose |
|---|---|
| `09_Kepler_Exoplanets_starter.ipynb` | Main reading and execution order, including all figures inline |
| `analysis.py` | Shared sample construction, inference, plotting and export |
| `data/` | Original nine-column CSV and download metadata with the query, timestamp and SHA-256 |
| `tables/` | Non-tied pairs in `planet_pairs.csv` and observed fractions and intervals in `descriptive_tertiles.csv` |
| `figures/` | Tertile fractions in figure 01 and raw period/radius ratios plus fitted curve in figure 02 |
| `results.json` | Sample counts, named model coefficients, bootstrap intervals and sensitivity estimates |
| `report_revised/` | English course paper in `main.tex` and its local figure, synchronized on export |
| `实验结果报告.md` | Detailed Chinese scientific results and limitations |
| `requirements.txt` | Python dependencies for both entry points |

## 2. From catalog rows to observed pairs

`load_snapshot` checks the CSV against the archived digest, verifies the nine columns, and checks for missing identifiers and duplicate KOI names. The starter describes all 9,564 signals on 8,214 stars. For the pair analysis, `eligible_planets` keeps confirmed signals with finite, positive periods and radii. Two of 2,748 confirmed signals have missing radii, leaving 2,746 eligible planets.

`make_pairs` sorts records by host ID, period and KOI name. A one-row shift within each host supplies the next retained planet. Thus a host with three ordered planets A, B and C contributes A–B and B–C. The function checks the total against the sum of k − 1 over hosts with k retained planets. Of 772 pairs on 504 stars, 516 have a larger outer radius, 249 have a larger inner radius, and seven have equal reported radii. `prepare_sample` removes ties after pairing and never reconnects their neighbors. No periods are tied in this snapshot. Both models use 765 pairs from 501 hosts.

## 3. From catalog fields to fitted probabilities and intervals

### 3.1 Read one pair across the two data tables

In `data/kepler_koi_cumulative.csv`, one row describes one signal. In `tables/planet_pairs.csv`, one row describes one pair. Below, `inner.koi_period` means “read `koi_period` from the inner planet's catalog row.” The exported pair table calls this value `inner_period`. The same convention applies to `outer`. The period determines the order. The KOI suffix identifies the signal.

| Raw field | Role in this study |
|---|---|
| `kepid`, `kepoi_name` | Identify the host and the signal. Pair only within `kepid` and retain `inner_name` and `outer_name` for lookup. |
| `koi_disposition` | Select `CONFIRMED` signals for the main analysis. One sensitivity check admits unresolved candidates. |
| `koi_period` | Period in days. Determines neighbor order, the period ratio and the inner-period covariate. |
| `koi_prad` | Estimated radius in Earth radii. The two radii determine the observed outcome. |
| `koi_kepmag` | Host magnitude. Larger values mean fainter stars. The adjusted fit uses `inner_mag`. |
| `koi_steff` | Host effective temperature in kelvin. The adjusted fit uses `inner_temp`. |
| `koi_depth`, `koi_duration` | Transit depth in ppm and duration in hours. The starter describes these measurements. The spacing analysis uses the predictors below. |

`make_pairs` constructs the following columns. Both main models use pairs with unequal periods and unequal radii, so `outer_larger = 0` means the inner planet is larger.

```text
period_ratio = outer.koi_period / inner.koi_period
radius_ratio = outer.koi_prad / inner.koi_prad
outer_larger = 1 if outer.koi_prad > inner.koi_prad else 0
x_gap        = log2(outer.koi_period / inner.koi_period)
x_inner      = log2(inner.koi_period / 10)
x_mag        = inner.koi_kepmag - 14
x_temp       = (inner.koi_steff - 5700) / 1000
```

A one-unit increase in `x_gap` doubles the period ratio. A one-unit increase in `x_inner` doubles the inner period. The reference values of 10 days, magnitude 14 and 5,700 K set the corresponding transformed inputs to zero. Dividing temperature by 1,000 expresses its coefficient per 1,000 K.

### 3.2 What do the two models estimate?

Each pair has one observed outcome, one if the outer planet is larger and zero if the inner planet is larger. We estimate the probability $p$ of a larger outer planet for pairs with given characteristics. Logistic regression combines the inputs into a score $\eta=\ln[p/(1-p)]$ and converts that score to a probability between zero and one. The quantity $p/(1-p)$ is the odds. For example, a probability of 0.60 gives odds of 0.60/0.40 = 1.5. Here `log2` is base two, while `ln` and `exp` are the natural logarithm and exponential.

Model 1 estimates the association with period ratio alone. At the same ratio, a pair with an inner period of 5 days and one with an inner period of 50 days have different observing conditions. Model 2 includes inner period, host magnitude and host temperature to compare pairs at fixed values of these measurements. The fitted coefficients below come from `model1.coef` and `model2.coef` in `results.json`, rounded to six decimal places. Each intercept gives the score when all transformed inputs in its model equal zero.

```text
η₁ = 0.253628 + 0.366314 × log2(outer.koi_period / inner.koi_period)

η₂ = 0.371971 + 0.299882 × log2(outer.koi_period / inner.koi_period)
              − 0.393243 × log2(inner.koi_period / 10)
              + 0.038668 × (inner.koi_kepmag − 14)
              + 0.377199 × ((inner.koi_steff − 5700) / 1000)

p₁ = 1 / (1 + exp(−η₁))
p₂ = 1 / (1 + exp(−η₂))
```

`fit_logit` estimates the coefficients from all eligible pairs. Let $y_i$ be `outer_larger` for pair $i$, $p_i$ the model's probability for that pair, and $w_i$ its weight. BFGS minimizes the following loss:

$$
L(\beta)=-\sum_i w_i\,[y_i\ln p_i+(1-y_i)\ln(1-p_i)].
$$

A pair with a larger outer planet contributes $-w_i\ln p_i$. A pair with a larger inner planet contributes $-w_i\ln(1-p_i)$. The less probability the model assigns to the observed outcome, the higher the cost. The main fits give each pair weight $w_i=1$.

### 3.3 Work through a real catalog pair

Look up `kepid = 1718189` in the pair table. The first planet has the shorter period and is the inner planet. The observed outcome is one because the outer radius of 1.75 exceeds the inner radius of 1.45.

| `kepoi_name` | `koi_period` (days) | `koi_prad` (Earth radii) | `koi_kepmag` | `koi_steff` (K) |
|---|---:|---:|---:|---:|
| K00993.02 | 13.06079360 | 1.45 | 14.246 | 5830 |
| K00993.01 | 21.85362905 | 1.75 | 14.246 | 5830 |

```text
q = 21.85362905 / 13.06079360 = 1.673224
x_gap = 0.742630     x_inner = 0.385243     x_mag = 0.246     x_temp = 0.130
η₂ ≈ 0.371971 + 0.299882 × 0.742630 − 0.393243 × 0.385243
              + 0.038668 × 0.246    + 0.377199 × 0.130 = 0.501726
p₂ ≈ 1 / (1 + exp(−0.501726)) = 0.622865
```

The fitted probability for a pair with these inputs is 62.3%. Now change only the ratio in the formula from 1.6732 to 3.3464. Doubling it adds one to `x_gap` and 0.299882 to the adjusted score. The odds multiply by `exp(0.299882) = 1.350`, while the probability moves from 62.3% to 69.0%, about 6.7 percentage points. The probability change associated with a given odds ratio depends on the starting probability.

### 3.4 Read the three different summaries

1. **Observed fraction.** Sort the 765 pairs by `period_ratio` into three equally sized groups. In each group, divide the sum of `outer_larger` by its pair count. The fractions are 154/255 (60.4%), 170/255 (66.7%) and 192/255 (75.3%). Figure 01 uses 1,200 within-group host resamples for each error bar. Each draw sums successes and pairs across sampled hosts before dividing. A host may appear in several groups.
2. **Odds ratio per doubling.** Going from $q$ to $2q$ adds one to `x_gap`, so the odds ratio is the exponential of its fitted coefficient. The unadjusted estimate is **1.44 [1.22, 1.75]** and the adjusted estimate is **1.35 [1.13, 1.68]**. For each interval, `estimate_model` samples 501 hosts with replacement, including every pair once per draw of its host. Let $b^*$ denote the 1,500 successfully refitted `x_gap` coefficients and $Q$ their quantile. The 95% interval is

$$
[\exp(Q_{0.025}(b^*)),\ \exp(Q_{0.975}(b^*))].
$$

3. **Adjusted average probability.** Across the same 765 pairs, set `x_gap` to `log2(r)` for every pair while retaining its three other observed predictors. Write the resulting Model 2 score as $\hat\eta_{2,i}(r)$. `standardized_predictions` converts each score to a probability before averaging:

$$
\bar p(r)=\frac{1}{765}\sum_{i=1}^{765}
\frac{1}{1+\exp[-\hat\eta_{2,i}(r)]}.
$$

At $r=1.5,2,3$ the averages are 63.0%, 65.7% and 69.3%, each computed over the same covariate distribution. The right panel of Figure 02 shows the **unadjusted** probability curve. Its shading gives the pointwise 95% bootstrap interval at each plotted ratio.

### 3.5 Follow one host-cluster bootstrap replicate in the code

Imagine three hosts in one period-ratio group. Host A contributes two pairs with `outer_larger` values [1, 0], B contributes [1], and C contributes [0]. The observed fraction is 2/4. One possible draw with replacement is A, A, B. Both of A's pairs enter twice, B's pair enters once, and C contributes no rows. This draw gives [1, 0, 1, 0, 1] and a fraction of 3/5. The number of host draws stays fixed while the number of pairs changes. Keeping a host's pairs together preserves the dependence that arises when adjacent pairs share a planet.

| Function in `analysis.py` | What happens in each replicate |
|---|---|
| `host_draws` | Generates a sequence of host positions. A position can occur more than once. |
| `describe_tertiles` | Sums the selected hosts' success counts and pair counts within the fixed group. For A, A, B this gives (1 + 1 + 1)/(2 + 2 + 1). The 2.5th and 97.5th percentiles of 1,200 such fractions give the group's error bar. |
| `estimate_model` | Draws 501 hosts with replacement from the full model sample, gathers their pair rows and refits every coefficient. The adjusted OR of 1.35 comes from the original fit. Its interval [1.13, 1.68] comes from exponentiating the percentile endpoints of the 1,500 refitted `x_gap` coefficients. All 1,500 fits succeeded for each model. |

## 4. Sensitivity, verification and interpretation

### 4.1 Which part of the analysis changes in each check?

The ratio restriction, innermost-pair restriction, two-planet restriction and addition of candidates with newly constructed neighbors each refit the intercept and slope of Model 1 on the corresponding sample. The tie check includes equal radii with `outer_larger = 0`. Equal host weighting sets $w_i=1/m_h$, where $m_h$ counts that host's main-analysis pairs. A host contributing three pairs therefore gives each weight 1/3. The temperature checks refit Model 2, either keeping matching temperatures (tolerance $10^{-6}$ K) or using `(outer.koi_steff − 5700)/1000` as the temperature term.

Does allowing the slope to vary with spacing improve fit enough to justify one extra parameter? The `quadratic_logistic` check extends Model 1 with `x_gap_sq = x_gap²`. Its fitted equation is

```text
g = log2(outer.koi_period / inner.koi_period)
η₃ = 0.471335 + 0.060061 × g + 0.076044 × g²
p₃ = 1 / (1 + exp(−η₃))
AIC = 2k + 2 × L
```

Here $L$ is the fitted unweighted negative log likelihood and $k$ counts all coefficients, including the intercept. The simple model has two coefficients and the quadratic model has three. A smaller AIC indicates a more favorable fit–complexity tradeoff under this criterion. Their AICs are 953.44 and 954.30, respectively. The extra term did not lower AIC. This functional-form check uses a likelihood that ignores within-host dependence.

### 4.2 Results of the checks and scope of inference

`sensitivity_checks` repeats the simple fit with the innermost observed pair per host (OR 1.47), equal total weight per host (1.49), q ≤ 5 (1.38), and exactly two eligible confirmed planets (1.55). Counting tied radii as a zero outcome gives 1.48. Admitting unresolved candidates and rebuilding neighbors gives 1.46 in a different sample. Six pairs have differing temperature records. Using the outer value gives an adjusted OR of 1.35, and dropping disagreements gives 1.36. The quadratic check reports working-independence AIC in the JSON. Its likelihood ignores host clustering, which limits its use for model selection.

During review, every exported neighbor was checked against a separately sorted host list. An independent score-equation solver reproduced both sets of coefficients to within 1e−7. The complete notebook ran in a fresh kernel, and its results reproduced all previously exported numerical fields to within 1e−6. The verified analysis runtime was Python 3.13.12, NumPy 2.4.4, pandas 3.0.6, SciPy 1.17.1 and Matplotlib 3.11.2.

Neighbors are defined after catalog filtering. An undetected or unconfirmed planet may lie between the two retained planets, and radius estimates can have measurement error. Host resampling accounts for dependence among observed pairs. The intervals do not incorporate catalog selection, measurement error or the data-driven choice of research question. The conclusion applies to the observed confirmed sample.
