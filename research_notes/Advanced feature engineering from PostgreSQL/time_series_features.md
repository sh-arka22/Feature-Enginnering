# Feature engineering for time-series forecasting with tabular ML (single and many series), the baselines and validation it must be judged against, and computing the features in PostgreSQL

> Research notes, 3 December 2026. British English.
>
> **How these notes were produced.** Several documentation hosts could not be fetched from this session because the session's network allow-list blocks them (DNS failure): `otexts.com` (Forecasting: Principles and Practice), `scikit-learn.org`, `www.sciencedirect.com`, `arxiv.org`, `nixtlaverse.nixtla.io`, `skforecast.org`, `unit8co.github.io`, `sktime.net`, `tsfresh.readthedocs.io`, `facebook.github.io` and `postgresql.org`. To make up for that, I used three other kinds of evidence:
> 1. **Primary sources I could reach.** `raw.githubusercontent.com` gave the official READMEs and user guides in each project's repository (Darts covariates guide, skforecast, mlforecast, Prophet, tsfresh, catch22, aeon, sktime, M5-methods, and the PostgreSQL 14 release notes source). `pypi.org` gave release versions and dates.
> 2. **The docstrings and signatures of the installed packages.** These are the authoritative API text for the exact versions named.
> 3. **Search-engine summaries** of the blocked pages. Each is linked inline and flagged as such.
>
> **Local tests.** Every SQL and Python snippet marked **[local test]** was run on 3 December 2026 against a throwaway PostgreSQL **16.15** cluster (since removed) and a Python 3.13 virtual environment. The data was a synthetic retail panel: 3 stores × 4 items, daily data for 2024–2025, 12,725 raw sale events, about 21% of series-days with no sale. Package versions: mlforecast 1.1.0, statsforecast 2.1.1, utilsforecast 0.2.17, skforecast 0.27.0, scikit-learn 1.9.1, LightGBM 4.7.0, pandas 2.3.3, tsfresh 0.21.2, pycatch22 1.0.2, aeon 1.6.0, sktime 1.3.0 and Darts 0.48.1. Local results are evidence that the code runs and behaves as described. They are **not** web sources, and the accuracy numbers come from one small synthetic dataset, so treat them as illustrations, not benchmarks.
>
> **Version currency flag (verified on PyPI, 3 Dec 2026).**
>
> | Package | Version | Released |
> |---|---|---|
> | mlforecast | 1.1.0 | 10 Jul 2026 |
> | statsforecast | 2.1.1 | 16 Jul 2026 |
> | neuralforecast | 3.4.0 | 24 Nov 2026 |
> | utilsforecast | 0.2.17 | 5 Oct 2026 |
> | coreforecast | 0.0.20 | 3 Nov 2026 |
> | skforecast | 0.27.0 | 11 Nov 2026 |
> | darts | 0.48.1 | 16 Oct 2026 |
> | sktime | 1.3.0 | 8 Nov 2026 |
> | tsfresh | 0.21.2 | 31 May 2026 |
> | prophet | 1.5.0 | 5 Oct 2026 |
> | aeon | 1.6.0 | 18 Sep 2026 |
> | pycatch22 | 1.0.2 | 20 Oct 2026 |
> | lightgbm | 4.7.0 | 18 Jul 2026 |
> | scikit-learn | 1.9.1 | 10 Sep 2026 |
> | holidays | 0.110 | 1 Dec 2026 |
> | tsfeatures (Nixtla) | 0.4.5 | 20 Jun 2023 |
>
> tsfeatures has not been released since 2023, so treat it as stale. **pandas 3.1.2 is the latest pandas**, but mlforecast, statsforecast and skforecast all declare `pandas<3.0`, and aeon declares `pandas<3.1`. A forecasting environment in December 2026 therefore still has to pin pandas 2.x. This was verified from each wheel's `Requires-Dist` metadata.

---

## 1. Lags, seasonal lags, rolling and expanding windows, exponentially weighted means and differences; avoiding leakage (shift before rolling); recursive vs direct vs multi-output strategies and how features must differ by horizon

### Takeaway
A tabular forecaster is ordinary supervised learning on a table in which each row is "a series at time t", the features summarise what was **knowable before the forecast was made**, and the label is the value h steps later. Every lag and window must therefore end strictly before the forecast origin. In code that means **shift first, then roll**, and with h > 1 the shift must be at least h, unless predictions are fed back recursively. The multi-step strategy decides which lags are legal for each horizon:
- **Recursive**: one model, own predictions fed back as inputs.
- **Direct**: one model per horizon, each seeing only data available at the origin.
- **Multi-output/MIMO**: one model emits the whole horizon at once.

No strategy wins everywhere, so backtest both.

### Cited Findings
- **Strategy taxonomy (Ben Taieb, Bontempi, Atiya and Sorjamaa).** They compared Recursive, Direct, DirRec and multiple-output (MIMO, DIRMO) strategies on the **111 series of the NN5 competition**. Multiple-output strategies performed best, and deseasonalisation improved accuracy — [arXiv:1108.3259 abstract, via search summary](https://www.arxiv.org/abs/1108.3259); [Monash research record](https://research.monash.edu/en/publications/a-review-and-comparison-of-strategies-for-multi-step-ahead-time-s/).
- **Recursive** reuses one one-step model and feeds its own predictions back. **Direct** trains a separate model per step and avoids the feedback loop. **DirRec** combines the two. **MIMO** outputs the whole horizon jointly — [alphaxiv summary of arXiv:1108.3259](https://alphaxiv.org/abs/1108.3259); [Ben Taieb & Atiya, IEEE TNNLS 2016 (UMONS repository)](https://orbi.umons.ac.be/bitstream/20.500.12907/43363/1/2016_ieeetnnls_biasvar.pdf).
- A later study notes that **none of the strategies is known to be best in all contexts** — [SciTePress 2020](https://www.scitepress.org/Papers/2020/89113/89113.pdf).
- **mlforecast 1.1.0 (direct strategy).** `fit(max_horizon=...)` will "Train this many models, where each model will predict a specific horizon". `horizons=[7, 14]` trains models only for those steps and is mutually exclusive with `max_horizon`. `horizon_features` / `horizon_feature_templates` map 1-indexed horizons to horizon-specific exogenous columns (e.g. `'feature_h{h}'`) — [mlforecast 1.1.0 docstring of `MLForecast.fit` (PyPI release)](https://pypi.org/project/mlforecast/1.1.0/).
- **mlforecast feature families.** The `lag_transforms` argument is a dict whose keys are lags and whose values are lists of transforms, e.g. `lag_transforms={1: [ExpandingMean()], 7: [RollingMean(window_size=28)]}` with `lags=[7, 14]`, `date_features=['dayofweek']` and `target_transforms=[Differences([1])]` — [mlforecast README](https://github.com/Nixtla/mlforecast/blob/main/README.md). The key is the lag applied **before** the window. `{7: [RollingMean(28)]}` is a 28-day mean ending 7 days ago, so the shift-before-roll rule is built into the API.
- **Lag transforms available in mlforecast 1.1.0** (from module introspection):
  - Expanding: `ExpandingMean/Std/Min/Max/Quantile`
  - Rolling: `RollingMean/Std/Min/Max/Quantile`
  - Seasonal rolling: `SeasonalRollingMean/Std/Min/Max/Quantile`
  - Others: `ExponentiallyWeightedMean`, `Offset`, `Combine`, `Lag`, `LookupLag`

  — [mlforecast 1.1.0 (PyPI)](https://pypi.org/project/mlforecast/1.1.0/).
- **skforecast 0.27.0 forecasters** — [skforecast README](https://github.com/skforecast/skforecast/blob/master/README.md):

  | Forecaster | Series | Strategy |
  |---|---|---|
  | `ForecasterRecursive` | single | recursive |
  | `ForecasterDirect` | single | direct |
  | `ForecasterRecursiveMultiSeries` | many (global) | recursive |
  | `ForecasterDirectMultiVariate` | many | direct |
  | `ForecasterFoundation` | zero-shot pre-trained | multi-output |
  | `ForecasterRecursiveClassifier` | single, classification | recursive |

- **skforecast window features.** `RollingFeatures` accepts these stats: `'mean', 'std', 'min', 'max', 'sum', 'median', 'ratio_min_max', 'coef_variation', 'ewm'`, with the default `{'ewm': {'alpha': 0.3}}` — [skforecast 0.27.0 docstring (PyPI)](https://pypi.org/project/skforecast/0.27.0/).
- **Darts 0.48.1 `SKLearnModel`.** It takes `lags`, `lags_past_covariates`, `lags_future_covariates`, `output_chunk_length`, `output_chunk_shift`, `multi_models`, `add_encoders` and `use_static_covariates`. With `multi_models=True` (the default), "a separate model will be trained for each future lag to predict" (direct). With `False`, "a single model is trained to predict all the steps in `output_chunk_length` (features lags are shifted back by `output_chunk_length - n` for each step n)" — [Darts 0.48.1 docstring (PyPI)](https://pypi.org/project/darts/0.48.1/).
- **sktime 1.3.0.** `make_reduction(estimator, strategy='recursive', window_length=10, ..., pooling='local', ...)` accepts `strategy` "direct", "recursive" or "multioutput" — [sktime 1.3.0 docstring (PyPI)](https://pypi.org/project/sktime/1.3.0/).
- **M5 practice: shift by the whole horizon.** A silver-medal M5 solution computed rolling mean, std, skew and kurtosis over 7–180 days **after shifting by 28 days** (the horizon), so no feature uses data inside the forecast window — [cengc13 blog, via search summary (informal source)](https://cengc13.github.io/website/kaggle/2020/07/05/kaggle-m5-accuracy-final-blog.html). The btrotta solution trained one model per horizon day and, "for each n … recalculated the features so that the n-day-ahead model is trained on data that has been lagged by n days" — [btrotta/kaggle-m5 README, via search summary](https://github.com/btrotta/kaggle-m5).
- **[local test] Leakage demonstration.** I trained LightGBM on the synthetic panel with `lag7`, day of week and IDs, plus either:
  - a 7-day rolling mean that **includes y_t**: `s.rolling(7).mean()` — test MAE **8.64**; or
  - the same mean **shifted first**: `s.shift(1).rolling(7).mean()` — test MAE **9.18**.

  The 6% "improvement" is illusory, because y_t is unknown at forecast time.
- **[local test] Neither strategy dominates.**
  - On the 12-series panel (mlforecast, 3 rolling windows × 28 days), recursive LightGBM had MAE **9.17** and direct (`max_horizon=28`) had **9.44**.
  - On a single series (skforecast, 3 folds × 28 days), `ForecasterDirect` had MAE **7.26** and `ForecasterRecursive` had **8.12**.
- **[local test] What the direct model sees.** `MLForecast.preprocess(..., max_horizon=3)` returns one feature row per origin with three target columns `y0, y1, y2`. Every horizon model sees the same features (`lag1`, `rolling_mean_lag1_window_size7`, …) computed at the origin. For the h-step model, `lag1` is therefore effectively a lag of h relative to its target.

### Inferences
- **Why lags work (first principles).** Most real series are autocorrelated: tomorrow looks like today, and this Monday like last Monday. A lag gives a tree model the raw ingredient of an autoregression. Seasonal lags (7 for daily data with weekly seasonality, 12 for monthly, 24 or 168 for hourly) put "same point in the last cycle" directly into one column. Trees cannot find this by themselves, because they do not know that rows are ordered in time.
- **Why rolling and expanding statistics work.**
  - A single lag is noisy. A rolling mean is a local level estimate, a variance-reduced lag.
  - A rolling std estimates local volatility, and quantiles and min/max describe local shape.
  - An expanding mean is the long-run level of the series. For a global model it acts as a cheap series "identity" or scale feature.
  - Seasonal rolling means (e.g. the mean of the last 4 Mondays) combine both ideas.
- **Why EWM works.** An exponentially weighted mean is simple exponential smoothing's level, ℓ_t = α·y_t + (1−α)·ℓ_{t−1}. It reacts faster than a long rolling mean but is less noisy than a lag. Several alphas (e.g. 0.1, 0.3, 0.7) let the model choose its own memory length.
- **Why differences work.** Differencing removes level and trend: y_t − y_{t−1}, or y_t − y_{t−7} for seasonal patterns. That matters for trees, because **tree models cannot extrapolate**. They predict within the range of training targets, so a trending series leaves them stuck at the last level seen. Model the difference (a target transform, see section 2) and integrate back. Using a difference **as a feature** is only legal if both terms are lagged, e.g. y_{t−1} − y_{t−8}.
- **When it fails or leaks.**
  - **Rolling without shift**, as shown above.
  - **Lags shorter than the horizon in a direct model.** If the label is y_{t+h}, any feature using y_{t+1..t+h−1} is unknowable.
  - **Centred windows** (`center=True`).
  - **Group-wise statistics computed on the full table**, such as a per-series mean or target encoding that includes test rows.
  - **Filling gaps with forward/backward fill across the split.** Backward fill copies future values into the past.
  - **Rows-based windows on irregular data** (section 6).
- **How features must differ by horizon (the practical rule).**
  - **Recursive.** Features may use lag 1 and short windows. At prediction time the library rebuilds them from its own predictions step by step, so errors compound with h. mlforecast, skforecast and Darts do this rebuilding for you. Hand-rolled pandas code usually gets it wrong.
  - **Direct.** For horizon h, every target-derived feature must have lag ≥ h. mlforecast's `max_horizon` handles this by computing features at the origin.
  - **One model for all horizons, M5 style.** Shift everything by the maximum horizon (28). This is simple and leak-proof, but horizon-1 predictions then ignore the most recent 27 days.
  - **Hybrid.** The M5 winner averaged recursive and direct models (section 5), because their errors are complementary. Recursive is sharper at short horizons and direct is more robust at long ones.
- **Rule of thumb.** Start recursive with lags {1, 7, 14, 28} plus rolling 7/28 means on lag 1 and a seasonal rolling mean. Then try direct, or a recursive + direct blend, in the backtest. Choose by backtest error at the horizons the business cares about.

#### Tested snippet — leakage-safe features in pandas [local test]
```python
g = df.sort_values(["store_id", "item_id", "d"]).groupby(["store_id", "item_id"])["qty"]
df["lag_7"]          = g.shift(7)
df["roll_mean_7"]    = g.transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())   # window ends at t-1
df["roll_std_7"]     = g.transform(lambda s: s.shift(1).rolling(7, min_periods=2).std())
df["roll_mean_28_h28"] = g.transform(lambda s: s.shift(28).rolling(28, min_periods=1).mean())  # M5-style, legal for h<=28
df["expanding_mean"] = g.transform(lambda s: s.shift(1).expanding().mean())
df["ewm_03"]         = g.transform(lambda s: s.ewm(alpha=0.3, adjust=False).mean().shift(1))
# These columns matched the PostgreSQL window-function versions (section 6) to <= 1e-13.
```

#### Tested snippet — recursive vs direct with mlforecast 1.1.0 [local test]
```python
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean, ExpandingMean, ExponentiallyWeightedMean, SeasonalRollingMean
import lightgbm as lgb
def make():
    return MLForecast(
        models={"lgbm": lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, verbose=-1)},
        freq="D", lags=[1, 7, 14, 28],
        lag_transforms={1: [RollingMean(7), RollingMean(28), ExponentiallyWeightedMean(alpha=0.3)],
                        7: [SeasonalRollingMean(season_length=7, window_size=4)],
                        28: [ExpandingMean()]},
        date_features=["dayofweek", "month", "dayofyear"])
# df columns: unique_id, ds, y, store_id, item_id (static)
cv_recursive = make().cross_validation(df, n_windows=3, h=28, static_features=["store_id", "item_id"])
cv_direct    = make().cross_validation(df, n_windows=3, h=28, static_features=["store_id", "item_id"], max_horizon=28)
```

### Gaps
- I could not read the Ben Taieb et al. paper's results tables (arXiv was blocked), so I cannot give their per-strategy error numbers.
- I found no authoritative 2025–2026 benchmark that compares recursive and direct strategies for LightGBM across many datasets. The recommendation to "backtest both" rests on the cited reviews plus the local test.

---

## 2. Calendar and holiday features, Fourier terms, trend features, target transforms (log, Box-Cox, differencing), per-series scaling for global models, static covariates, known-future vs past-only covariates, and filling missing timestamps

### Takeaway
Split every candidate input into one of three types:
- **Static**: constant per series, e.g. store type.
- **Known-future**: calendar, holidays, planned prices or promotions, and weather *forecasts*.
- **Past-only**: anything only measured after the fact, including the target itself.

Known-future inputs can be used at their value on the target date. Past-only inputs must be lagged like the target. For global models across many series, put every series on a common scale with a per-series target transform, give the model static IDs or attributes, and use Fourier terms for long or multiple seasonalities. Before any of this, make the time index **dense and regular**.

### Cited Findings
- **Darts definitions.** "**past covariates** are (by definition) covariates known only into the past (e.g. measurements)". "**future covariates** are (by definition) covariates known into the future (e.g., weather forecasts)". "**static covariates** are … constant over time (e.g., product IDs)". The rule of thumb: "*If the values are known in advance, they are future covariates (or can be used as past covariates). If they are not, they **must** be past covariates.*" Static covariates "must be embedded in the **target** series". Temporal attributes "are powerful because they are known in advance" — [Darts covariates user guide](https://github.com/unit8co/darts/blob/master/docs/userguide/covariates.md).
- **Darts covariate time spans.** For `n <= output_chunk_length`, future covariates must span **at least** the target's span plus the next `output_chunk_length` steps. For `n > output_chunk_length`, past covariates must extend `n - output_chunk_length` steps beyond the end of the target — [Darts covariates user guide](https://github.com/unit8co/darts/blob/master/docs/userguide/covariates.md).
- **Darts automatic encoders.** `add_encoders` automatically generates past and future covariates from the time index: `'cyclic'` (sin/cos), `'datetime_attribute'` (e.g. hour, dayofweek), `'position'` and custom functions. It can also scale them, "all under one hood" — [Darts 0.48.1 `SKLearnModel` docstring (PyPI)](https://pypi.org/project/darts/0.48.1/).
- **mlforecast target transforms** (1.1.0 introspection and docstrings):
  - Differencing: `Differences`, `AutoDifferences` ("Find and apply the optimal number of differences to each serie"), `AutoSeasonalDifferences`, `AutoSeasonalityAndDifferences`
  - Per-series scalers: `LocalStandardScaler`, `LocalMinMaxScaler`, `LocalRobustScaler`
  - `LocalBoxCox` ("Finds the optimum lambda for each serie and applies the Box-Cox transformation")
  - `GlobalSklearnTransformer` ("Applies the same scikit-learn transformer to all series")

  — [mlforecast 1.1.0 (PyPI)](https://pypi.org/project/mlforecast/1.1.0/). Target transforms are applied before features are computed and reversed after forecasting — [mlforecast docs, via search summary](https://nixtlaverse.nixtla.io/mlforecast/forecast.html).
- **mlforecast date features** can be pandas date attributes or functions that take the dates as input — [mlforecast docs, via search summary](https://nixtlaverse.nixtla.io/mlforecast/feature_engineering.html.md).
- **utilsforecast 0.2.17 feature helpers.**
  - `fourier(df, freq, season_length, k, h)` "Compute[s] fourier seasonal terms for training and forecasting" and returns both the training frame and the future frame.
  - `trend(...)` and `time_features(...)` return the same pair.
  - `future_exog_to_historic(df, freq, features, h)` turns "future exogenous features into historic by shifting them `h` steps".

  — [utilsforecast 0.2.17 docstrings (PyPI)](https://pypi.org/project/utilsforecast/0.2.17/).
- **[local test] Fourier output.** `fourier(..., season_length=7, k=2, h=28)` produced columns `sin1_7, sin2_7, cos1_7, cos2_7`, plus a future frame of 336 rows (12 series × 28 days).
- **sktime 1.3.0 transformers** — [sktime 1.3.0 (PyPI)](https://pypi.org/project/sktime/1.3.0/):
  - `DateTimeFeatures(ts_freq, feature_scope='minimal', manual_selection, ...)`
  - `FourierFeatures(sp_list, fourier_terms_list, freq, ...)`
  - `HolidayFeatures(calendar, holiday_windows, include_bridge_days, include_weekend, return_dummies, return_categorical, ...)`
  - `WindowSummarizer(lag_feature, ...)` for lags and windows
- **skforecast 0.27.0.** Feature engineering covers "rolling statistics, calendar features, exogenous and categorical variables, and differentiation". Global models "forecast many series with one model, even with different lengths, exogenous variables and missing values" — [skforecast README](https://github.com/skforecast/skforecast/blob/master/README.md).
- **Prophet defaults.** The default Fourier orders are **10 for yearly and 3 for weekly** seasonality. A higher order lets seasonality change faster, at the risk of overfitting. The changepoint defaults are `n_changepoints=25` and `changepoint_range=0.8` (the first 80% of the history) — [Prophet R reference manual on CRAN, via search summary](https://cran.r-project.org/web/packages/prophet/refman/prophet.html); [Kats Prophet wrapper source, via search](https://facebookresearch.github.io/Kats/api/_modules/kats/models/prophet.html).
- **Box-Cox back-transformation.** Back-transforming the forecast **median** on the transformed scale gives the median on the original scale. Back-transforming the **mean** does *not* give the original-scale mean, because the transformation is non-linear. A bias adjustment depends on the forecast variance. In R's `forecast` package it is off by default (`biasadj=TRUE` turns it on). Guerrero's method picks λ by minimising the coefficient of variation across subseries — [forecast::BoxCox R docs, via search](https://search.r-project.org/CRAN/refmans/forecast/html/BoxCox.html); [BoxCox.lambda docs](https://search.r-project.org/CRAN/refmans/forecast/html/BoxCox.lambda.html). fable also uses Guerrero for λ and bias correction — [Petropoulos et al., "Forecasting: theory and practice", arXiv:2012.03854, via search](https://arxiv.org/pdf/2012.03854).
- **Global vs local models.** Global methods (one model for all series) "are not more restrictive than local methods". The complexity of local methods grows with the number of series while that of global methods stays constant. Global linear models matched local accuracy with **two orders of magnitude fewer parameters** — [Montero-Manso & Hyndman, IJF 2021, arXiv:2008.00444, via search summary](https://arxiv.org/abs/2008.00444v3); [IDEAS/RePEc listing](https://ideas.repec.org/a/eee/intfor/v37y2021i4p1632-1653.html).
- **Holiday data.** The Python `holidays` package is at **0.110 (released 1 December 2026)** — [PyPI](https://pypi.org/project/holidays/). Prophet's CRAN build is "fairly outdated" with respect to "updated country holiday data" — [Prophet README](https://github.com/facebook/prophet/blob/main/README.md).
- **Filling missing timestamps.**
  - `utilsforecast.preprocessing.fill_gaps(df, freq, start='per_serie', end='global', ...)` builds the dense grid — [utilsforecast 0.2.17 (PyPI)](https://pypi.org/project/utilsforecast/0.2.17/).
  - mlforecast 1.1.0 `fit(validate_data=True)` "Warns about missing dates and raises on duplicate rows" — [mlforecast 1.1.0 docstring](https://pypi.org/project/mlforecast/1.1.0/).
  - **[local test]** On the synthetic panel, 6,891 raw series-days became 8,769 rows, 1,881 of them introduced as NaN. This exactly matches the PostgreSQL `generate_series` grid in section 6.

### Inferences
- **Calendar features: why and when.** Demand is driven by human calendars: weekday, payday, month-end, school terms. Integer encodings such as day of week (0–6) are fine for trees. Linear and neural models need one-hot or cyclic sin/cos encodings, so that Sunday and Monday are close. Add **event-distance features** as well as flags: days to and from the next holiday, a pre-holiday flag, and a bridge-day flag. Effects often spill over into the surrounding days, which is what `holiday_windows` and `include_bridge_days` in sktime model. Holidays are **known-future**, so they are legal at the target date.
- **Fourier terms: why they work.** Any periodic pattern of period m can be written as a sum of sines and cosines at frequencies k/m. Using K pairs gives a smooth seasonal shape with only 2K columns.
  - This beats 365 day-of-year dummies for annual cycles on daily data.
  - It handles non-integer periods (365.25, or 52.18 weeks a year) and **multiple seasonalities** (daily + weekly + yearly on hourly data).
  - K controls smoothness: small K is smooth, and large K approaches dummies and can overfit. This matches Prophet's yearly 10 / weekly 3 defaults.
  - From background knowledge of FPP3 (otexts.com unreachable, not re-verified): K is at most m/2, and K is chosen by minimising AICc or by backtest.
  - Fourier terms are deterministic, so they are known in the future and leak-free.
- **Trend features.** A time index (t = 0, 1, 2, …) lets *linear* models extrapolate. Trees cannot extrapolate a trend however you encode it, because a tree splits on t and predicts constants beyond the last split. For trended series with trees, prefer differencing or detrending the target (`Differences`, `AutoDifferences`), or a linear-tree / linear-model hybrid.
- **Target transforms.**
  - **Log or Box-Cox** stabilise variance when the size of fluctuations grows with the level. They also turn multiplicative seasonality into additive. Use `log1p` when zeros are present.
  - **Differencing** removes trend and seasonality.
  - **Caveat.** The inverse transform of a mean forecast is a *median*-type forecast on the original scale, as the cited Box-Cox finding explains. If the metric is RMSE (which rewards the mean) or the forecasts are summed across items, bias-adjust, or train on the raw scale with a suitable objective such as Tweedie or Poisson in LightGBM.
- **Per-series scaling for global models: why.** One model across 10,000 SKUs that sell 0.2 or 2,000 units a day would otherwise learn mostly about the big ones, and its splits would be in absolute units. Scaling each series makes "pattern" features comparable. Options: divide by the series' mean or std (`LocalStandardScaler`), or by the last-window mean, or use `LocalBoxCox`. Add the scale itself (e.g. the expanding mean) back as a feature so the model can still condition on size.
  - **Leakage trap:** fit the scaler on the training window only. mlforecast refits target transforms on each training window inside `cross_validation`. A hand-written scaler computed on the whole series leaks the test level.
- **Static covariates.** These are store type, item category, region and IDs. Use them as LightGBM categorical features, so the global model can learn per-group offsets and interactions. This is how one model can be local where it needs to be. Montero-Manso & Hyndman's result explains why a global model with IDs is "not more restrictive".
- **Known-future vs past-only in practice.**
  - **Price is known-future only if it is planned.** In the M5 data, prices were given for the forecast period, so they were legal at the target date.
  - **Weather**: the observed value is past-only. A weather *forecast* is known-future, but train on archived forecasts, not actuals, or the backtest will be optimistic.
  - **Promotions**: planned promotions are known-future, but last-minute promotions are not.
  - **Rule:** if you would have to wait until the target date to know it, lag it by at least h.
- **Filling missing timestamps.**
  - **Decide what a missing row means.** In transactional data, "no row" usually means **zero sales**, so filling with 0 is right. In sensor data, it usually means **not measured**, so leave NULL and either impute or let LightGBM handle NaN.
  - **Always keep a `was_missing` indicator.**
  - **Never fill price with 0.** Carry the last price forward instead; forward fill is past-only and therefore legal.
  - **Start each series at its own first observation.** Do not start at the global minimum date, which would invent fake leading zeros for products launched later. This is `start='per_serie'` in `fill_gaps`, and a per-series `generate_series` lower bound in SQL.
  - **Distinguish "stock-out zeros" from "true zeros"** where possible. Zeros caused by stock-outs teach the model that demand was zero when it was not.

#### Tested snippet — Fourier terms and known-future calendar in Python [local test]
```python
from utilsforecast.feature_engineering import fourier
train_aug, future_X = fourier(df[["unique_id", "ds", "y"]], freq="D", season_length=7, k=2, h=28)
# train_aug: unique_id, ds, y, sin1_7, sin2_7, cos1_7, cos2_7 ; future_X: same terms for the next 28 days
# pass future_X as X_df= to MLForecast.predict(h=28, X_df=future_X)
```

### Gaps
- FPP3's chapters on transformations, dynamic harmonic regression and the choice of Fourier K could not be fetched (otexts.com was blocked). The K ≤ m/2 rule and the AICc-based choice above are background knowledge, not re-verified.
- I did not find a citable recent study that quantifies how much per-series scaling helps LightGBM global models. The rationale above is first-principles reasoning.

---

## 3. Libraries current as of December 2026 (Nixtla mlforecast, statsforecast and neuralforecast, sktime, Darts, tsfresh, skforecast, Prophet): what each generates automatically and when to use which

### Takeaway
- **mlforecast** is for fast global LightGBM-style forecasting on many series, including M5-type retail panels with pandas, polars, Spark, Dask or Ray.
- **statsforecast** provides the baselines and classical models, and should always be run alongside.
- **skforecast** is the most explicit and readable choice for single or few series and for teaching recursive vs direct, with good backtesting controls.
- **Darts** is a unified API spanning tree, deep and foundation models, with the clearest past/future/static covariate model.
- **sktime** provides composition and reduction across many estimators.
- **tsfresh, catch22 and ROCKET-family** tools serve classification and regression on whole series, not forecasting.
- **Prophet** is in maintenance mode, so use it only as a quick interpretable baseline.

### Cited Findings
- **mlforecast 1.1.0 (10 Jul 2026).**
  - Automatic features: lags, lag transforms (list in section 1), date features, target transforms (list in section 2), static features repeated into the future, direct multi-horizon (`max_horizon`, `horizons`, `horizon_features`), `cross_validation`, and conformal `prediction_intervals` — [mlforecast 1.1.0 docstrings (PyPI)](https://pypi.org/project/mlforecast/1.1.0/).
  - "Out-of-the-box compatibility with pandas, polars, spark, dask, and ray". The README links an M5 example with polars — [mlforecast README](https://github.com/Nixtla/mlforecast/blob/main/README.md).
  - Requires `pandas<3.0` (wheel metadata).
- **statsforecast 2.1.1 (16 Jul 2026).** Provides `Naive`, `SeasonalNaive` and `AutoETS`, used here, and `cross_validation(df, h, n_windows, step_size)`. All three models ran in the **[local test]**. Requires `pandas<3.0` — [PyPI](https://pypi.org/project/statsforecast/2.1.1/).
- **utilsforecast 0.2.17 (5 Oct 2026)** — [PyPI](https://pypi.org/project/utilsforecast/0.2.17/):
  - Losses: `mae, mse, rmse, mape, smape, mase, msse, rmsse, rmae, wape, nd, bias, quantile_loss, scaled_quantile_loss, mqloss, scaled_mqloss, scaled_crps, coverage, calibration, winkler_score, tweedie_deviance, linex, pis, spis, cfe`
  - Preprocessing: `fill_gaps`, `id_time_grid`
  - Feature engineering: `fourier, trend, time_features, future_exog_to_historic, pipeline`
- **skforecast 0.27.0 (11 Nov 2026).**
  - Forecasters as in section 1.
  - Foundation models "such as Chronos-2, TimesFM, Moirai-2 or TabPFN-TS" for zero-shot forecasting.
  - "Backtesting that reproduces how the model will be used: refits, gaps, fold strides, fixed or expanding windows."

  — [skforecast README](https://github.com/skforecast/skforecast/blob/master/README.md). Requires `pandas>=2.2,<3.0`.
- **Darts 0.48.1 (16 Oct 2026).**
  - `SKLearnModel` is a "wrapper around any scikit-learn-like regression model". The covariates guide refers to "SKLearnModels (previously named RegressionModel)", so **flag: older tutorials use `RegressionModel`**.
  - `LightGBMModel` supports past, future and static covariates. There is also a `LightGBMClassifierModel`.
  - Foundation models: `Chronos2Model`, `TimesFM2p5Model`, `TimesFM3Model`, `TiRexModel`, `TiRex2Model`.
  - Conformal models: `ConformalNaiveModel`, `ConformalQRModel`.
  - `TimeSeries` can be built from pandas, polars, numpy, pyarrow and xarray.

  — [Darts README](https://github.com/unit8co/darts/blob/master/README.md); [covariates guide](https://github.com/unit8co/darts/blob/master/docs/userguide/covariates.md).
- **sktime 1.3.0 (8 Nov 2026).**
  - A "unified interface" for forecasting, classification, clustering and anomaly/changepoint detection, with "pipelining, ensembling, tuning, and reduction". Provides interfaces to scikit-learn, statsmodels, tsfresh, PyOD and Prophet — [sktime README](https://github.com/sktime/sktime/blob/main/README.md).
  - Reduction (`make_reduction`) and feature transformers (`WindowSummarizer`, `DateTimeFeatures`, `FourierFeatures`, `HolidayFeatures`) were all verified importable in 1.3.0.
- **Prophet 1.5.0 (5 Oct 2026).** "**2026 Update:** Prophet is in maintenance mode as of v1.4.0. Only bug fixes, dependency bumps, and changes to the R package to meet parity with Python will be accepted. No new features are planned". Prophet is "an additive model where non-linear trends are fit with yearly, weekly, and daily seasonality, plus holiday effects" and "works best with time series that have strong seasonal effects and several seasons of historical data" — [Prophet README](https://github.com/facebook/prophet/blob/main/README.md).
- **tsfresh 0.21.2 (31 May 2026).** Extracts "100s of features" and filters them with a procedure "based on … hypothesis testing" using "a multiple test procedure" that "mathematically controls the percentage of irrelevant extracted features" — [tsfresh README](https://github.com/blue-yonder/tsfresh). **[local test]** `ComprehensiveFCParameters` gave **75 calculators → 783 features per input column**, `EfficientFCParameters` gave 777, and `MinimalFCParameters` gave 10.
- **neuralforecast 3.4.0** was released 24 Nov 2026 — [PyPI](https://pypi.org/project/neuralforecast/).

### Inferences
- **Which tool for this learner** (data in PostgreSQL, ML in Python, classification, regression and forecasting all in scope):
  1. **Forecasting many series (e.g. products × stores):** compute dense daily or weekly aggregates in PostgreSQL (section 6). Pull them into Python, then use **mlforecast** with LightGBM, benchmarked against **statsforecast** `SeasonalNaive` and `AutoETS`, and score with **utilsforecast**.
  2. **Forecasting one or a few series, or learning the mechanics:** use **skforecast**. Its forecasters make each strategy explicit, and `TimeSeriesFold` exposes every backtest knob.
  3. **Covariate-heavy problems, or trying deep and foundation models with the same API:** use **Darts**.
  4. **Classifying or regressing on whole series** (e.g. "is this sensor trace faulty?"): use **tsfresh** or **catch22** features with LightGBM, or **MiniRocket** in aeon or sktime (section 7).
  5. **Prophet:** a quick interpretable decomposition baseline for a few strongly seasonal business series. It is not a default, because it is in maintenance mode and per-series only.
- **Foundation models (Chronos-2, TimesFM, Moirai-2, TabPFN-TS)** are now first-class in Darts and skforecast. They are a strong zero-shot baseline to include in the backtest, but they do not remove the need for leakage-safe validation. This is an inference from the library listings above; no accuracy comparison was run here.
- **Environment pin for December 2026:** `pandas>=2.2,<3.0` with Python 3.11–3.13. Several libraries require ≥ 3.11: neuralforecast, coreforecast, Darts, sktime, aeon and scikit-learn 1.9.

#### Tested snippet — baselines and an ML model on the same rolling-origin folds [local test]
```python
from statsforecast import StatsForecast
from statsforecast.models import Naive, SeasonalNaive, AutoETS
sf = StatsForecast(models=[Naive(), SeasonalNaive(season_length=7), AutoETS(season_length=7)], freq="D", n_jobs=1)
cv_sf = sf.cross_validation(df=df[["unique_id", "ds", "y"]], h=28, n_windows=3, step_size=28)
# merge with the mlforecast cross_validation output on (unique_id, ds, cutoff) and score per cutoff (section 4)
```

### Gaps
- I did not verify which features neuralforecast 3.4.0 or statsforecast 2.1.1 add in their 2026 releases. Their changelogs were not reachable.
- I could not confirm from a primary source whether mlforecast's lag transforms are implemented in coreforecast. The two packages ship together, but I did not verify the internal dependency.
- The Darts `add_encoders` option list above comes from the docstring example. The full list of encoder types was not enumerated.

---

## 4. Validation: rolling-origin / expanding-window backtesting, scikit-learn TimeSeriesSplit including the gap parameter, metrics (MAE, RMSE, MAPE problems, sMAPE, MASE, pinball loss), and mandatory baselines (naive, seasonal naive)

### Takeaway
Evaluate the way the model will be used: train on everything up to a cutoff, forecast the next h steps, slide the cutoff forward and repeat. This is rolling-origin backtesting, with an expanding or sliding window. Report the error by horizon and against **naive and seasonal-naive baselines**; a scaled metric such as MASE < 1 means the model beats in-sample seasonal naive. scikit-learn's `TimeSeriesSplit` is only safe when **each row is one time step**. On a stacked panel of many series it silently mixes future and past unless you split over unique dates. Avoid MAPE when values can be zero or near zero.

### Cited Findings
- **scikit-learn 1.9.1 `TimeSeriesSplit` docstring** — [scikit-learn 1.9.1 (PyPI release); docstring of installed package](https://pypi.org/project/scikit-learn/1.9.1/):
  - It "Provides train/test indices to split time-ordered data, where other cross-validation methods are inappropriate, as they would lead to training on future data and evaluating on past data."
  - "To ensure comparable metrics across folds, samples must be equally spaced."
  - "successive training sets are supersets of those that come before them". This is an expanding window; `max_train_size` caps it.
  - `gap` is the "Number of samples to exclude from the end of each train set before the test set" (added in **0.24**). `test_size` was also added in 0.24, and the `n_splits` default changed from 3 to 5 in 0.22.
  - Docstring example with `n_splits=3, test_size=2, gap=2` on 12 samples: fold 0 trains on 0–3 and tests on 6–7.
- **[local test] The panel pitfall.** The 12-series panel was stacked and sorted by (store, item, date). For **all three** `TimeSeriesSplit` folds, the training rows reached 2025-12-31 while the test rows started at 2024-01-01: the model trained on the future. Sorting by date and setting `gap=84` rows (7 days × 12 series) fixed the ordering. Splitting over the array of **unique dates** is cleaner: `TimeSeriesSplit(n_splits=3, test_size=28, gap=7)` gave train ≤ 2025-10-01 and test 2025-10-09 … 2025-11-05 (all 12 series), with a 7-day embargo.
- **mlforecast `cross_validation(df, n_windows, h, step_size=None, refit=True, input_size=None, ...)`.** `step_size` defaults to h. `refit` can be False (train once) or an integer (retrain every k windows). `input_size` is the "Maximum training samples per serie in each window. If None, will use an expanding window" — [mlforecast 1.1.0 docstring](https://pypi.org/project/mlforecast/1.1.0/).
- **skforecast 0.27.0 `TimeSeriesFold`.**
  - Signature: `TimeSeriesFold(steps, initial_train_size=None, fold_stride=None, window_size=None, differentiation=None, refit=False, fixed_train_size=True, gap=0, skip_folds=None, allow_incomplete_fold=True, ...)`.
  - **Flag: the defaults are `refit=False` and `fixed_train_size=True`.** By default the model is fitted once and never retrained across folds. Set `refit=True, fixed_train_size=False` for a true expanding-window refit backtest.

  — [skforecast 0.27.0 signature (PyPI)](https://pypi.org/project/skforecast/0.27.0/).
- **sktime 1.3.0 splitters.** `ExpandingWindowSplitter(fh=1, initial_window=10, step_length=1)` and `SlidingWindowSplitter(fh=1, window_length=10, step_length=1, ...)` — [sktime 1.3.0 (PyPI)](https://pypi.org/project/sktime/1.3.0/).
- **Hyndman's `tsCV`.** It applies the method to successive training subsets and records the h-step error at each origin (actual − predicted). A fixed window is optional, and `initial` sets an initial period with no cross-validation — [forecast::tsCV R documentation, via search](https://search.r-project.org/CRAN/refmans/forecast/html/tsCV.html). The rolling-origin procedure "can be modified to allow multistep errors to be used" — [SAS blog: Rob Hyndman on time series cross-validation, via search](https://blogs.sas.com/content/forecasting/2016/06/09/rob-hyndman-on-time-series-cross-validation).
- **When K-fold is acceptable (Bergmeir, Hyndman & Koo, CSDA 2018).**
  - For **purely autoregressive** models, standard K-fold CV is valid *provided the models have uncorrelated errors*, and it performed favourably compared with out-of-sample evaluation — [IDEAS/RePEc, via search](https://ideas.repec.org/a/eee/csdana/v120y2018icp70-83.html).
  - R's `CVar` implements this and runs a Ljung-Box test. If the test is significant, "the cross-validated errors can underestimate the generalization error" — [forecast::CVar docs, via search](https://search.r-project.org/CRAN/refmans/forecast/html/CVar.html).
  - **Contested:** a 2025 Kansas City Fed working paper argues bias remains in general — [Lusompa 2025](https://www.kansascityfed.org/documents/13302/rwp25-17lusompa.pdf).
- **MASE.** The MAE is divided by a scale Q, the in-sample MAE of a naive forecast. For non-seasonal data Q is the mean absolute first difference. MASE was proposed by Hyndman & Koehler (IJF 2006) — [UNM course slides based on fpp3, via search](https://math.unm.edu/~lil/Stat581/3b-accuracy.pdf). utilsforecast's `mase` compares "the mean absolute errors of the prediction … against the mean absolute errors of the seasonal naive model" and takes a `seasonality` argument (hourly 24, daily 7, weekly 52, monthly 12, quarterly 4). It was part of the M4 OWA — [utilsforecast 0.2.17 docstring](https://pypi.org/project/utilsforecast/0.2.17/).
- **MAPE.** "The closer to zero an observed value is, the higher penalty MAPE loss assigns to the corresponding error" — [utilsforecast 0.2.17 docstring](https://pypi.org/project/utilsforecast/0.2.17/). **[local test]** A single zero actual makes MAPE `inf`.
- **sMAPE.**
  - **[local test]** With actual = 100, a forecast of 150 scores **40.0%** and a forecast of 50 scores **66.7%**, using the classic 2|F−A|/(|A|+|F|) definition. Errors of the same size are penalised differently, so sMAPE is not symmetric.
  - **Flag:** utilsforecast's `smape` computes |y−ŷ| / (|y|+|ŷ|) *without the factor 2* (verified in source). It is bounded 0–1, i.e. half the classic 0–200% sMAPE, so do not compare its numbers with papers directly — [utilsforecast 0.2.17](https://pypi.org/project/utilsforecast/0.2.17/).
- **Pinball (quantile) loss.** It weights absolute deviations asymmetrically, and q = 0.5 gives the median loss. utilsforecast also provides `scaled_crps`, a scaled CRPS "as proposed by Rangapuram (2021)" — [utilsforecast 0.2.17 docstrings](https://pypi.org/project/utilsforecast/0.2.17/).
- **[local test] Baselines matter.** Over 3 rolling origins × 28 days, 12 series:

  | Model | MAE | RMSE | MASE |
  |---|---|---|---|
  | Naive | 12.28 | 14.89 | 1.149 |
  | SeasonalNaive(7) | 12.46 | 15.76 | 1.165 |
  | AutoETS | **9.06** | 11.10 | 0.850 |
  | LightGBM recursive | 9.17 | 11.26 | 0.860 |
  | LightGBM direct | 9.44 | 11.82 | 0.885 |

  On these smooth synthetic series, a tuned statistical model narrowly beat LightGBM.

### Inferences
- **Why random K-fold is wrong for forecasting.** Neighbouring time points are correlated. A random fold puts t−1 and t+1 in training and t in test, so the model "interpolates" instead of forecasting. Worse, rolling and lag features computed over the whole table carry information across the boundary. The `gap` (embargo) removes the training rows whose *label* window overlaps the test period, or whose features would need test-period data. Set it to at least `h − 1` when labels are multi-step aggregates. For direct-strategy labels, setting it to the horizon is the safe choice.
- **Design of the backtest.**
  - Choose `h` equal to the business horizon, and `step_size` ≤ h.
  - Use enough windows to cover different seasons. Three or more is a minimum, and covering a full year of origins is better for strong seasonality.
  - Use an expanding window by default. Switch to sliding (`input_size`, `max_train_size`, `fixed_train_size=True`) when old regimes hurt.
  - Retrain at the cadence you will retrain in production (`refit`).
  - Report the error **per horizon step** as well as overall.
- **Which metric when** (background knowledge, consistent with FPP3; otexts.com could not be re-fetched):
  - **MAE** is minimised by the **median** forecast. **RMSE** is minimised by the **mean**, so choose the one that matches the decision. Inventory sums want unbiased means; "typical day" reporting suits the median.
  - **MAPE** is undefined at zero, explodes near zero and assumes a meaningful zero (no temperatures in °C). Avoid it for intermittent demand.
  - **sMAPE** is not symmetric despite its name, and different libraries scale it differently.
  - **MASE and RMSSE** are scale-free, so you can average across series. They are interpretable against the seasonal naive (MASE < 1 means better), and finite unless the in-sample series is constant.
  - **WAPE** (Σ|e| / Σ|y|) is the business-friendly volume-weighted alternative to MAPE.
  - **Pinball loss** at several quantiles, or CRPS, is for probabilistic forecasts and safety-stock decisions.
- **Mandatory baselines.**
  - **Naive** (last value) is optimal for a random walk.
  - **Seasonal naive** (value one season ago) captures pure seasonality.
  - Add **a mean or rolling mean** and one **automatic statistical model** (AutoETS or AutoARIMA).
  - An ML model that cannot beat seasonal naive **at every horizon** is not ready. MASE bakes the seasonal-naive comparison into the number.
- **Panel CV rule.** Split on time stamps, never on row indices, and keep all series in every fold. mlforecast, statsforecast, skforecast multi-series, Darts and sktime all do this natively. Only raw `TimeSeriesSplit` needs the unique-dates trick shown below.

#### Tested snippet — leakage-safe TimeSeriesSplit for a panel (split over unique dates) [local test]
```python
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
dates = np.sort(df["ds"].unique())
for tr_i, te_i in TimeSeriesSplit(n_splits=3, test_size=28, gap=7).split(dates):
    train, test = df[df["ds"].isin(dates[tr_i])], df[df["ds"].isin(dates[te_i])]
    # fit on train (features computed only from rows <= train.ds.max()), evaluate on test
```

#### Tested snippet — skforecast expanding-window refit backtest [local test]
```python
from skforecast.recursive import ForecasterRecursive
from skforecast.direct import ForecasterDirect
from skforecast.preprocessing import RollingFeatures
from skforecast.model_selection import TimeSeriesFold, backtesting_forecaster
cv = TimeSeriesFold(steps=28, initial_train_size=len(y) - 3*28, refit=True, fixed_train_size=False, gap=0)
wf = RollingFeatures(stats=["mean", "std", "ewm"], window_sizes=[7, 28, 7])
f = ForecasterDirect(estimator=lgb.LGBMRegressor(verbose=-1), lags=[1, 7, 14], window_features=wf, steps=28)
metric, preds = backtesting_forecaster(forecaster=f, y=y, exog=exog, cv=cv, metric="mean_absolute_error", show_progress=False)
```

#### Tested snippet — scoring per cutoff with MASE needing the training data [local test]
```python
from functools import partial
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import mae, rmse, mase, smape
scores = []
for c in cv.cutoff.unique():
    part, train = cv[cv.cutoff == c].drop(columns="cutoff"), df[df.ds <= c][["unique_id", "ds", "y"]]
    scores.append(evaluate(part, metrics=[mae, rmse, smape, partial(mase, seasonality=7)],
                           models=["SeasonalNaive", "AutoETS", "lgbm"], train_df=train))
```

### Gaps
- The scikit-learn user-guide page for time-series CV and FPP3 §5.8–5.10 could not be fetched. The parameter facts above come from the installed docstring, which is the authoritative API text for 1.9.1.
- I found no source that standardises the size of the embargo (`gap`) for multi-step feature windows. The rule above (at least h−1, or simply h) is a reasoned inference.

---

## 5. Lessons from the M5 competition and other forecasting competitions about feature engineering for LightGBM

### Takeaway
M5 (Walmart, 42,840 hierarchical series, 28-day horizon) was won by **global LightGBM models trained on pooled series**, using lagged sales at several aggregation levels, rolling statistics shifted by the horizon, calendar, SNAP and event features, and **price features**. They used a Tweedie-type objective for intermittent, over-dispersed demand, and the winner averaged **recursive and direct** models. The gains over statistical benchmarks were large at aggregate levels but small at the item-store level.

### Cited Findings
- **All of the top 50 used ML.** Every one of the 50 best methods used machine learning, described as a first for an M competition. The top 50 beat the strongest statistical benchmark by more than 14%, and the top five by more than 20% — [Makridakis, Spiliotis & Assimakopoulos, "M5 accuracy competition: Results, findings, and conclusions", IJF 2022, via search summary](https://www.sciencedirect.com/science/article/pii/S0169207021001874); [Columbia-hosted PDF](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf).
- **LightGBM dominated.** Nearly all of the top 50 used some form of LightGBM, and the authors call this a key finding — [ResearchGate listing of the paper, via search summary](https://www.researchgate.net/publication/344487258_The_M5_Accuracy_competition_Results_findings_and_conclusions).
- **Gains varied by level.** The top method was **22.4%** more accurate than the best statistical benchmark (exponential smoothing). The improvement was about **53% at the top level, about 31% at middle levels and only about 3% at the lowest (item-store) level**. Only **48.4%** of teams beat the top statistical benchmark — [Makridakis et al., "The M5 competition: Conclusions", IJF 2022, Bath post-print, via search summary](https://researchportal.bath.ac.uk/files/233855891/IJF_2022_M5_Conclusions_post_print_.pdf).
- **The winning method.** In & Jung (IJF 2022, vol. 38(4)) trained all base models with LightGBM, using **direct or recursive** multi-step forecasting, "from three different levels of data pools". A simple average of multiple direct and recursive models (DRFAM) gave "complementary effects" — [RePEc listing, via search summary](https://econpapers.repec.org/RePEc:eee:intfor:v:38:y:2022:i:4:p:1386-1399).
- **Cross-learning.** A later analysis notes that the winning teams all used cross-learning (global) approaches — [Medium: Predicting the Future… with Learnings from the M5 Competition, via search (informal)](https://medium.com/analytics-vidhya/predicting-the-future-with-learnings-from-the-m5-competition-d54e84ca3d0d).
- **btrotta's solution.** Features were "mostly common sense": date features plus "lagged sales at various levels of aggregation". It used 3 years of data to compute features and 1 year to train, with one model per horizon day — [btrotta/kaggle-m5 README, via search summary](https://github.com/btrotta/kaggle-m5).
- **Informal accounts of other teams.** One solution used lags from 28 to 42 days and about 80 store/product features. Price-related features were reported as significantly important — [Medium, M5 Forecasting-Accuracy write-up, via search (informal; medal claims not verified)](https://medium.com/analytics-vidhya/m5-forecasting-accuracy-time-series-forecasting-using-walmart-sales-data-374765d3f1f7).
- **Error measure.** M5 scored accuracy with **WRMSSE**, a weighted average of RMSSE over all 42,840 bottom-level and aggregated series. The RMSSE denominator is computed only over periods in which the product is actively sold — [arXiv:2103.08250 and arXiv:2310.13029, via search summary](https://arxiv.org/html/2310.13029v1).
- **Tweedie objective.** The winning approach considered LightGBM's Tweedie objective. Ziel argues the data show "strong overdispersion and sporadic demand, especially zero demand" — [arXiv:2107.06675, attribution via search summary, not read](https://pdf.arxiv.org/pdf/2107.06675). Another paper says LightGBM with negative-binomial loss was not competitive, so the choice of objective matters — [arXiv:2502.19086, via search summary](https://arxiv.org/pdf/2502.19086).
- **Official materials.** The `Mcompetitions/M5-methods` repository holds the winners' code, the scores and ranks of the top 50, the competitors' guide (set-up, measures, benchmarks) and the 24 accuracy benchmarks — [M5-methods README](https://github.com/Mcompetitions/M5-methods).

### Inferences
- **Transferable lessons for LightGBM forecasting:**
  1. **Pool series into one global model** (with IDs, hierarchy levels and category as categoricals). Optionally train one model per store or department, as the winner's "levels of data pools" did, and average.
  2. **Shift-by-horizon lags and windows** (lags 28–42 and rolling 7–180 days on lag 28) make one feature set legal for every horizon. Blend with recursive models to recover short-horizon sharpness.
  3. **Aggregated-level features**, i.e. lagged and rolled sales of the item across all stores and of the department in the store, give sparse bottom-level series a denoised signal.
  4. **Known-future drivers**: price, price change relative to the item's recent mean, price relative to the category, SNAP days, events and calendar.
  5. **Objective matched to the data**: Tweedie or Poisson for counts with many zeros, rather than squared error on raw counts.
  6. **Validate on several 28-day windows that mimic the leaderboard split**, and expect gains at the bottom level to be small.
- **The other side of the coin.** About half the teams did not beat the best statistical benchmark, and the bottom-level gain was about 3%. That supports making seasonal naive and ETS mandatory baselines (section 4).
- **Earlier competitions** (background knowledge, not re-verified here): M4 (2018) was won by a hybrid of exponential smoothing and an RNN, with statistical combinations close behind. Pure ML only took the lead in M5, where there was rich covariate information and many related series.

### Gaps
- The full M5 papers and the Kaggle discussion write-ups were not readable from this session (ScienceDirect, arXiv and Kaggle were blocked; GitHub HTML returned 403). Exact per-team features and WRMSSE values are therefore not given.
- I could not verify the medal claims made in the informal blog sources.
- Two 2026 arXiv preprints surfaced in search: "Global tree forecasters collapse at the hierarchical aggregate" ([arXiv:2609.27912](https://arxiv.org/pdf/2609.27912)) and "Forecasting Retail Sales at Every Grain…" ([arXiv:2610.25170](https://arxiv.org/pdf/2610.25170)). They look relevant but were **not read or checked**, so treat them as leads, not findings.

---

## 6. Computing lag and rolling features in PostgreSQL (window functions, generate_series to fill gaps, date_trunc, date_bin) versus in Python

### Takeaway
PostgreSQL can compute every classic forecasting feature with window functions: `LAG`, `AVG/STDDEV … OVER (ROWS BETWEEN k PRECEDING AND 1 PRECEDING)`, expanding frames, and even an EWM through a small custom aggregate. The results matched pandas exactly in local tests. The two things that bite are:
- **ROWS frames count rows, not time.** Build a dense calendar with `generate_series` first, or use `RANGE` with interval offsets (PostgreSQL 11+).
- **Day boundaries depend on the time zone.**

Do the heavy aggregation, gap-filling and point-in-time features in SQL. Do recursive multi-step forecasting, target transforms and anything that must be recomputed per backtest fold in Python.

### Cited Findings
- **`date_bin()` was added in PostgreSQL 14** (commits 49ab61f0b and 496e58bb0, 2021). A later minor release fixed "mis-rounding and overflow hazards in `date_bin()`" when the source timestamp is before the origin — [PostgreSQL REL_14_STABLE release-14.sgml (source of the release notes)](https://github.com/postgres/postgres/blob/REL_14_STABLE/doc/src/sgml/release-14.sgml).
- **RANGE offsets.** PostgreSQL 11 window functions support "all framing options shown in the SQL:2011 standard, including RANGE distance PRECEDING/FOLLOWING, GROUPS mode, and frame exclusion options" — [PostgreSQL 11 release notes, via search](https://www.postgresql.org/docs/release/11.0/). The offset arithmetic is type-specific, through btree "in_range" support functions — [pgsql-committers message, via search](https://www.postgresql.org/message-id/E1ejHwx-0000GP-8F%40gemulon.postgresql.org).
- **[local test] `date_bin` limits.** `date_bin('1 month', …)` fails with "timestamps cannot be binned into intervals containing months or years". Use `date_trunc('month', …)` for calendar months. `date_bin('15 minutes', ts, origin)` and `date_bin('7 days', ts, timestamptz '2024-01-03')` (weeks starting on Wednesday) both worked.
- **[local test] Time zones.** `date_trunc('month', timestamptz '2026-03-31 23:30+00', 'Europe/London')` returned `2026-03-31 23:00+00`, i.e. 1 April 00:00 BST. Separately, in the synthetic data, events generated for 31 Dec 2025 local time landed on **2026-01-01 in UTC**: the same row falls on different days depending on the session time zone.
- **[local test] Gap filling.** A per-series `generate_series` grid turned **6,891** sparse series-days into **8,769** dense rows, of which **1,881** were filled. This was identical to `utilsforecast.fill_gaps(start='per_serie')`.
- **[local test] ROWS vs RANGE on gappy data.** On the *un-filled* table, a 7-day mean using `ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING` differed from `RANGE BETWEEN INTERVAL '7 days' PRECEDING AND INTERVAL '1 day' PRECEDING` in **6,402 of 6,891 rows (93%)**.
- **[local test] SQL matches pandas.** On the dense table, SQL `LAG`, rolling mean and std, rolling mean shifted by 28, expanding mean and the custom EWM aggregate matched the pandas `shift`→`rolling`/`expanding`/`ewm(adjust=False)` equivalents. The maximum absolute difference was ≤ 1.04×10⁻¹³ and the NULL/NaN patterns were identical.
- **[local test] Performance.** With an index on `(store_id, item_id, d)`, `EXPLAIN` showed `WindowAgg → WindowAgg → Index Scan`, with no explicit Sort node, for a query with several window functions sharing one `WINDOW w` clause.

### Inferences
- **Why push features into SQL.** Aggregating 10⁷ events into a daily panel in the database moves orders of magnitude less data to Python. The window functions are exact and auditable, and a materialised feature table becomes a shared, point-in-time-correct source for classification, regression and forecasting alike. One `WINDOW w AS (PARTITION BY series ORDER BY d)` clause shared across many features means one sort or index pass.
- **What to keep in Python:**
  1. **Recursive forecasting**, where features must be rebuilt from predictions step by step. Libraries do this; SQL cannot.
  2. **Target transforms and per-series scalers** that must be refitted on each backtest window.
  3. **Holiday calendars** (the `holidays` package), unless you load them into a calendar table.
  4. **Quick iteration.**

  A good split is to keep the SQL feature table "as of each date" (past-only features), then let mlforecast or skforecast build forecast-time features.
- **Point-in-time correctness in SQL.** Every frame should end at `1 PRECEDING` (or at `h PRECEDING` for direct features). Never use `CURRENT ROW` for target-derived features, never use `FOLLOWING`, and never use whole-partition aggregates such as `avg(y) OVER (PARTITION BY id)` as features. The last of these reads the future.
- **Partial windows.** Early rows have fewer than k observations. Emit `count(y) OVER (… same frame …)` and either null out partial windows or let the model see the count.
- **Intermittent demand features in SQL.** Useful examples are days since the last non-zero sale, the zero share over the last 28 days, and the mean of non-zero values. All are cheap with `FILTER (WHERE y > 0)` inside window aggregates.
- **Version notes.** The snippets need PostgreSQL ≥ 14 for `date_bin` and ≥ 11 for RANGE interval offsets. The rest is PostgreSQL 9.x-era SQL. From memory, not re-verified here: the three-argument `date_trunc(field, ts, zone)` arrived in PostgreSQL 12.

#### Tested snippet — events → dense daily panel → leakage-safe features (PostgreSQL 14+) [local test]
```sql
-- 1) aggregate events to the day (fix the time zone explicitly!)
CREATE TABLE daily_raw AS
SELECT store_id, item_id, (sold_at AT TIME ZONE 'UTC')::date AS d,
       sum(qty) AS qty, avg(unit_price) AS price
FROM sales_events GROUP BY 1, 2, 3;

-- 2) dense grid: each series from its own first day to a common end date
CREATE TABLE daily AS
WITH series AS (SELECT store_id, item_id, min(d) AS first_d FROM daily_raw GROUP BY 1, 2),
grid AS (
  SELECT s.store_id, s.item_id, g.d::date AS d
  FROM series s
  CROSS JOIN LATERAL generate_series(s.first_d, date '2025-12-31', interval '1 day') AS g(d))
SELECT g.store_id, g.item_id, g.d,
       COALESCE(r.qty, 0)   AS qty,          -- "no row" = zero sales (business assumption)
       (r.qty IS NULL)::int AS was_missing,  -- keep the indicator
       r.price              AS price_raw     -- never coalesce price to 0
FROM grid g LEFT JOIN daily_raw r USING (store_id, item_id, d);
CREATE INDEX ON daily (store_id, item_id, d);

-- 3) features: every frame ends BEFORE the current row
SELECT store_id, item_id, d, qty,
  lag(qty, 1)  OVER w AS lag_1,
  lag(qty, 7)  OVER w AS lag_7,
  avg(qty)         OVER (w ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING)  AS roll_mean_7,
  stddev_samp(qty) OVER (w ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING)  AS roll_std_7,
  count(qty)       OVER (w ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING)  AS roll_n_7,
  avg(qty)         OVER (w ROWS BETWEEN 55 PRECEDING AND 28 PRECEDING) AS roll_mean_28_shift28,  -- legal for h <= 28
  avg(qty)         OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS expanding_mean,
  (lag(qty,7) OVER w + lag(qty,14) OVER w + lag(qty,21) OVER w + lag(qty,28) OVER w) / 4.0 AS same_dow_mean_4w,
  d - max(d) FILTER (WHERE qty > 0) OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS days_since_sale,
  extract(isodow FROM d)::int AS dow,                         -- known-future calendar
  sin(2*pi()*extract(doy FROM d)/365.25) AS sin_y1,           -- Fourier pair k=1 (yearly)
  cos(2*pi()*extract(doy FROM d)/365.25) AS cos_y1
FROM daily
WINDOW w AS (PARTITION BY store_id, item_id ORDER BY d);

-- On data you have NOT densified, use a time-based frame instead of ROWS:
--   avg(qty) OVER (PARTITION BY store_id, item_id ORDER BY d
--                  RANGE BETWEEN INTERVAL '7 days' PRECEDING AND INTERVAL '1 day' PRECEDING)
```

#### Tested snippet — exponentially weighted mean as a custom aggregate (past-only) [local test]
```sql
CREATE OR REPLACE FUNCTION ewm_step(state float8, x float8, alpha float8) RETURNS float8
LANGUAGE sql IMMUTABLE AS $$
  SELECT CASE WHEN x IS NULL THEN state WHEN state IS NULL THEN x ELSE alpha*x + (1-alpha)*state END $$;
CREATE AGGREGATE ewm(float8, float8) (SFUNC = ewm_step, STYPE = float8);

SELECT store_id, item_id, d, qty,
       ewm(qty::float8, 0.3) OVER (PARTITION BY store_id, item_id ORDER BY d
                                   ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS ewm_03_past
FROM daily;
-- equals pandas: s.ewm(alpha=0.3, adjust=False).mean().shift(1)
-- (creating functions needs CREATE privilege on a schema: do it in a scratch schema, not on a live production DB)
```

#### Tested snippet — bucketing raw timestamps [local test]
```sql
SELECT date_trunc('hour', sold_at)                               AS hour_bucket,
       date_trunc('week', sold_at)::date                         AS iso_week_start,   -- Monday
       date_bin('15 minutes', sold_at, timestamptz '2000-01-01') AS bin_15min,        -- PG14+
       date_bin('7 days', sold_at, timestamptz '2024-01-03')     AS week_from_wed,    -- custom week start
       date_trunc('month', sold_at, 'Europe/London')             AS month_london       -- tz-aware truncation
FROM sales_events;
```

### Gaps
- `postgresql.org` documentation pages could not be fetched. Function behaviour was verified empirically on PostgreSQL 16.15 and from the release-notes source on GitHub. I did not test behaviour on PostgreSQL 17–19.
- I did not benchmark SQL against pandas or polars feature computation at scale (10⁷+ rows). The performance claim is limited to the observed plan shape.

---

## 7. Brief: feature extraction for time-series classification and regression (tsfresh, catch22, ROCKET/MiniRocket)

### Takeaway
When each *sample* is a whole series (a sensor trace, a customer's 90-day activity curve) and the label is a class or a number, turn each series into a fixed-length feature vector and use any tabular model. The options trade interpretability against accuracy:
- **catch22**: 22 interpretable, cheap features. Start here.
- **tsfresh**: about 780 features per channel, with hypothesis-test filtering. Thorough but slow, and it needs selection.
- **MiniRocket**: about 10,000 random-convolution features plus a linear model. Usually the most accurate cheap option, but opaque.

### Cited Findings
- **catch22.** "a set of 22 time-series features, implemented in C and available in Python, R, Julia and MATLAB". It is "a high-performing, minimally redundant subset of the more than 7000 features in hctsa, selected for their classification performance across 93 real-world time-series classification problems (Lubba et al., 2019)". `catch24=True` adds the mean and standard deviation — [catch22 README](https://github.com/DynamicsAndNeuralSystems/catch22). **[local test]** `pycatch22.catch22_all(x, catch24=True)` returned 24 named features.
- **tsfresh.** "Time Series Feature extraction based on scalable hypothesis tests". It extracts "100s of features", such as the number of peaks and the time-reversal symmetry statistic, then filters irrelevant ones with a multiple-testing procedure — [tsfresh README](https://github.com/blue-yonder/tsfresh). **[local test]** Comprehensive settings gave 783 features per input column (75 calculators).
- **MiniRocket.**
  - It is "up to 75 times faster than Rocket on larger datasets", more than 30× faster on average across the 109 UCR datasets, "almost deterministic" and with "essentially the same accuracy".
  - ROCKET convolves each series with 10,000 random kernels and pools each with max and PPV (proportion of positive values), giving 20,000 features. MiniRocket keeps PPV only (about 10,000 features).
  - The features feed a ridge classifier, or logistic regression with SGD for large data.

  — [Dempster, Schmidt & Webb, KDD 2021, arXiv:2012.08791, via search summary](https://arxiv.org/abs/2012.08791). **[local test]** aeon 1.6.0 `MiniRocket` produced **9,996** features per series.
- **aeon 1.6.0** lists Hydra-MultiRocket (Dempster et al. 2023), HIVE-COTE 2.0, InceptionTime and DrCIF (regression). The current classification benchmark is the "bake off redux" (Middlehurst et al. 2025). Its quick-start uses `RocketClassifier` and `MultiRocketHydraClassifier` — [aeon README](https://github.com/aeon-toolkit/aeon).

### Inferences
- **Why these features work.**
  - catch22 and tsfresh summarise distribution, autocorrelation, spectral content, entropy and peaks: the "shape statistics" that separate classes regardless of where in the series an event happens.
  - ROCKET-type kernels are random pattern detectors at many dilations. PPV measures "how much of the series matches this pattern". A linear model then picks the informative detectors, which works well because the feature space is huge but regularised.
- **When to use which.**
  - **catch22**: a fast first pass, explainability, or features to add alongside the tabular features from PostgreSQL.
  - **tsfresh**: when you can afford the compute and want named features. Run `select_features` **inside the training fold only**, because selection with the label is a leakage risk.
  - **MiniRocket or MultiRocket-Hydra**: when accuracy matters and the series are equal-length and fairly long.
- **Leakage for classification and regression built from event histories** (e.g. churn from transactions): compute all window features **relative to a per-entity cutoff date** (`WHERE event_ts < cutoff`), never on the full history. Validate with a time-based split on the cutoff.
- **Not for forecasting.** These extractors summarise a whole window. Using them for forecasting means computing them over trailing windows that end at t−1, which is expensive. Lag and rolling features are usually enough.

### Gaps
- I did not verify the exact multiple-testing correction used by tsfresh's `select_features`. From background knowledge it is Benjamini–Yekutieli, but I did not re-check this against the docs, which were blocked.
- I did not find 2026 benchmark numbers that compare catch22, tsfresh and MiniRocket on regression (rather than classification) tasks.
