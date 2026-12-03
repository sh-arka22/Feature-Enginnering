# Single-feature transformations, categorical encodings, missing data and outliers for tabular ML (PostgreSQL source, Python modelling)

Research note compiled 3 December 2026, in British English. **How the sources were reached:** the research sandbox could not reach scikit-learn.org, readthedocs.io, catboost.ai, imbalanced-learn.org, bookdown.org or arxiv.org directly. Documentation was therefore read from each project's own source files on GitHub (`raw.githubusercontent.com`). The scikit-learn user-guide text was taken from the `1.9.X` release branch where stated, or from `main` where only released (≤1.9) version tags are cited. Package versions come from the live PyPI JSON API. The links below point to the rendered documentation pages (same text) and, where useful, to the GitHub source. **Library versions current on PyPI (3 Dec 2026):** scikit-learn 1.9.1 (10 Sep 2026), LightGBM 4.7.0 (18 Jul 2026), XGBoost 3.4.1 (15 Aug 2026), CatBoost 1.2.10 (18 Feb 2026), imbalanced-learn 0.14.2 (7 Jun 2026), optbinning 1.1.0 (22 Nov 2026), feature-engine 1.9.4 (27 Feb 2026), category-encoders 2.11.2 (24 Oct 2026), pandas 3.1.2 (30 Nov 2026), polars 2.2.0 (24 Nov 2026). Sources: [PyPI scikit-learn](https://pypi.org/project/scikit-learn/), [PyPI lightgbm](https://pypi.org/project/lightgbm/), [PyPI xgboost](https://pypi.org/project/xgboost/), [PyPI catboost](https://pypi.org/project/catboost/), [PyPI imbalanced-learn](https://pypi.org/project/imbalanced-learn/), [PyPI optbinning](https://pypi.org/project/optbinning/), [PyPI feature-engine](https://pypi.org/project/feature-engine/), [PyPI category-encoders](https://pypi.org/project/category-encoders/), [PyPI pandas](https://pypi.org/project/pandas/), [PyPI polars](https://pypi.org/project/polars/). scikit-learn 1.9.0 was released on 2 June 2026, added narwhals as a dependency and supports Python 3.11–3.14 — [Zenodo record](https://zenodo.org/records/20510517), [What's new 1.9](https://scikit-learn.org/stable/whats_new/v1.9.html).

## Numeric features: when scaling matters, scaling choices, power/quantile transforms, clipping, binning, splines, ratios/interactions/polynomials

### Takeaway
Scaling and shape-changing transforms matter for models driven by the *values* of a feature: linear and GLM models with L1/L2 penalties, SVMs with RBF kernels, neural networks and k-NN/distance methods. Tree ensembles split on *order*, so any strictly monotonic transform (scaling, log, Box-Cox, quantile) leaves them essentially unchanged. For trees, the useful numeric engineering is to create new information the splits cannot easily build themselves: ratios, differences, domain aggregates and missing flags. For linear models, the bigger wins are non-linear expansions (splines, bins, interactions) and taming heavy tails (log, Yeo-Johnson, quantile, clipping). Every statistic involved — mean, standard deviation, median/IQR, λ, quantiles, bin edges, knots, clip limits — must be fitted on training data only.

### Cited Findings

#### Why scaling matters, and for whom
- scikit-learn: "Standardization of datasets is a **common requirement for many machine learning estimators**… they might behave badly if the individual features do not more or less look like standard normally distributed data". Elements of the objective "(such as the RBF kernel of Support Vector Machines or the l1 and l2 regularizers of linear models) may assume that all features are centered around zero or have variance in the same order. If a feature has a variance that is orders of magnitude larger than others, it might dominate the objective function" — [scikit-learn preprocessing guide](https://scikit-learn.org/stable/modules/preprocessing.html#standardization-or-mean-removal-and-variance-scaling)
- "If your data contains many outliers, scaling using the mean and variance of the data is likely to not work very well. In these cases, you can use `RobustScaler` as a drop-in replacement" — [scikit-learn preprocessing guide](https://scikit-learn.org/stable/modules/preprocessing.html#scaling-data-with-outliers)
- `RobustScaler` "removes the median and scales the data according to the quantile range (defaults to IQR…)". The default is `quantile_range=(25.0, 75.0)`, and the statistics are computed on the training set and stored for `transform` (added in 0.17) — [RobustScaler source, 1.9.X](https://github.com/scikit-learn/scikit-learn/blob/1.9.X/sklearn/preprocessing/_data.py); [API page](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.RobustScaler.html)
- Independent scaling may not be enough when a model assumes linear independence. `PCA(whiten=True)` can also remove linear correlation — [scikit-learn preprocessing guide](https://scikit-learn.org/stable/modules/preprocessing.html#scaling-data-with-outliers)

#### Power and quantile transforms
- Quantile and power transforms are both monotonic, "and thus preserve the rank of the values along each feature". A quantile transform applies G⁻¹(F(X)) (empirical CDF, then target quantile function). It "smooths out unusual distributions and is less influenced by outliers than scaling methods. It does, however, distort correlations and distances within and across features" — [scikit-learn non-linear transformation](https://scikit-learn.org/stable/modules/preprocessing.html#non-linear-transformation)
- `QuantileTransformer`: "Features values of new/unseen data that fall below or above the fitted range will be mapped to the bounds of the output distribution". It "may distort linear correlations between variables measured at the same scale but renders variables measured at different scales more directly comparable" (added in 0.19) — [QuantileTransformer source, 1.9.X](https://github.com/scikit-learn/scikit-learn/blob/1.9.X/sklearn/preprocessing/_data.py)
- With `output_distribution='normal'`, the median of the input becomes the mean of the output. The output is clipped so that the minimum and maximum (the 1e-7 and 1−1e-7 quantiles) do not become infinite — [scikit-learn preprocessing guide](https://scikit-learn.org/stable/modules/preprocessing.html#mapping-to-a-gaussian-distribution)
- `PowerTransformer` offers Yeo-Johnson and Box-Cox. They aim "to map data from any distribution to as close to a Gaussian distribution as possible in order to stabilize variance and minimize skewness". "Box-Cox can only be applied to strictly positive data". λ is "determined through maximum likelihood estimation". The output is standardised to zero mean and unit variance by default (`standardize=True`). For some distributions the transforms "are ineffective", so the guide stresses "visualizing the data before and after transformation" — [scikit-learn preprocessing guide](https://scikit-learn.org/stable/modules/preprocessing.html#mapping-to-a-gaussian-distribution)

#### Binning (discretisation)
- `KBinsDiscretizer` strategies: 'uniform' (constant width), 'quantile' (equally populated; this is the default), and 'kmeans' (bins from 1-D k-means per feature). The output is one-hot (sparse) by default (`encode='onehot'`), with `'onehot-dense'` and `'ordinal'` as alternatives. Bin edges are computed during `fit`, and the outer bins are open-ended (−∞ / +∞). Custom bins can be passed via `FunctionTransformer(pd.cut…)` — [scikit-learn discretisation guide](https://scikit-learn.org/stable/modules/preprocessing.html#k-bins-discretization)
- `KBinsDiscretizer` has a `quantile_method` parameter (added 1.7, changed in 1.9; the current default is `"averaged_inverted_cdf"`). It also has `subsample=200_000` by default for the quantile computation — [_discretization.py source](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/preprocessing/_discretization.py)
- optbinning (v1.1.0, Nov 2026) implements "a rigorous and flexible mathematical programming formulation to solve the optimal binning problem for a binary, continuous and multiclass target type". It supports monotonicity constraints (`monotonic_trend`, default `"auto"`; `"auto_heuristic"` for peak/valley shapes), CART pre-binning (`prebinning_method='cart'`, `max_n_prebins=20`, `min_prebin_size=0.05`), `special_codes`, a constraint-programming solver, and a binning table reporting Count, Event rate, WoE, IV and Jensen-Shannon divergence plus a "quality score". Methodology paper: arXiv:2001.08025 — [optbinning README](https://github.com/guillermo-navas-palencia/optbinning)
- feature-engine provides `EqualFrequencyDiscretiser`, `GeometricWidthDiscretiser` and `DecisionTreeDiscretiser`, as well as `LogTransformer`, `BoxCoxTransformer`, `YeoJohnsonTransformer`, `MathFeatures`, `RelativeFeatures` (ratios/differences against reference columns), `CyclicalFeatures` and `DecisionTreeFeatures` — [feature-engine README](https://github.com/feature-engine/feature_engine)
- Kuhn & Johnson (as quoted by a secondary source) define binning as translating "a quantitative variable into a set of two or more qualitative buckets" and say bin boundaries should be decided inside the resampling process — [Machine Learning Mastery quoting FES](https://machinelearningmastery.com/discretization-transforms-for-machine-learning/) (secondary; the book itself could not be fetched).

#### Splines and polynomials
- `PolynomialFeatures` maps (X1, X2) → (1, X1, X2, X1², X1X2, X2²). `interaction_only=True` keeps only the products. Polynomial features are implicit in polynomial-kernel methods — [scikit-learn polynomial features](https://scikit-learn.org/stable/modules/preprocessing.html#polynomial-features)
- `SplineTransformer` builds a B-spline basis per feature ("it won't give you interaction terms"). Its advantages over polynomials, per the guide: stable at low degree (usually 3) with a tuned number of knots; no Runge oscillation at the boundaries; an `extrapolation` option beyond the training range; and a banded design matrix (each row has only `degree+1` non-zeros), giving "a low condition number… important for stable algorithms of linear models". A `degree=0` spline equals `KBinsDiscretizer(encode='onehot-dense', n_bins=n_knots-1)` with matching knot strategy. A periodic option is used in the guide's cyclical feature engineering example — [scikit-learn spline transformer](https://scikit-learn.org/stable/modules/preprocessing.html#spline-transformer)

#### Leakage rule for all of the above
- "Data leakage occurs when information that would not be available at prediction time is used when building the model… **The general rule is to never call `fit` on the test data**… it is important that these transformations are only learnt from the training data". The guide recommends `Pipeline` to avoid this — [scikit-learn common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)

### Inferences

#### First-principles intuition
- **Why trees ignore scaling.** A tree split asks "is xⱼ < t?". For any strictly increasing g, the partition {x < t} is identical to {g(x) < g(t)}, so the set of achievable partitions — and the training loss — is unchanged. Histogram GBDTs (HistGradientBoosting, LightGBM, XGBoost `hist`) bin on quantiles first, which is also rank-based. So StandardScaler, log, Box-Cox, Yeo-Johnson and quantile transforms are, to first order, no-ops for trees. The exceptions are small: changed histogram bin edges, and ties or precision effects.
- **Why linear models, NNs and k-NN care.** (a) The L1/L2 penalty λ‖β‖ charges every coefficient on the same scale. A feature measured in pence needs a tiny β and is therefore barely penalised, while one measured in millions is effectively forced out. (b) Gradient descent conditioning: badly scaled features give elongated loss contours and slow or unstable training (NNs). (c) Distances, as in k-NN, KNNImputer, SMOTE, RBF kernels and k-means: the feature with the largest variance dominates the Euclidean distance.
- **Which scaler.** Use StandardScaler when the distribution is roughly symmetric. Use RobustScaler with heavy tails or outliers: median and IQR are not dragged by extremes, but the extremes remain extreme after scaling. MinMaxScaler is useful for bounded inputs (some NNs, image-like data), but a single outlier squashes everyone else into a tiny range. MaxAbsScaler is for sparse data because it does not centre. None of these change the *shape* of the distribution — only location and scale.
- **Why log/Box-Cox/Yeo-Johnson help linear models.** Many business quantities (income, spend, counts, durations) are multiplicative: effects act on percentages. log turns multiplicative effects into additive ones, compresses the right tail so a few extreme points no longer have huge leverage on OLS, and often stabilises variance. Box-Cox searches λ for the "most Gaussian" power. Yeo-Johnson extends this to zero and negative values. Use `np.log1p` for counts that include 0.
- **Quantile transform versus power transform.** The quantile transform is the nuclear option. It forces any marginal to uniform or normal and is very robust to outliers. But it is non-parametric (it needs a reasonable sample), destroys relative distances (a gap of £1k and a gap of £100k can map to the same step), and *clamps* unseen extremes to the training range. That clamping is dangerous for trending time series, where future values routinely exceed the training range: the model sees all of them as "the maximum".
- **Binning: when it helps and when it hurts.** Binning lets a *linear* model fit a step-shaped non-linear effect and isolates outliers into the end bins. It is the basis of scorecards (WoE per bin, monotonic constraints that are interpretable to regulators). Costs: information loss within bins, artificial jumps at the edges, and extra degrees of freedom. If the edges are chosen with the target (tree/optimal binning), they must be chosen inside each CV fold, or the validation score is optimistic. For GBDTs, pre-binning is almost always pointless: they already bin internally into about 255 quantile bins and pick edges supervised.
- **Splines versus polynomials versus bins.** For linear models, cubic splines with 5–10 knots are usually the best "smooth non-linearity" basis. They are local (changing one region does not swing the whole curve, unlike polynomials), well conditioned, and can extrapolate linearly. Periodic splines are the right tool for hour-of-day, day-of-week and month in forecasting: no discontinuity at 23:00→00:00, unlike raw integers or one-hot.
- **Ratios, differences and interactions — trees versus linear models.**
  - *Linear models* cannot represent x₁·x₂ or x₁/x₂ unless you create them. Explicit interactions or `PolynomialFeatures(interaction_only=True)` on a small, chosen set of columns help. A full polynomial expansion on many columns explodes combinatorially and needs strong regularisation.
  - *GBDTs* learn interactions through depth (each path is a conjunction), but only with axis-aligned splits. A boundary such as "debt/income > 0.4" is a diagonal line in (debt, income) space, which a tree can only approximate with a staircase of many splits and lots of data. A ratio collapses it into one split. So domain ratios (debt-to-income, price per m², spend per visit), differences (balance change, time since last event) and group-relative features (value ÷ category median) are where numeric feature engineering pays off for GBDTs. Products and polynomials of raw features rarely help GBDTs.
  - *Neural nets* can learn products, but they learn ratios and heavy-tailed inputs poorly unless the inputs are log-scaled or standardised.
- **Clipping and winsorising.** This caps the influence of extremes in linear and NN models, which is useful when extremes are errors or when the loss is squared. The clip limits are fitted statistics (for example the training 1st and 99th percentiles). Avoid clipping where the extremes are the signal (fraud, large claims).

#### Minimal code (scikit-learn ≥1.5; checked against 1.9 APIs as cited)
```python
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (StandardScaler, RobustScaler, PowerTransformer,
                                   QuantileTransformer, SplineTransformer, KBinsDiscretizer,
                                   FunctionTransformer)

class QuantileClipper(BaseEstimator, TransformerMixin):
    """Winsorise each column at training-set quantiles (limits learnt in fit only)."""
    def __init__(self, lower=0.01, upper=0.99):
        self.lower, self.upper = lower, upper
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

skewed_nonneg = make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                              SimpleImputer(strategy="median", add_indicator=True),
                              StandardScaler())
any_sign_skewed = make_pipeline(SimpleImputer(strategy="median"), QuantileClipper(),
                                PowerTransformer(method="yeo-johnson"))   # standardises by default
nonlinear_for_linear = make_pipeline(SimpleImputer(strategy="median"),
                                     SplineTransformer(n_knots=6, degree=3, extrapolation="linear"))

def periodic_spline(period, n_splines, degree=3):          # e.g. hour-of-day: period=24
    n_knots = n_splines + 1                                 # pattern from sklearn's cyclical FE example
    return SplineTransformer(degree=degree, n_knots=n_knots, extrapolation="periodic",
                             knots=np.linspace(0, period, n_knots).reshape(n_knots, 1))

pre_linear = ColumnTransformer([
    ("log",    skewed_nonneg,        ["income", "spend_90d"]),
    ("yj",     any_sign_skewed,      ["balance_change"]),
    ("spline", nonlinear_for_linear, ["age"]),
    ("hour",   periodic_spline(24, 12), ["hour"]),
])
# For a GBDT, skip all of the above: pass raw numerics (NaN allowed) plus engineered ratios.
```
```python
# Ratios/differences: deterministic row-wise -> safe in SQL or pandas (no fitted statistics)
df["debt_to_income"] = df["debt"] / df["income"].where(df["income"] > 0)   # NaN, not inf, when income <= 0
df["spend_per_visit"] = df["spend_90d"] / df["visits_90d"].replace(0, np.nan)
```

### Gaps
- Kuhn & Johnson's *Feature Engineering and Selection* (bookdown) could not be fetched (host blocked), so the book's specific arguments and simulations on binning harm, Box-Cox/Yeo-Johnson and spline usage are not quoted directly.
- I found no primary benchmark in this session that quantifies how much ratio or interaction features improve GBDTs compared with linear models. The tree/linear contrast above is first-principles reasoning, not a cited study. Kaggle grandmaster write-ups were not retrieved.
- The full `MinMaxScaler`/`MaxAbsScaler` sections were not extracted verbatim. The statements about them are standard behaviour, not quoted.

## Categorical features: one-hot, ordinal, count/frequency, target encoding (scikit-learn TargetEncoder), CatBoost ordered TS, WoE/IV, hashing, rare labels, native GBDT support, entity embeddings

### Takeaway
Encode by model family and cardinality:
- **Low cardinality:** one-hot for linear models and NNs; native categorical support for GBDTs.
- **High cardinality:** regularised (smoothed), cross-fitted target encoding, CatBoost's ordered target statistics, frequency encoding, hashing, or learned embeddings.
- **Ordinal integer codes:** only where the order is real, or for trees as a cheap baseline.

Target-based encodings — target/mean encoding, WoE, CatBoost CTRs — are the most powerful and the most leak-prone. scikit-learn's `TargetEncoder` (since 1.3) solves the leak with internal cross-fitting, but only through `fit_transform`.

### Cited Findings

#### One-hot, ordinal and infrequent categories (scikit-learn)
- `OrdinalEncoder` codes categories 0…K−1. Such codes "would interpret the categories as being ordered, which is often not desired". By default it passes through `np.nan`, and `encoded_missing_value` sets a code for missing values — [scikit-learn categorical encoding](https://scikit-learn.org/stable/modules/preprocessing.html#encoding-categorical-features)
- `OneHotEncoder` and `OrdinalEncoder` can group infrequent categories via `min_frequency` (an integer count, or a float fraction of samples) and `max_categories` (an upper limit on output features per input feature, including the "infrequent" bucket). For `OrdinalEncoder`, unknown and missing codes can add up to `max_categories + 2` integer codes — [scikit-learn infrequent categories](https://scikit-learn.org/stable/modules/preprocessing.html#infrequent-categories)
- `TargetEncoder` "See Also": treating ordinal codes as numeric leads to "arbitrarily ordered values and therefore typically lead to lower predictive performance". One-hot "is better suited for low cardinality categorical variables as it generate one new feature per unique category" — [TargetEncoder source](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/preprocessing/_target_encoder.py); [API page](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html)

#### scikit-learn `TargetEncoder` — exact behaviour (added 1.3; multiclass added 1.4; CV changes in 1.9)
- **Binary target:** Sᵢ = λᵢ·(n_iY / nᵢ) + (1−λᵢ)·(n_Y / n), with shrinkage λᵢ = nᵢ / (m + nᵢ), where m is the `smooth` parameter. "Large smoothing factors will put more weight on the global mean. When `smooth="auto"`, the smoothing factor is computed as an empirical Bayes estimate: m = σᵢ²/τ², where σᵢ² is the variance of `y` with category i and τ² is the global variance of `y`." — [scikit-learn Target Encoder guide](https://scikit-learn.org/stable/modules/preprocessing.html#target-encoder)
- **Multiclass:** S_ij = λᵢ·(n_iYj / nᵢ) + (1−λᵢ)·(n_Yj / n) per class j. The target is binarised one-vs-all with `LabelBinarizer`, "resulting in `n_features` * `n_classes` encoded output features" (`target_type='multiclass'` added in 1.4) — [guide](https://scikit-learn.org/stable/modules/preprocessing.html#target-encoder); [source](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/preprocessing/_target_encoder.py)
- **Continuous target:** Sᵢ = λᵢ·mean(y | category i) + (1−λᵢ)·mean(y) — [guide](https://scikit-learn.org/stable/modules/preprocessing.html#target-encoder)
- **Cross-fitting:** "`fit(X, y).transform(X)` does not equal `fit_transform(X, y)`". `fit_transform` splits the training data into k folds (`cv`, default 5) and "each fold is encoded using the encodings learnt using the other k-1 folds… training data should always be trained and transformed with `fit_transform(X_train, y_train)`". `fit` alone "does not use any cross fitting… It is discouraged… because it can introduce data leakage". `encodings_` (learnt on the full training data) are what `transform(X_test)` uses. The cross-fitting matters especially "for non-informative high-cardinality categorical variables" — [guide](https://scikit-learn.org/stable/modules/preprocessing.html#target-encoder)
- **CV details:** with an integer or `None`, `KFold` is used for continuous targets and `StratifiedKFold` otherwise. Since **1.9**, CV generators and iterables can be passed as `cv`. "Splitters where each sample index doesn't appear in the validation fold exactly once, raise a `ValueError`". `shuffle` (default True) and `random_state` are **deprecated in 1.9, to be removed in 1.11** — pass a CV generator instead. Since **1.9**, `groups` can be routed to `GroupKFold`/`StratifiedGroupKFold` inside `fit_transform` when `sklearn.set_config(enable_metadata_routing=True)` is set — [TargetEncoder source](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/preprocessing/_target_encoder.py); [What's new 1.9](https://scikit-learn.org/stable/whats_new/v1.9.html)
- **Pitfall:** with `target_type="auto"`, an integer target in 0–100 is inferred as "multiclass". Set `target_type="continuous"` for regression — [source](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/preprocessing/_target_encoder.py)
- **Missing and unseen values:** "TargetEncoder considers missing values, such as `np.nan` or `None`, as another category… Categories that are not seen during `fit` are encoded with the target mean, i.e. `target_mean_`" — [guide](https://scikit-learn.org/stable/modules/preprocessing.html#target-encoder)
- **Origins and evidence:** Micci-Barreca (2001), "A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems", SIGKDD Explorations 3(1):27–32 — [DOI](https://doi.org/10.1145/507533.507538). Pargent et al. (2022), "Regularized target encoding outperforms traditional methods in supervised machine learning with high cardinality features", Comput Stat 37:2671–2692 — [DOI](https://doi.org/10.1007/s00180-022-01207-6) (both cited in the scikit-learn guide; papers not read in full).

#### CatBoost ordered target statistics
- CatBoost converts categoricals to numbers *before each split*, using statistics on categories and on combinations of categoricals (and categorical-numeric combinations). Steps: random permutation of objects; label conversion (classification 0/1; multiclass integer ids; regression labels are **quantised into buckets**); then avg_target = (countInClass + prior) / (totalCount + 1), where totalCount counts objects *up to the current one* with the same category value. "These values are calculated individually for each object using data from previous objects." Several random permutations are generated — [CatBoost docs: transforming categorical features](https://catboost.ai/docs/en/concepts/algorithm-main-stages_cat-to-numberic) ([source](https://github.com/catboost/catboost/blob/master/catboost/docs/en/concepts/algorithm-main-stages_cat-to-numberic.md))
- Prokhorenkova et al. (NeurIPS 2018) identify "prediction shift" — the model's predictions on training points follow a different distribution from those on new data, caused by target leakage. Greedy target statistics leak because "the feature is computed using the target of the example itself". Ordered target statistics and ordered boosting (both permutation-based) avoid this — [arXiv:1706.09516](https://arxiv.org/abs/1706.09516); [NeurIPS PDF](https://papers.neurips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf)

#### Native categorical support in GBDTs
- **scikit-learn HistGradientBoosting:** native categorical splits, enabled via `categorical_features` (mask, indices, column names or `"from_dtype"` for DataFrames). "Native categorical support is often better than relying on one-hot encoding… because one-hot encoding requires more tree depth to achieve equivalent splits", and better than treating codes as ordinal. Cardinality must be `< max_bins`. Missing values in training become their own category. Categories unseen at fit time "will be treated as missing values". Split finding sorts categories by target variance and checks K−1 contiguous partitions instead of 2^(K−1)−1 (Fisher 1958) — [scikit-learn HGB categorical support](https://scikit-learn.org/stable/modules/ensemble.html#categorical-features-support)
- **LightGBM:** "offers good accuracy with integer-encoded categorical features" using Fisher's optimal partition, which "often performs better than one-hot encoding". Codes must be non-negative int32 (contiguous from 0 is best). Unseen categories at predict time are treated as missing. Use `min_data_per_group` and `cat_smooth` against over-fitting. "For a categorical feature with high cardinality… it often works best to treat the feature as numeric… or by embedding the categories in a low-dimensional numeric space". The current (latest/master) docs say `categorical_feature="auto"` treats *unordered* dataframe categoricals as categorical and *ordered* ones (pandas `ordered=True`, polars `Enum`) as numeric, normalised via narwhals. This may postdate 4.7.0 — check your installed version — [LightGBM Advanced Topics](https://lightgbm.readthedocs.io/en/latest/Advanced-Topics.html) ([source](https://github.com/microsoft/LightGBM/blob/master/docs/Advanced-Topics.rst)); [LightGBM Features: optimal split](https://lightgbm.readthedocs.io/en/latest/Features.html#optimal-split-for-categorical-features)
- **XGBoost:** categorical support since 1.5 (`enable_categorical=True`, `tree_method` `hist`/`approx`). Optimal partitioning since 1.6. `max_cat_to_onehot` chooses one-hot-style versus partition splits per feature (set it to 1 to always partition). Since **3.1** the Python interface remembers category encodings and re-codes new DataFrames (pandas, cuDF, polars, pyarrow, modin) at inference. Since **3.4.0**, partitioning is also supported for vector leaves (multi-output). Models must be saved as JSON to keep the categorical information — [XGBoost categorical tutorial](https://xgboost.readthedocs.io/en/stable/tutorials/categorical.html) ([source](https://github.com/dmlc/xgboost/blob/master/doc/tutorials/categorical.rst))

#### WoE/IV, hashing, rare labels, other encoder libraries, embeddings
- optbinning binning tables report WoE and IV per bin. In the README example, a bin with event rate 0.975 has WoE −3.13, which implies the convention WoE = ln(%non-events / %events). Categorical variables are also supported (`dtype`) — [optbinning README](https://github.com/guillermo-navas-palencia/optbinning)
- `FeatureHasher` (the "hashing trick") maps features to column indices with a hash function: "increased speed and reduced memory usage, at the expense of inspectability". There is no `inverse_transform`. Collisions are mitigated with a signed hash (`alternate_sign=True`, default) so "collisions are likely to cancel out rather than accumulate error". Output is always scipy CSR — [scikit-learn feature hashing](https://scikit-learn.org/stable/modules/feature_extraction.html#feature-hashing)
- category_encoders (2.11.2) provides unsupervised encoders (BaseN, Binary, Count, Hashing, Helmert/Sum/Backward-difference/Polynomial contrasts, One-Hot, Ordinal, Gray, Rank Hot, Multi-Hot) and supervised ones (CatBoost, Count Target, GLMM, James-Stein, LeaveOneOut, M-estimator, Target, Weight of Evidence, Quantile, Summary). It requires Python ≥3.11 and works as sklearn transformers — [category_encoders README](https://github.com/scikit-learn-contrib/category_encoders)
- feature-engine encoders: `MeanEncoder`, `WoEEncoder`, `RareLabelEncoder` (e.g. `RareLabelEncoder(tol=0.10, n_categories=3)`), `DecisionTreeEncoder`; selection: `DropHighPSIFeatures` — [feature-engine README](https://github.com/feature-engine/feature_engine)
- Entity embeddings (Guo & Berkhahn 2016) map categories into a learnt Euclidean space during supervised NN training. They reduce memory and speed training compared with one-hot, help generalisation for sparse high-cardinality data, and gave a third place in the Kaggle Rossmann competition — [arXiv:1604.06737](https://arxiv.org/abs/1604.06737)

### Inferences

#### Intuition per encoder
- **One-hot:** gives each category its own coefficient. That is perfect for linear models with a handful of levels. With 10k levels it creates 10k sparse columns, most with too little data to estimate (overfitting), and trees must "peel off" one level per split (depth-hungry). Use `handle_unknown="infrequent_if_exist"` plus `min_frequency` so that rare and unseen levels share one column.
- **Ordinal codes:** impose a fake order (Paris < London < Tokyo). Trees can still carve it up with several splits, so it is an acceptable quick GBDT baseline. Linear models are actively misled.
- **Count/frequency encoding:** replaces the label with "how common it is". It is unsupervised, so it carries no target leakage, but the counts must come from training data only. It helps when popularity itself is predictive. Unrelated categories with equal frequency collide.
- **Target/mean encoding:** replaces the label with "the average outcome for this category" — a one-number summary that is exactly what a model wants. The danger is a category seen once with y=1, which gets encoding 1.0: the model learns "encoding 1.0 ⇒ positive", which is pure memorisation of that row's own label. Two defences:
  - **Smoothing:** a Bayesian shrinkage towards the global mean. With m=20, a category with 3 rows is mostly prior, while one with 3,000 rows is mostly its own mean.
  - **Cross-fitting:** each row's encoding never uses its own label. The scikit-learn `smooth="auto"` m = σᵢ²/τ² shrinks noisier categories more.
- **CatBoost ordered TS:** is the "online" version — each row only sees labels of rows *before* it in a random permutation (or in time order). It achieves the same goal as cross-fitting without folds, at the cost of noisier encodings for early rows. Averaging over several permutations reduces that noise.
- **WoE (credit scoring):** WoE = ln(%goods in bin / %bads in bin) is the bin's log-odds relative to the population. A logistic regression on WoE-coded variables is therefore additive in log-odds (a scorecard). IV = Σ(%goods − %bads)·WoE is a univariate predictive-strength screen. WoE is target encoding on the log-odds scale and leaks exactly like it — fit within folds or on train only.
- **Hashing:** a fixed-width, memory-bounded encoder that handles unseen categories for free (useful for streaming or very high cardinality). The cost is collisions and lost interpretability. Good for linear models on huge sparse data; rarely better than native categorical support or target encoding for GBDTs.
- **Rare-label grouping:** pools noisy levels into "Other" before any encoding. It reduces variance and gives unseen production levels a home. The threshold is a fitted statistic (training frequencies).
- **Native GBDT categorical support:** the tree sorts categories by gradient statistics at *each node* and finds the best two-group split. It is effectively an in-tree, per-node target encoding, so it can overfit high-cardinality features with few rows per level. Hence LightGBM's `cat_smooth`/`min_data_per_group` and its advice to treat very high-cardinality features as numeric (for example target-encoded) or embedded.
- **Entity embeddings:** let the NN learn that "Tuesday ≈ Wednesday" or "postcode A ≈ postcode B". The learnt vectors can be extracted and fed to GBDTs as dense numeric features. Train them within the training folds only, or they leak.

#### Leakage and time-series notes
- In a scikit-learn `Pipeline`/`ColumnTransformer`, `fit` calls each transformer's `fit_transform`, so `TargetEncoder`'s cross-fitting happens automatically during `pipeline.fit`, and `predict` uses the full-data `encodings_`. Calling `encoder.fit(X_train).transform(X_train)` manually reintroduces the leak.
- **Grouped data** (several rows per customer): use `cv=GroupKFold(...)` with metadata routing (1.9+). Otherwise a customer's other rows leak their label into the encoding.
- **Time series:** `TimeSeriesSplit` never puts its first block in a validation fold, so it violates the "each sample in a validation fold exactly once" rule and should raise `ValueError` in `TargetEncoder`. Instead, compute an *expanding past-only* target mean (SQL window or pandas `groupby().cumsum()` shifted by the label delay), or use CatBoost with time-ordered statistics. Prefer native categorical support, which needs no target statistics outside the tree.
- Resampling (SMOTE or undersampling) *before* target encoding changes the global prior n_Y/n and the category means. Encode on the original distribution, inside the fold.

#### Minimal code
```python
from sklearn.preprocessing import OneHotEncoder, TargetEncoder
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

pre = ColumnTransformer([
    ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), ["channel", "region"]),
    ("te",  TargetEncoder(target_type="binary", smooth="auto",
                          cv=StratifiedKFold(5, shuffle=True, random_state=0)), ["merchant_id", "postcode"]),
], remainder="passthrough")
linear = make_pipeline(pre, LogisticRegression(max_iter=2000))   # fit() -> cross-fitted TE on train

# GBDT with native categoricals (pandas 'category' dtype columns)
X = X.astype({c: "category" for c in ["channel", "region", "merchant_id"]})
hgb = HistGradientBoostingClassifier(categorical_features="from_dtype")   # cardinality must be < max_bins (255)
# LightGBM: lgb.LGBMClassifier(cat_smooth=10, min_data_per_group=100); XGBoost: XGBClassifier(enable_categorical=True, tree_method="hist")
```
```sql
-- Smoothed target mean and WoE computed on TRAINING rows only (PostgreSQL); join to train/valid/test afterwards.
-- NB: joining these onto the training rows themselves is NOT cross-fitted (leaks); prefer the Python TargetEncoder.
WITH train AS (SELECT region, churned::int AS y FROM customers WHERE split = 'train'),
prior AS (SELECT AVG(y) AS mu FROM train),
by_cat AS (SELECT region, COUNT(*) AS n, AVG(y) AS m,
                  SUM(y) AS ev, COUNT(*) - SUM(y) AS nonev FROM train GROUP BY region),
tot AS (SELECT SUM(ev) AS tev, SUM(nonev) AS tnon FROM by_cat)
SELECT b.region,
       (b.n * b.m + 20 * p.mu) / (b.n + 20)                                   AS te_smoothed_m20,
       LN(((b.nonev + 0.5) / (t.tnon + 0.5)) / ((b.ev + 0.5) / (t.tev + 0.5))) AS woe  -- +0.5 avoids log(0)
FROM by_cat b CROSS JOIN prior p CROSS JOIN tot t;

-- Time-safe expanding target mean (CatBoost-like "only the past"), strictly earlier timestamps only:
SELECT e.*,
       (COALESCE(SUM(y) OVER w, 0) + 20 * 0.05) / (COUNT(y) OVER w + 20) AS merchant_te_past  -- 0.05 = prior from earlier data
FROM events e
WINDOW w AS (PARTITION BY merchant_id ORDER BY event_ts
             RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW EXCLUDE GROUP);  -- EXCLUDE GROUP drops same-timestamp peers
-- If labels arrive with delay (e.g. churn known 30 days later), restrict the frame to rows whose label was known by event_ts.
```

### Gaps
- I could not read the full Micci-Barreca (2001) and Pargent et al. (2022) papers. Their findings are represented only by their titles and the scikit-learn citations.
- CatBoost-specific parameters (`has_time`, the `ctr`/`simple_ctr` settings and `one_hot_max_size` defaults) were not retrieved this session. Check them in the CatBoost parameter docs before relying on them.
- Standard IV rule-of-thumb thresholds (e.g. <0.02 useless … >0.5 suspicious, attributed to Siddiqi) were not verified from a primary source this session.
- The behaviour of `TargetEncoder` with `TimeSeriesSplit` is inferred from the docstring's "exactly once" rule. It was not tested.
- The `EXCLUDE GROUP` window frame clause is standard PostgreSQL (11+) to my knowledge, but it was not re-verified in the docs this session.

## Missing data: MCAR/MAR/MNAR, missing indicators, Simple vs KNN vs IterativeImputer (MICE), native GBDT handling, imputation leakage

### Takeaway
For *prediction* (not inference), the evidence-backed default is:
1. a simple imputer (median/most-frequent/constant) **plus a missing-indicator column**, or
2. no imputation at all with a GBDT that routes NaNs natively.

Sophisticated imputation (KNN, iterative/MICE) is expensive and quickly hits diminishing returns. It is mainly worth it when reconstructing the data itself is the goal. Every imputer is a fitted model: fit it on training folds only.

### Cited Findings
- `SimpleImputer` imputes a constant or a column statistic (mean, median, most frequent), handles alternative missing encodings via `missing_values`, supports sparse input, and has `keep_empty_features` to keep all-missing columns (filled with a constant, usually 0) — [scikit-learn imputation guide (1.9)](https://scikit-learn.org/stable/modules/impute.html) ([1.9.X source](https://github.com/scikit-learn/scikit-learn/blob/1.9.X/doc/modules/impute.rst))
- `IterativeImputer` is "still **experimental**" in 1.9 and requires `from sklearn.experimental import enable_iterative_imputer`. It was "inspired by the R MICE package… but differs from it by returning a single imputation instead of multiple imputations". It can produce multiple imputations by running repeatedly with different seeds and `sample_posterior=True`. "It is still an open problem as to how useful single vs. multiple imputation is in the context of prediction and classification". missForest is an instance of the same scheme with a random-forest regressor — [scikit-learn imputation guide (1.9)](https://scikit-learn.org/stable/modules/impute.html#iterative-imputer)
- `KNNImputer` uses `nan_euclidean_distances` and averages `n_neighbors` neighbours that have the feature (uniform or distance-weighted). The neighbours can differ per missing feature — [scikit-learn KNN imputation](https://scikit-learn.org/stable/modules/impute.html#nearest-neighbors-imputation)
- `MissingIndicator` produces binary missingness columns. "When using imputation, preserving the information about which values had been missing can be informative." `SimpleImputer` and `IterativeImputer` have `add_indicator` (default False) — [scikit-learn marking imputed values](https://scikit-learn.org/stable/modules/impute.html#marking-imputed-values)
- **Development docs (scikit-learn `main`, unreleased as of 3 Dec 2026; flag as forthcoming):** "Avoid dropping rows with missing values; it risks creating bias". "Start simple: constant or mean / most-frequent imputation… is a strong and cheap baseline, and more elaborate imputation often brings only marginal gains in predictive performance". "Flag missing entries: adding a missingness indicator… tends to help prediction, even when values are missing completely at random". "Prefer expressive models… some handle missing values natively". "Invest heavily in imputation quality mainly when reconstructing the data itself, not prediction, is the objective". Dropping rows biases results "unless values are missing completely at random", and unobserved *outcomes* are a censoring problem for survival methods. For `IterativeImputer`: "prefer a small, fixed `max_iter` (i.e. `max_iter=10`) together with a missingness indicator and an expressive downstream model over investing in convergence" — [scikit-learn main-branch impute.rst](https://github.com/scikit-learn/scikit-learn/blob/main/doc/modules/impute.rst)
- **HistGradientBoosting native NaN handling:** "During training, the tree grower learns at each split point whether samples with missing values should go to the left or right child, based on the potential gain". When missingness is predictive, splits can be on missing versus not missing. If no NaNs were seen in training for a feature, NaNs at prediction go to the child with the most samples — [scikit-learn HGB missing values](https://scikit-learn.org/stable/modules/ensemble.html#missing-values-support)
- **LightGBM:** missing-value handling is on by default (`use_missing=false` disables it). NaN is the missing marker by default. `zero_as_missing=true` treats zeros (including sparse unrecorded values) as missing — [LightGBM Advanced Topics](https://lightgbm.readthedocs.io/en/latest/Advanced-Topics.html#missing-value-handle)
- **Leakage principle:** transforms (imputers included) "are only learnt from the training data"; use `Pipeline` — [scikit-learn common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)
- The reference text for the missing-data taxonomy is Little & Rubin, *Statistical Analysis with Missing Data* (Wiley), and for MICE, van Buuren & Groothuis-Oudshoorn (2011), J. Stat. Software 45 — [both cited in the scikit-learn imputation guide](https://scikit-learn.org/stable/modules/impute.html#multiple-vs-single-imputation); [mice paper](https://www.jstatsoft.org/article/view/v045i03)

### Inferences

#### Intuition: MCAR / MAR / MNAR (standard Rubin taxonomy, stated from first principles)
- **MCAR** (missing completely at random): missingness is a coin flip unrelated to anything — for example a sensor dropping packets at random. Dropping rows loses power but not validity. Mean imputation shrinks variance but is unbiased for the mean.
- **MAR** (missing at random *given observed data*): for example, older customers skip the "income" question, and age is recorded. Multivariate imputation (KNN, iterative) can exploit age to fill income plausibly.
- **MNAR** (missing *because of* the unobserved value): for example, high earners refuse to state income, or a lab test is not ordered because the doctor thinks the patient is healthy. No imputer can recover the value from observed data. But the *fact of missingness* is itself predictive. This is why the missing-indicator column (or a GBDT's learnt NaN branch) often beats clever imputation in prediction tasks.
- Practical consequence: in prediction you rarely need to decide which mechanism holds. Give the model the indicator, and let it learn whether "missing" means something.

#### Choosing an approach
| Model family | Recommended handling |
|---|---|
| HistGradientBoosting / LightGBM / XGBoost / CatBoost | Leave NaN in; optionally add explicit indicators for MNAR-suspect fields; do *not* impute with a sentinel such as −999 unless you have to (trees can cope, but it pollutes ratios) |
| Linear / GLM / NN | Median (numeric) or constant "missing" level (categorical) + `add_indicator=True`; then scale |
| k-NN / SVM | Simple imputation + indicator; KNNImputer only after scaling (distance-based) |
| Inference or "reconstruct the data" tasks | IterativeImputer with `sample_posterior=True`, multiple seeds (multiple imputation), pooled estimates |

#### How imputation leaks
- Computing the median or mean on the full table (train+test) before splitting leaks test distribution information.
- Fitting KNN/Iterative imputers on all rows lets test rows' *feature* values shape training imputations (and, in transductive setups, vice versa).
- Including the **target** as a predictor inside an imputer fitted on all data leaks labels into features.
- For time series, imputing with a centred rolling mean or backward fill uses future values; use forward fill or past-only statistics.
- `IterativeImputer` inside a `Pipeline` is refitted per CV fold automatically. The same imputer run in SQL or pandas beforehand is not.

#### Minimal code
```python
from sklearn.experimental import enable_iterative_imputer   # still required in 1.9
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

num = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
cat = make_pipeline(SimpleImputer(strategy="constant", fill_value="__missing__"),
                    OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20))
pre = ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)])

knn_alt  = make_pipeline(StandardScaler(), KNNImputer(n_neighbors=10, add_indicator=True))
mice_alt = IterativeImputer(max_iter=10, sample_posterior=True, random_state=0, add_indicator=True)
```
```sql
-- Row-wise and safe anywhere: missingness flags and domain-constant fills
SELECT customer_id,
       (income IS NULL)::int              AS income_missing,
       (last_login_ts IS NULL)::int       AS never_logged_in,
       COALESCE(n_complaints, 0)          AS n_complaints   -- only when NULL truly means "zero events"
FROM customers;
```

### Gaps
- The academic benchmarks behind the dev-doc advice (the reference "[3]" in main-branch impute.rst — likely the work of Josse, Le Morvan, Perez-Lebel and colleagues on supervised learning with missing values) were not opened. The exact reference was not confirmed.
- No primary source was fetched this session for formal MCAR/MAR/MNAR definitions. The section above gives the standard intuition only.
- XGBoost's and CatBoost's exact default missing-value policies (e.g. CatBoost `nan_mode`) were not retrieved this session.

## Outliers: detection (IQR, robust z-score, Isolation Forest) and treatment

### Takeaway
First decide whether an outlier is an *error* (fix or set to NaN), a *rare but real* value (keep it, and limit its leverage for linear and NN models with log, robust scaling, winsorising or quantile transforms), or *the signal itself* (fraud, large claims — never clip; possibly add an anomaly-score feature). Tree ensembles are largely insensitive to extreme *feature* values, but squared-error losses remain sensitive to extreme *targets*. All thresholds — IQR fences, MAD, clip quantiles, Isolation Forest — are fitted on training data.

### Cited Findings
- `RobustScaler` centres on the median and scales by the IQR (25th–75th percentiles by default) because "outliers can often influence the sample mean / variance in a negative way" — [RobustScaler source (1.9.X)](https://github.com/scikit-learn/scikit-learn/blob/1.9.X/sklearn/preprocessing/_data.py)
- `QuantileTransformer` "reduces the impact of (marginal) outliers: this is therefore a robust preprocessing scheme" — [QuantileTransformer source (1.9.X)](https://github.com/scikit-learn/scikit-learn/blob/1.9.X/sklearn/preprocessing/_data.py)
- `IsolationForest` "'isolates' observations by randomly selecting a feature and then randomly selecting a split value between the maximum and minimum values". "Random partitioning produces noticeably shorter paths for anomalies". The average path length over the forest is the normality score. It is an ensemble of `ExtraTreeRegressor` with max depth ⌈log₂ n⌉, following the original paper, and supports `warm_start` — [scikit-learn outlier detection](https://scikit-learn.org/stable/modules/outlier_detection.html#isolation-forest) ([1.9.X source](https://github.com/scikit-learn/scikit-learn/blob/1.9.X/doc/modules/outlier_detection.rst))
- scikit-learn distinguishes **outlier detection** (the training data contains outliers, and estimators fit the dense regions while ignoring deviants) from **novelty detection** (clean training data; flag *new* observations) — [scikit-learn novelty and outlier detection](https://scikit-learn.org/stable/modules/outlier_detection.html)
- feature-engine ships `Winsoriser`, `ArbitraryOutlierCapper` and `OutlierTrimmer` (names as listed in the README; check the exact class spelling in the API) — [feature-engine README](https://github.com/feature-engine/feature_engine)
- PostgreSQL provides `percentile_cont(fraction) WITHIN GROUP (ORDER BY …)` (interpolating) and `percentile_disc` (first value whose position ≥ fraction), including array forms for several fractions at once — [PostgreSQL aggregate functions](https://www.postgresql.org/docs/current/functions-aggregate.html) ([source](https://github.com/postgres/postgres/blob/master/doc/src/sgml/func/func-aggregate.sgml))

### Inferences

#### Detection rules (standard formulas; not re-verified against a primary source this session)
- **IQR / Tukey fences:** flag x < Q1 − 1.5·IQR or x > Q3 + 1.5·IQR (3·IQR for "far out"). The rule is robust because quartiles ignore the tails, but on heavily skewed data it flags much of the right tail. Apply it on the log scale for skewed positives.
- **Robust z-score:** zᵢ = 0.6745·(xᵢ − median)/MAD, flagging |z| > 3.5 (the Iglewicz–Hoaglin convention). The ordinary z-score is self-defeating, because extreme values inflate the mean and standard deviation that are supposed to expose them (masking).
- **Isolation Forest (multivariate):** catches points that are odd in *combination* (e.g. a normal age with a normal income, but an implausible pair). Its `score_samples` output can itself be a feature for a downstream model. Fit it on training data only; it is unsupervised, so it does not leak the target.

#### Treatment menu
1. Correct or NaN-out impossible values (domain rules, e.g. age < 0 or > 120; these are deterministic, so safe in SQL).
2. Transform: log or Yeo-Johnson (shrinks the tail, keeps order).
3. Robust scale (RobustScaler).
4. Winsorise at training quantiles (e.g. 1%/99%). Add a `was_capped` flag if capping might itself be informative.
5. Quantile-transform (strongest; clamps unseen extremes).
6. Drop rows. Only do this for clear errors and only in *training*; never drop test or production rows, because the model must score them.
7. Use robust losses for target outliers (Huber/absolute error) instead of deleting rows.

#### Model-family sensitivity
Linear/OLS, NNs and k-NN are highly sensitive to extreme feature values. Trees are insensitive to feature extremes, which just fall into the end bin. With squared-error loss, *all* models chase extreme targets.

```sql
-- Train-only clip limits in PostgreSQL, applied to every split (safe: statistics from train only)
WITH lim AS (
  SELECT percentile_cont(ARRAY[0.01, 0.99]) WITHIN GROUP (ORDER BY spend_90d) AS q
  FROM customers WHERE split = 'train')
SELECT c.customer_id,
       LEAST(GREATEST(c.spend_90d, lim.q[1]), lim.q[2])                   AS spend_90d_wins,
       (c.spend_90d < lim.q[1] OR c.spend_90d > lim.q[2])::int             AS spend_90d_capped
FROM customers c CROSS JOIN lim;
```
```python
from sklearn.ensemble import IsolationForest
iso = IsolationForest(n_estimators=300, contamination="auto", random_state=0).fit(X_train_num)
X_train["iso_score"] = iso.score_samples(X_train_num)   # lower = more anomalous
X_test["iso_score"]  = iso.score_samples(X_test_num)
# For a model trained on iso_score, compute the training-row scores out-of-fold if you want to avoid
# optimistic in-sample anomaly scores (here leakage is mild: the forest never sees y).
```

### Gaps
- The original references for Tukey's fences, Iglewicz & Hoaglin's 3.5 robust-z cut-off and Liu et al.'s Isolation Forest paper were not fetched this session. The formulas above are standard but unverified here.
- I found no comparative evidence this session on whether winsorising improves GBDT performance. My reasoning suggests it rarely matters for trees.

## Task-specific interactions: class imbalance (weights, resampling/SMOTE debate, threshold tuning, calibration) and regression target transforms (log target, TransformedTargetRegressor, retransformation bias)

### Takeaway
**Imbalance.** Treat classification as two separate problems: estimate well-calibrated probabilities, then pick a decision threshold from the costs. Modern evidence says resampling (random over/under-sampling, SMOTE) does not improve discrimination (AUC) for strong learners and damages calibration. Prefer an unweighted, well-regularised model, then `TunedThresholdClassifierCV` (scikit-learn ≥1.5) or a cost-based threshold, with calibration checked or fixed via `CalibratedClassifierCV`. Feature engineering interacts with imbalance through target-based encoders (few positives ⇒ noisy category rates ⇒ more smoothing, stratified folds) and through SMOTE's distance computations (scaling, categorical columns).

**Regression.** A log/power target transform makes errors multiplicative and tames skewed targets. But back-transforming predictions estimates the conditional *median/geometric mean*, not the mean (retransformation bias). Correct with Duan's smearing factor, or model the mean directly with a log-link loss.

### Cited Findings

#### Threshold tuning and calibration (scikit-learn)
- "Classification is best divided into two parts: the statistical problem of learning a model to predict, ideally, class probabilities; the decision problem to take concrete action based on those probability predictions." The default 0.5 cut-off is "most certainly not ideal for most use cases". `TunedThresholdClassifierCV` tunes the threshold via internal cross-validation to maximise a chosen metric — [scikit-learn threshold tuning](https://scikit-learn.org/stable/modules/classification_threshold.html)
- `TunedThresholdClassifierCV` was added in scikit-learn **1.5** — [_classification_threshold.py (1.9.X)](https://github.com/scikit-learn/scikit-learn/blob/1.9.X/sklearn/model_selection/_classification_threshold.py)
- `CalibratedClassifierCV` methods are `"sigmoid"` (Platt), `"isotonic"` and `"temperature"`, the last **added in 1.8**. Temperature scaling "naturally supports multiclass". The sigmoid method assumes the per-class outputs are normally distributed with equal variance, which "can be a problem for highly imbalanced classification problems, where outputs do not have equal variance". Sigmoid "is most effective for small sample sizes"; isotonic is more general (monotone, non-parametric) — [scikit-learn calibration guide](https://scikit-learn.org/stable/modules/calibration.html); [calibration.py (1.9.X)](https://github.com/scikit-learn/scikit-learn/blob/1.9.X/sklearn/calibration.py)

#### The resampling and SMOTE debate
- van den Goorbergh, van Smeden, Timmerman & Van Calster (JAMIA 2022) tested random undersampling, random oversampling and SMOTE with standard and ridge logistic regression. The corrections did **not** raise AUROC, and caused "strong overestimation of the probability to belong to the minority class" (poor calibration). Conclusion: "outcome imbalance is not a problem in itself, imbalance correction may even worsen model performance" — [PMC9382395](https://pmc.ncbi.nlm.nih.gov/articles/PMC9382395); [arXiv:2202.09101](https://arxiv.org/abs/2202.09101)
- A follow-up simulation across machine-learning methods (Carriero et al., reported as 2025) found models without imbalance correction "consistently had equal or better calibration". The miscalibration from correction was risk over-estimation and was not always fixable by re-calibration — [UMC Utrecht record](https://researchinformation.umcutrecht.nl/en/publications/the-harms-of-class-imbalance-corrections-for-machine-learning-bas/); [arXiv:2404.19494](https://arxiv.org/abs/2404.19494) (summary via search results; full text not read)
- Elor & Averbuch-Elor, "To SMOTE, or not to SMOTE?" (2022, 73 datasets): balancing helps weak classifiers but "does not improve prediction performance for the strong ones". The best results came from strong classifiers without balancing. For strong classifiers, threshold tuning performed about as well as balancing and is recommended for simplicity. When balancing is used, random oversampling was about as effective as SMOTE variants — [arXiv:2201.08528](https://arxiv.org/abs/2201.08528)
- imbalanced-learn (0.14.2): `RandomOverSampler` duplicates minority samples and can handle heterogeneous data (e.g. strings). SMOTE (Chawla 2002) interpolates between minority neighbours. For mixed numeric and categorical data, only `RandomOverSampler` and `SMOTENC` (categoricals declared via indices, names, mask or pandas `CategoricalDtype`) handle categoricals properly. `SMOTEN` is for purely categorical data — [imbalanced-learn over-sampling guide](https://imbalanced-learn.org/stable/over_sampling.html) ([source](https://github.com/scikit-learn-contrib/imbalanced-learn/blob/master/doc/over_sampling.rst))
- `TargetEncoder` uses `StratifiedKFold` for binary and multiclass targets when `cv` is an integer, which keeps the rare class represented in every fold — [TargetEncoder source](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/preprocessing/_target_encoder.py)

#### Regression target transforms
- `TransformedTargetRegressor` "transforms the targets `y` before fitting a regression model. The predictions are mapped back to the original space via an inverse transform". It takes `regressor` plus either a `transformer` (e.g. `QuantileTransformer(output_distribution='normal')`) or `func`/`inverse_func` — [scikit-learn compose: transforming target in regression](https://scikit-learn.org/stable/modules/compose.html#transforming-target-in-regression)
- Duan (1983, JASA 78(383):605–610) introduced the non-parametric **smearing estimator**. For a log model, E[y|x] ≈ exp(x̂β) · (1/n)·Σ exp(eᵢ), consistent under homoscedastic (not necessarily normal) errors. The parametric alternative exp(σ²/2) is biased when errors are not normal. Heteroscedasticity breaks the simple smearing factor — [Wikipedia: Smearing retransformation](https://en.wikipedia.org/wiki/Smearing_retransformation); [Dave Giles blog](https://davegiles.blogspot.com/2014/12/s.html) (secondary sources; the original paper was not retrieved)

### Inferences

#### Imbalance, from first principles
- A model minimising log-loss on the *true* class mix already learns P(y=1|x) correctly. Rare positives make the estimate *noisier*, not biased. Resampling to 50:50 changes the prior the model learns, so every probability is inflated (the over-estimation found by van den Goorbergh et al.). Probabilities can be mapped back (prior correction), but then nothing was gained over simply moving the threshold.
- Class weights are mathematically similar to resampling (they reweight the loss), so they also distort calibration. They are fine if you only need a ranking or a tuned threshold. Re-calibrate (or prefer an unweighted model) if you need probabilities for pricing, expected-cost decisions or reporting.
- The decision threshold should come from costs. If a false negative costs C_FN and a false positive costs C_FP, then with calibrated probabilities the optimal rule is to predict positive when p > C_FP/(C_FP + C_FN). With a cost matrix, `TunedThresholdClassifierCV` with a custom scorer finds this empirically.
- Recommended order: (1) a strong learner (GBDT) on raw class balance; (2) evaluate with PR-AUC/log-loss/Brier plus a calibration curve; (3) calibrate if needed (isotonic with plenty of data, sigmoid with little, temperature for multiclass); (4) tune the threshold on validation or CV. Use resampling only for weak learners or when compute forces undersampling (then correct the probabilities).

#### How feature engineering interacts with imbalance
- **Target encoding with rare positives:** a category with 40 rows and 0 positives gets encoding ≈0 unsmoothed, which looks informative but is noise. Use `smooth="auto"` (empirical Bayes shrinks noisy categories more), keep stratified folds, and consider rare-label grouping first.
- **SMOTE needs meaningful distances:** scale numeric features first. Never SMOTE one-hot columns (it creates fractional "0.37 of a region"); use `SMOTENC`. Resample *after* encoding and imputation are fitted, inside each training fold only (imblearn `Pipeline`); never resample validation or test data.
- If you oversample *before* fitting a target encoder, duplicated positives inflate category rates and the global prior. Encode first on the original data.
- Missing indicators and outlier flags are often disproportionately informative for the rare class (fraud, default), so do not clip or impute away their signal.

#### Regression target transforms, from first principles
- Use a log target when errors scale with the level (a £10 miss on a £20 item is as bad as a £1,000 miss on a £2,000 item), when the target is right-skewed and strictly positive, or when the evaluation metric is RMSLE or MAPE-like.
- By Jensen's inequality, exp(E[log y]) ≤ E[y]. The naive back-transform predicts something close to the conditional *median* (for symmetric log-errors), so totals are under-forecast. That is serious in demand forecasting and finance, where sums matter. Fixes: (a) Duan smearing, computed from *out-of-fold* residuals; (b) skip the transform and fit a log-link loss on the original scale (Poisson/Gamma/Tweedie objectives in HGB, LightGBM, XGBoost and CatBoost), which estimates the mean directly — check the exact loss names in each API; (c) if the business metric is MAE or quantile-based, the median-like back-transform may be exactly what you want.
- `QuantileTransformer` as the target transformer clamps predictions to the training range of y, which is poor for growing series in forecasting.
- Time series: fit the transform's parameters (λ, scale) on the training window only. For multiplicative seasonality, a log or Box-Cox target often turns it into additive structure that linear and GBDT models capture more easily.

#### Minimal code
```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import TunedThresholdClassifierCV, cross_val_predict
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import make_scorer

def expected_profit(y_true, y_pred, c_fp=1.0, c_fn=10.0):
    fp = ((y_pred == 1) & (y_true == 0)).sum(); fn = ((y_pred == 0) & (y_true == 1)).sum()
    return -(c_fp * fp + c_fn * fn)

base  = HistGradientBoostingClassifier(categorical_features="from_dtype")      # no resampling, no class_weight
calib = CalibratedClassifierCV(base, method="isotonic", cv=5)                    # "sigmoid" for small n; "temperature" (>=1.8) for multiclass
tuned = TunedThresholdClassifierCV(calib, scoring=make_scorer(expected_profit), cv=5).fit(X_train, y_train)
print(tuned.best_threshold_)

# imbalanced-learn, only if you must resample (weak learner / compute limits): samplers act only inside fit
# from imblearn.pipeline import Pipeline; from imblearn.over_sampling import SMOTENC
# Pipeline([("pre", pre), ("smote", SMOTENC(categorical_features=cat_idx, random_state=0)), ("clf", LogisticRegression())])
```
```python
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge

ttr = TransformedTargetRegressor(regressor=Ridge(alpha=1.0), func=np.log, inverse_func=np.exp).fit(X_tr, y_tr)
# Duan smearing from out-of-fold log-residuals (y > 0):
z_oof  = cross_val_predict(Ridge(alpha=1.0), X_tr, np.log(y_tr), cv=5)
smear  = np.mean(np.exp(np.log(y_tr) - z_oof))          # typically > 1
y_mean = ttr.predict(X_te) * smear                       # estimate of E[y|x] rather than the median
```

### Gaps
- I did not retrieve imbalanced-learn's own guidance on calibration after resampling, or its current position on SMOTE. Only the over-sampling user guide was read.
- The Carriero et al. follow-up study was seen only via a search summary. The publication venue and year should be confirmed.
- The exact names and versions of log-link losses (e.g. HGB `loss="gamma"`) were not verified this session.
- Kaggle grandmaster write-ups on imbalance and feature engineering were not retrieved.

## What is safe to compute in PostgreSQL versus inside a fitted Python pipeline

### Takeaway
Split by one question: **does the transform need a statistic learnt from many rows?**
- **Safe in SQL anywhere:** row-wise deterministic transforms and backward-looking windows. Examples: log, ratios, differences, date parts, domain-rule clipping, `IS NULL` flags, joins, lags, and past-only rolling or expanding aggregates with correct time cut-offs.
- **Belongs in the fitted Python `Pipeline`:** anything that learns a statistic from the data. Examples: means/standard deviations, medians/IQR, quantiles, bin edges, λ, frequency tables, target means/WoE, imputer models, Isolation Forest. The pipeline refits these per CV fold and reuses them for test and production data.

You *can* compute train-only statistics in SQL (a `WHERE split='train'` CTE), but this cannot be cross-fitted per CV fold, so it gives optimistic CV scores for target-based features.

### Cited Findings
- Fitted transforms must be "only learnt from the training data", and `Pipeline` is recommended because it "makes it easier to chain transformations with estimators, and reduces the possibility of forgetting a transformation" and helps avoid "leaking the test data into the training data" — [scikit-learn common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)
- `TargetEncoder` requires cross-fitting (`fit_transform`) to avoid leakage. Per-fold encodings are temporary, and the full-data `encodings_` are stored for test data — [scikit-learn Target Encoder guide](https://scikit-learn.org/stable/modules/preprocessing.html#target-encoder)
- PostgreSQL `width_bucket(operand, low, high, count)` returns the bucket in an equal-width histogram (inclusive lower and exclusive upper bounds, 0 below `low`, count+1 at or above `high`). `width_bucket(operand, thresholds_array)` takes a sorted array of lower bounds, which is ideal for applying bin edges learnt elsewhere — [PostgreSQL mathematical functions](https://www.postgresql.org/docs/current/functions-math.html) ([source](https://github.com/postgres/postgres/blob/master/doc/src/sgml/func/func-math.sgml))
- `ntile(num_buckets)` is a window function "dividing the partition as equally as possible". `stddev_samp`, `percentile_cont` and `percentile_disc` are aggregates — [PostgreSQL window functions](https://www.postgresql.org/docs/current/functions-window.html); [PostgreSQL aggregate functions](https://www.postgresql.org/docs/current/functions-aggregate.html) (read from the PostgreSQL master-branch SGML; these functions are long-standing)
- XGBoost ≥3.1 (Python) and LightGBM store and re-align DataFrame category mappings between training and prediction, which reduces the need to hand-maintain integer codes in SQL — [XGBoost categorical tutorial](https://xgboost.readthedocs.io/en/stable/tutorials/categorical.html#auto-recoding-data-consistency); [LightGBM Advanced Topics](https://lightgbm.readthedocs.io/en/latest/Advanced-Topics.html#categorical-feature-support)

### Inferences

#### Classification of transforms
| Transform | PostgreSQL? | Why |
|---|---|---|
| `LN(x)`, `LN(1+x)`, `SQRT`, ratios, differences, `GREATEST/LEAST` with fixed domain constants, CASE rules, date parts, `IS NULL` flags | **Safe** | Row-wise; no fitted statistic |
| Joins and aggregates over a customer's own history *before the prediction timestamp* (counts, sums, recency, lags, `ROWS BETWEEN n PRECEDING AND 1 PRECEDING`) | **Safe if point-in-time correct** | Uses only information available at prediction time; watch label delay and same-timestamp ties |
| Equal-width or quantile bins, z-scores, robust scaling, clip limits, median imputation | **Only with a train-only CTE**; better in Python | Needs dataset statistics; SQL cannot refit per CV fold |
| Frequency encoding | Train-only CTE acceptable (no target) | Unsupervised, but counts must come from training rows |
| Target mean / WoE / IV | **Python (cross-fitted)**, or a SQL *past-only expanding* version for temporal data | Uses y; leaks without cross-fitting or temporal ordering |
| Box-Cox/Yeo-Johnson λ, QuantileTransformer, splines, KNN/Iterative imputers, Isolation Forest | **Python** | Fitted models; no natural SQL equivalent |
| `AVG(x) OVER ()`, `ntile(10) OVER ()`, `percentile_cont` over the whole table, `AVG(y) OVER (PARTITION BY cat)` | **Leaky — avoid** | Statistics include test rows and/or the row's own label |

#### Recommended architecture
1. Use PostgreSQL views or materialised tables for the *point-in-time entity table*: one row per prediction unit and cut-off time, with raw columns plus deterministic and backward-looking engineered columns.
2. Pull it into pandas or polars.
3. Do all fitted transforms in one scikit-learn `Pipeline`/`ColumnTransformer` that is cross-validated as a unit and serialised for production.
4. For time series, use time-ordered splits with SQL features computed relative to each row's own timestamp, never relative to "today".

```sql
-- Apply train-learnt bin edges (e.g. from optbinning/KBinsDiscretizer) inside SQL for scoring:
SELECT customer_id,
       width_bucket(income, ARRAY[0, 18000, 32000, 52000, 90000]::numeric[]) AS income_bin
FROM customers;

-- LEAKY pattern to avoid: global statistics computed over every row (train + test)
-- SELECT (x - AVG(x) OVER ()) / STDDEV_SAMP(x) OVER () AS x_z FROM t;
```

### Gaps
- I did not verify in the PostgreSQL docs whether ordered-set aggregates (`percentile_cont`) can be used as window functions. My understanding is that they cannot, so per-group rolling medians need other approaches, but this was not confirmed this session.
- No primary source was found that benchmarks SQL-side versus pipeline-side feature computation. The table above is reasoning from the leakage principle in the scikit-learn docs.
