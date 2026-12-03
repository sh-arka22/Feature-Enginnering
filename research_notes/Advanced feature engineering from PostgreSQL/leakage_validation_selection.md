# Leakage-safe feature-engineering pipelines, validation design, and feature selection and interpretation for tabular ML (PostgreSQL source, Python modelling)

Research note compiled 3 December 2026, in British English.

**How the sources were reached.** The research sandbox could only reach GitHub (`raw.githubusercontent.com`, parts of `api.github.com`) and PyPI. It could not reach scikit-learn.org, readthedocs.io, arxiv.org, cell.com, jstatsoft.org, the Princeton project page, ncbi/PMC or mlflow.org. As a result:
- scikit-learn user-guide text was read from the `1.9.X` release branch sources on GitHub (`doc/*.rst`, `examples/*.py`). Links below point to the rendered pages, which carry the same text.
- *Interpretable Machine Learning* (Molnar) was read from its GitHub manuscript (`manuscript/*.qmd`).
- The READMEs and source of shap, boruta_py, BorutaShap, MLflow, Evidently and skfolio were read from GitHub.
- Papers that could not be fetched (Kaufman et al.; Kapoor & Narayanan; Altmann et al.; Strobl et al.; Meinshausen & Bühlmann; Yurdakul) are cited from web-search summaries of their abstracts and secondary descriptions. This is flagged inline, and their full texts should be checked before quoting exact wording.

**Library versions current on PyPI (live JSON API, 3 Dec 2026):** scikit-learn 1.9.1 (10 Sep 2026; Python ≥3.11), shap 0.54.1 (16 Oct 2026; Python ≥3.12), mlflow 3.18.0 (3 Nov 2026), feature-engine 1.9.4 (27 Feb 2026), LightGBM 4.7.0 (18 Jul 2026), XGBoost 3.4.1 (15 Aug 2026), statsmodels 0.15.0 (27 Aug 2026), mlxtend 0.25.0 (6 Jun 2026), evidently 0.7.23 (11 Sep 2026), skfolio 1.15.10 (2 Dec 2026), optuna 5.1.0 (16 Nov 2026), sktime 1.3.0 (8 Nov 2026), pandera 0.36.0 (10 Nov 2026), MAPIE 1.6.0 (19 Oct 2026). **Stale packages, flag before use:** Boruta (boruta_py) 0.4.3 (13 Aug 2024); BorutaShap 1.0.17 (14 Dec 2023, no release for about three years); nannyml 0.13.1 (12 Jul 2025, Python <3.13 only); timeseriescv 0.2 (2018, abandoned). Sources: [PyPI scikit-learn](https://pypi.org/project/scikit-learn/), [PyPI shap](https://pypi.org/project/shap/), [PyPI mlflow](https://pypi.org/project/mlflow/), [PyPI feature-engine](https://pypi.org/project/feature-engine/), [PyPI Boruta](https://pypi.org/project/Boruta/), [PyPI BorutaShap](https://pypi.org/project/BorutaShap/), [PyPI evidently](https://pypi.org/project/evidently/), [PyPI skfolio](https://pypi.org/project/skfolio/), [PyPI nannyml](https://pypi.org/project/nannyml/).

**How the code was verified.**
- *Python:* every Python snippet below was executed end-to-end on 3 Dec 2026 with Python 3.13.18, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.2, SciPy 1.18.1, LightGBM 4.7.0, feature-engine 1.9.4, statsmodels 0.15.0, shap 0.54.1 and mlflow-skinny 3.18.0.
- *SQL:* every SQL snippet was executed on PostgreSQL 16.15 against the project's read-only Olist practice database (`olist` schema).
- *Results:* numbers quoted as "[local test]" are outputs of those runs, not external facts.
- *Gotchas:* four version-specific problems surfaced during testing and are recorded where they occur:
  - `OneHotEncoder` sparse output combined with pandas output;
  - `TargetEncoder` under metadata routing;
  - feature-engine's `ProbeFeatureSelection` with `HistGradientBoosting`;
  - MLflow's file store.

## 1. Types of leakage (target, train–test contamination, temporal, group, preprocessing), well-known real cases, and detection methods

### Takeaway
Leakage is any route by which information that will **not exist at prediction time** reaches model fitting or model selection. The symptom is always the same: a validation score that is better than production will ever deliver. It comes in two broad flavours:
- **Leaky inputs:** a feature that is a proxy for, or is recorded after, the target.
- **Leaky evaluation:** test rows that are not truly "unseen". This happens through shared preprocessing, duplicates, the same entity appearing on both sides, or the future appearing in training.

Detection rests on four habits: suspicion of "too good to be true" scores or importances; explicit timestamp audits of every feature against the prediction moment; adversarial validation; and sanity checks with a shuffled target. The cure is structural — learn–predict separation, point-in-time feature extraction and fitted pipelines — rather than vigilance alone.

### Cited Findings

#### Definitions and taxonomy
- scikit-learn: "Data leakage occurs when information that would not be available at prediction time is used when building the model. This results in overly optimistic performance estimates, for example from cross-validation, and thus poorer performance when the model is used on actually novel data, for example during production." Also: "**The general rule is to never call `fit` on the test data**". — [scikit-learn, Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) (text read from the [1.9.X source](https://github.com/scikit-learn/scikit-learn/blob/1.9.X/doc/common_pitfalls.rst))
- The same page warns that preprocessing leakage "is however relevant with almost all transformations in scikit-learn, including (but not limited to) `StandardScaler`, `SimpleImputer`, and `PCA`". Its tips: split first; never include test data in `fit`/`fit_transform`; and use a `Pipeline`, which "is ideal for use in cross-validation and hyper-parameter tuning functions". — [scikit-learn, Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html#how-to-avoid-data-leakage)
- The pitfalls page has a canonical demonstration. With 200 samples, 10,000 pure-noise features and a random binary target, running `SelectKBest(k=25)` on *all* data before splitting yields test accuracy **0.76**. Putting selection inside a pipeline yields **0.5** on the held-out split, and cross-validated accuracy of 0.43 ± 0.05. — [scikit-learn, Data leakage during pre-processing](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage-during-pre-processing). [local test] reproduced this exactly under 5-fold CV: leaky 0.76, honest 0.47.
- Kaufman, Rosset, Perlich (and Stitelman in the journal version), "Leakage in Data Mining: Formulation, Detection, and Avoidance", KDD 2011, pp. 556–563; *ACM TKDD* 6(4), December 2012.
  - They define leakage as the introduction of information about the target that should not be legitimately available to mine from.
  - They argue it can be avoided by "a simple specific approach to data management followed by what we call a learn-predict separation".
  - They present detection methods for when the modeller does not control data collection, plus a causal-graph view of leakage.
  - — [ACM DOI 10.1145/2382577.2382579](https://doi.org/10.1145/2382577.2382579); [dblp KDD 2011 record](https://dblp.uni-trier.de/rec/conf/kdd/KaufmanRP11.html); [author PDF copy (unreachable from sandbox; summary via search)](https://www.cs.umb.edu/~ding/history/470_670_fall_2011/papers/cs670_Tran_PreferredPaper_LeakingInDataMining.pdf)
- Kapoor & Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science", *Patterns* 4 (2023).
  - The published version reports that leakage was found in **17 fields, collectively affecting 294 papers**.
  - It introduces "a detailed taxonomy of eight types of leakage, ranging from textbook errors to open research problems".
  - It proposes **model info sheets** to test for each type.
  - — [Patterns article](https://www.cell.com/patterns/fulltext/S2666-3899(23)00159-9); [arXiv 2207.07048](https://arxiv.org/abs/2207.07048); [project page](https://reproducible.cs.princeton.edu/)
  - *Version caution:* preprint and project-page versions give different counts (e.g. 20 reviews/329 papers; later 41 papers/30 fields/648 papers). Use the *Patterns* figures. — [search summary of versions](https://ar5iv.labs.arxiv.org/html/2207.07048)
- Kapoor & Narayanan's three top-level categories are confirmed by secondary sources:
  - **L1** lack of clean separation of training and test data — for example preprocessing or feature selection fitted on all data, or duplicates that land in both partitions;
  - **L2** model uses features that are not legitimate, e.g. proxies for the outcome;
  - **L3** test set not drawn from the distribution of scientific interest, e.g. temporal leakage, and new-patient predictions evaluated on patients already in training.
  - — [arXiv 2207.07048](https://arxiv.org/pdf/2207.07048); [Towards Data Science summary](https://towardsdatascience.com/how-data-leakage-affects-model-performance-claims-841eb01276bb/); [DataEval leakage concepts](https://dataeval.readthedocs.io/en/latest/concepts/Leakage.html)
- **Civil-war prediction case study (Kapoor & Narayanan).** After the leakage errors were corrected, complex ML models "no longer perform substantively better than decades-old logistic regression models". — [Patterns article](https://www.cell.com/patterns/fulltext/S2666-3899(23)00159-9); [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/)

#### Well-known real cases
- **KDD Cup 2008 (breast-cancer detection from mammography candidates).** The IBM/Tel-Aviv winning team reported that **patient IDs were predictive of malignancy**: the ID range revealed the data source, and that tracked the outcome. They attributed the leakage to the "accidental creation of artificial dependencies while preparing the data for the competition". — [IBM research report RC24707](https://dominoweb.draco.res.ibm.com/reports/rc24707.pdf); [Rosset et al., "Medical data mining: insights from winning two competitions", DMKD 2010](https://researcher.ibm.com/publications/medical-data-mining-insights-from-winning-two-competitions) (the second competition was the INFORMS 2008 Data Mining Challenge, which the same team won)
- **Competition-specific leakage.** Kaufman et al. cite the INFORMS Data Mining Challenge and the **IJCNN 2011 Social Network Challenge** (and KDD Cup 2007) as affected by a second form of leakage, specific to competitions: external or side information that let entrants recover the answers. This is via a search summary of the paper — [ACM DOI](https://doi.org/10.1145/2382577.2382579). The IJCNN 2011 case is the well-known de-anonymisation win, recorded on the [Wikipedia leakage page](https://en.wikipedia.org/wiki/Leakage_(machine_learning)).

#### Detection methods
- **Adversarial validation.** Train a classifier to tell "train" rows (label 0) from "test/production" rows (label 1):
  - An AUC near 0.5 means the two sets are indistinguishable. AUC well above 0.5 signals a distribution discrepancy; AUC 1.0 means perfect separation.
  - The classifier's feature importances (or a per-feature AUC) locate the offending features.
  - Uber used the adversarial classifier's importances and propensity scores to detect concept drift.
  - A user-response-prediction paper trained one single-feature classifier per variable and dropped high-AUC features to close the local-CV-versus-leaderboard gap.
  - A credit-scoring study found that reweighting alone did not fix dataset shift, whereas selecting training data by adversarial-probability quantile worked better.
  - — [Uber, arXiv 2004.03045](https://arxiv.org/abs/2004.03045); [Lightweight boosting with adversarial validation, arXiv 2310.03778](https://arxiv.org/abs/2310.03778); [Managing dataset shift by adversarial validation for credit scoring, arXiv 2112.10078](https://arxiv.org/abs/2112.10078); [KDnuggets overview](https://www.kdnuggets.com/2020/02/adversarial-validation-overview.html)
- **Shuffled-target sanity check.** scikit-learn's `permutation_test_score` builds a null distribution by refitting with the target permuted. The p-value is the fraction of permutations whose CV score is ≥ the true score. Recommended settings are `n_permutations` > 100 and `cv` of 3–10 folds. — [scikit-learn cross-validation guide, Permutation test score](https://scikit-learn.org/stable/modules/cross_validation.html#permutation-test-score)
- **Train-versus-held-out importance check.** Features important on the training set but not on held-out data "might cause the model to overfit". — [scikit-learn permutation importance guide](https://scikit-learn.org/stable/modules/permutation_importance.html)

### Inferences

#### A working taxonomy for this course, mapped to the literature

| Learner's label | What it is | Kapoor & Narayanan | Typical PostgreSQL trap | Primary defence |
|---|---|---|---|---|
| **Target leakage** (illegitimate feature) | Feature is caused by, recorded after, or a proxy for the label | L2 | Status columns updated in place (`order_status='delivered'`, `is_churned`, `closed_reason`); columns filled in by downstream processes (review score, refund amount, collections notes); `updated_at`-stamped rows; SCD-type-1 dimension tables that hold only today's value | Timestamp audit against the prediction moment; domain review of every column; point-in-time joins |
| **Train–test contamination** | Same or near-identical information on both sides of the split | L1.4 (duplicates), L1.1 | Duplicate rows from fan-out joins; re-ingested batches; the same event in two tables | `DISTINCT`/key checks; cross-split duplicate query; dedupe *before* splitting |
| **Preprocessing leakage** | A fitted statistic (mean, quantile, encoding, selected-feature set, PCA basis, imputer) computed on data that includes test rows | L1.2, L1.3 | `AVG(x) OVER ()` or `PERCENT_RANK()` over the whole table in a feature view; target means by category computed in SQL over all rows | Compute fitted statistics inside a scikit-learn `Pipeline` that is refitted per fold; keep SQL to *row-wise or strictly past-only* derivations |
| **Temporal leakage** | Training uses information from after the test period, or features use information from after the row's own cutoff | L3.1 | Window frames with `UNBOUNDED FOLLOWING`, `LEAD()`, `last_value()` with the default frame; aggregates without a `< cutoff` predicate; random K-fold on time-ordered data | Point-in-time feature SQL (`WHERE event_ts < cutoff_ts`); time-ordered CV with gap, purge and embargo |
| **Group leakage** | Rows from the same entity (customer, patient, device, store) on both sides, so the model memorises the entity | L3.2 | Many rows per `customer_id`, split at random | `GroupKFold`/`StratifiedGroupKFold` by entity, *if* deployment predicts for new entities |
| *(Sampling bias)* | Test set not representative of where the model will be used | L3.3 | Training only on customers who reached a later funnel stage | Define the population at the prediction moment in SQL |

*Caveat on the sub-labels.* The three top-level categories and the count of "eight types" are confirmed above. The sub-labels L1.1 no test set, L1.2 preprocessing on train+test, L1.3 feature selection on train+test, L1.4 duplicates, L2 illegitimate features, L3.1 temporal leakage, L3.2 non-independence and L3.3 sampling bias are as I recall them from the paper. They are consistent with the snippets retrieved, but the full text could not be fetched, so verify them against [arXiv 2207.07048](https://arxiv.org/abs/2207.07048) before quoting.

#### Why leakage inflates scores (first principles)
A supervised model estimates E[y | x] from rows (x, y). Validation estimates the *deployment* risk only if the validation rows are drawn the same way deployment rows will be: same information set, same entities (or new ones), same time ordering. Leakage breaks this in one of two ways:
- **x carries information about y that will not exist at prediction time.** The model learns a shortcut, and validation rewards it because the shortcut is present there too.
- **Validation rows are correlated with training rows** through shared preprocessing, duplicates, entities or time. The validation error then measures interpolation, not generalisation.

Higher-capacity models exploit shortcuts more efficiently, which is why leakage often appears as "the complex model wins by a lot". The civil-war case is the canonical example.

#### Olist practice-database illustrations (target: late delivery, prediction at purchase time) [local test]
- **Timing audit** (query A below).
  - `order_delivered_carrier_date` is after purchase in 99.8% of rows (median 2.2 days later).
  - `order_delivered_customer_date` is after purchase in 100% (median 10.2 days).
  - `review_creation_date` is after purchase in 99.9% (median 10.7 days).
  - None of the three can be features for a purchase-time model.
  - `order_approved_at` is a median of about 20 minutes after purchase. It is legitimate only if the prediction is made at approval rather than at purchase. The *prediction moment* is a design decision, not a property of the data.
- **"Too good to be true"** (query B). The late-delivery rate is 37.8% at `review_score = 1` versus 3.0% at `review_score = 5`. The review is written *because* the parcel was late. It is a consequence of the target, so a model given it would look excellent offline and be impossible to deploy.
- **Group overlap** (query C). Splitting at 1 April 2018, only 2.07% of test-period orders (680 of 32,803) come from a `customer_unique_id` already seen in training. Group leakage is minor here because Olist has few repeat buyers. On subscription, banking or healthcare data with dozens of rows per entity it is usually severe.
- **Cross-split duplicates** (query E). 1,807 test-period order items have an identical (product, seller, price, freight) vector in the training period. Whether that is *leakage* depends on the label. It is harmless for an order-level delivery label. It is contamination if the label is a property of the item, e.g. predicting a product's category.

#### Detection playbook (in the order to run it)
1. **Write down the prediction moment and the label window** for one row, in words, before writing SQL. Example: "at `order_purchase_timestamp`, predict whether delivery will exceed the estimate".
2. **Timestamp audit** every candidate feature column against that moment (query A). Any column populated after the moment is illegitimate unless you rebuild it point-in-time.
3. **Single-feature screen.** For each feature, compute a univariate AUC/R² or the target rate by value (query B). Investigate anything implausibly strong: a single raw feature with AUC > 0.9 on a hard problem, or one feature carrying most of the model's importance. Investigate before celebrating.
4. **Shuffled-target check** (`permutation_test_score`). A leak-free pipeline should give chance-level scores when y is shuffled. The scikit-learn demo shows that pre-split selection gives 0.76 accuracy on pure noise.
5. **Adversarial validation** between the training period and the most recent period, or the scoring population. This finds features whose distribution has moved, often because of logging changes, back-filled columns or ID schemes — exactly the KDD Cup 2008 pattern.
6. **Entity and duplicate audits** (queries C and E) before choosing a CV scheme.
7. **Post-fit:** compare permutation importance on training and validation data. Leaky ID-like features are typically huge on training data and collapse on a properly grouped or out-of-time validation set.

#### SQL: leakage audits (PostgreSQL 16, tested on the Olist twin)
```sql
-- A. Feature-target timing audit: which columns are only known AFTER the prediction moment?
WITH base AS (
  SELECT o.order_id, o.order_purchase_timestamp AS pred_ts,           -- the prediction moment
         o.order_approved_at, o.order_delivered_carrier_date, o.order_delivered_customer_date,
         r.review_creation_date
  FROM olist.orders o
  LEFT JOIN olist.order_reviews r USING (order_id)
)
SELECT col,
       count(*) FILTER (WHERE ts IS NOT NULL)                            AS n_non_null,
       round(avg((ts > pred_ts)::int) FILTER (WHERE ts IS NOT NULL), 3)  AS share_after_pred_ts,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY extract(epoch FROM ts - pred_ts) / 86400) AS median_days_after
FROM base
CROSS JOIN LATERAL (VALUES ('order_approved_at', order_approved_at),
                           ('order_delivered_carrier_date', order_delivered_carrier_date),
                           ('order_delivered_customer_date', order_delivered_customer_date),
                           ('review_creation_date', review_creation_date)) v(col, ts)
GROUP BY col ORDER BY median_days_after;

-- B. "Too good to be true" screen: target rate by value of a suspicious feature
WITH lab AS (
  SELECT order_id, (order_delivered_customer_date > order_estimated_delivery_date)::int AS is_late
  FROM olist.orders
  WHERE order_status = 'delivered' AND order_delivered_customer_date IS NOT NULL
)
SELECT r.review_score, count(*) AS n, round(avg(l.is_late), 3) AS late_rate
FROM lab l JOIN olist.order_reviews r USING (order_id)
GROUP BY r.review_score ORDER BY r.review_score;

-- C. Group-leakage audit: share of test-period rows whose entity already appears in training
WITH split AS (
  SELECT c.customer_unique_id,
         CASE WHEN o.order_purchase_timestamp < TIMESTAMP '2018-04-01' THEN 'train' ELSE 'test' END AS part
  FROM olist.orders o JOIN olist.customers c USING (customer_id)
)
SELECT count(*) FILTER (WHERE part = 'test') AS test_rows,
       count(*) FILTER (WHERE part = 'test' AND customer_unique_id IN
                        (SELECT customer_unique_id FROM split WHERE part = 'train')) AS test_rows_seen_in_train
FROM split;

-- E. Identical feature vectors straddling the split (contamination check)
WITH f AS (
  SELECT oi.product_id, oi.seller_id, oi.price, oi.freight_value,
         CASE WHEN o.order_purchase_timestamp < '2018-04-01' THEN 'train' ELSE 'test' END AS part
  FROM olist.order_items oi JOIN olist.orders o USING (order_id)
)
SELECT count(*) AS test_rows_with_identical_vector_in_train
FROM f t
WHERE t.part = 'test'
  AND EXISTS (SELECT 1 FROM f s WHERE s.part = 'train'
              AND (s.product_id, s.seller_id, s.price, s.freight_value)
                = (t.product_id, t.seller_id, t.price, t.freight_value));
```

#### Python: adversarial validation (tested)
```python
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score

def adversarial_auc(X_old: pd.DataFrame, X_new: pd.DataFrame, cols):
    adv = pd.concat([X_old[cols], X_new[cols]])
    is_new = np.r_[np.zeros(len(X_old)), np.ones(len(X_new))]
    p = cross_val_predict(HistGradientBoostingClassifier(), adv, is_new,   # native NaN handling
                          cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    overall = roc_auc_score(is_new, p)                                   # ~0.5 = indistinguishable
    per_feature = {c: max(a := roc_auc_score(is_new, adv[c].fillna(-1)), 1 - a) for c in cols}
    return overall, dict(sorted(per_feature.items(), key=lambda kv: -kv[1]))
```
[local test] Multiplying a log-normal(σ = 1) feature by 1.5 in the newest 20% of rows gave an overall AUC of only 0.53, and a per-feature AUC of 0.58 for that feature.

Two lessons follow:
- Adversarial AUC is a *sensitivity* tool. Modest AUCs (0.55–0.65) can already matter for a model that relies on the shifted feature.
- Always look at the per-feature ranking, not just the headline AUC.

*When it fails:* adversarial validation detects *distribution* differences, not *label-mechanism* leaks. A feature recorded after the target that is stable over time will sail through, so timestamp audits remain essential. Conversely, legitimate trends (inflation, growth) also light it up; that is drift, not leakage.

### Gaps
- The full texts of Kaufman et al. (2012) and Kapoor & Narayanan (2023) could not be fetched. The exact sub-category names in the eight-type taxonomy and the full list of Kaufman's case studies (including the details of the INFORMS and IJCNN examples) come from search summaries and should be verified.
- I found no reliable source giving a numerical threshold for "implausibly high" univariate AUC. The 0.9 heuristic above is a judgement call, not a cited standard.

## 2. scikit-learn Pipeline, ColumnTransformer, FunctionTransformer, make_column_selector, set_output, custom transformers, feature-engine; fitting preprocessing inside cross-validation; nested CV for tuning

### Takeaway
Treat **every fitted statistic as part of the model**. That covers imputation values, scaling parameters, encodings, clip limits, bin edges, selected-feature lists and PCA bases. Put them in one `Pipeline` (with a `ColumnTransformer` for per-column-type branches) and hand the whole object to the CV or search routine, so each fold refits them on its own training part. `set_output(transform="pandas")` keeps column names for inspection. A custom transformer only has to respect the fit/transform contract:
- learn state in `fit`;
- store it in attributes ending in `_`;
- never look at `y` or the data in `transform`;
- never do work in `__init__`.

When hyperparameters or feature choices are tuned, the score used to report performance must come from an **outer** loop the tuner never saw (nested CV). Otherwise the selection itself leaks.

### Cited Findings
- "Inconsistent preprocessing": if a transform is used in training "they also must be used on subsequent datasets, whether it's test data or data in a production system". The page's example shows MSE of 62.8 when the test set is not scaled, versus 0.90 when the same fitted scaler is applied. It recommends `Pipeline` because it "reduces the possibility of forgetting a transformation". — [scikit-learn, Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html#inconsistent-preprocessing)
- The pipeline "ensures that only the training data is used when performing `fit`", and it "can also be fed into a cross-validation function such as `cross_val_score`". — [scikit-learn, Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage-during-pre-processing)
- `ColumnTransformer` columns can be specified as a list, an integer array, a slice, a boolean mask, or with `make_column_selector`, which "is used to select columns based on data type or column name". — [scikit-learn compose guide](https://scikit-learn.org/stable/modules/compose.html) (source: [compose.rst 1.9.X](https://github.com/scikit-learn/scikit-learn/blob/1.9.X/doc/modules/compose.rst))
- **Caching.** `Pipeline(memory=...)` caches fitted transformers. "Enabling caching triggers a clone of the transformers before fitting", so the original instance passed in cannot be inspected afterwards. — [scikit-learn compose guide, caching](https://scikit-learn.org/stable/modules/compose.html#caching-transformers-avoid-repeated-computation)
- `TransformerMixin` provides `fit_transform` (delegating to `fit` and `transform`) and `set_output`. "If `get_feature_names_out` is defined, then `BaseEstimator` will automatically wrap `transform` and `fit_transform` to follow the `set_output` API." The docstring example declares `class MyTransformer(TransformerMixin, BaseEstimator)`, i.e. mixins on the left. — scikit-learn 1.9.1 `sklearn.base.TransformerMixin` docstring (installed package); [API page](https://scikit-learn.org/stable/modules/generated/sklearn.base.TransformerMixin.html)
- Signatures in 1.9.1 (installed package; [API reference](https://scikit-learn.org/stable/api/index.html)):
  - `FunctionTransformer(func=None, inverse_func=None, *, validate=False, accept_sparse=False, check_inverse=True, feature_names_out=None, kw_args=None, inv_kw_args=None)`
  - `make_column_selector(pattern=None, *, dtype_include=None, dtype_exclude=None)`
  - `ColumnTransformer(..., remainder='drop', ..., verbose_feature_names_out=True)`
  - `cross_validate(..., groups=None, ..., params=None, ...)` — metadata goes via `params`
- **TargetEncoder** (1.9.1):
  - `fit_transform` "uses a cross fitting scheme to prevent target leakage", and "`fit(X, y).transform(X)` does not equal `fit_transform(X, y)`".
  - `shuffle` and `random_state` are **deprecated in 1.9, to be removed in 1.11**: pass a CV splitter as `cv` instead.
  - New in 1.9: `groups` can be routed to a group splitter used for the internal cross-fitting, "only available if `enable_metadata_routing=True`".
  - — [TargetEncoder API](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html) (installed 1.9.1 docstring)
- **Nested CV.** "Choosing the parameters that maximize non-nested CV biases the model to the dataset, yielding an overly-optimistic score… Information may thus 'leak' into the model and overfit the data. The magnitude of this effect is primarily dependent on the size of the dataset and the stability of the model." Nested CV uses an inner loop (`GridSearchCV`) to select and an outer loop (`cross_val_score`) to estimate generalisation error. It cites Cawley & Talbot (2010), "On over-fitting in model selection and subsequent selection bias in performance evaluation", *JMLR* 11:2079–2107. — [scikit-learn example: nested versus non-nested CV](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html); [Cawley & Talbot 2010](http://jmlr.csail.mit.edu/papers/volume11/cawley10a/cawley10a.pdf)
- **feature-engine 1.9.4** offers pandas-in/pandas-out transformers with scikit-learn's API. These include imputers, encoders, discretisers, outlier cappers and many selectors (`DropConstantFeatures`, `DropDuplicateFeatures`, `DropCorrelatedFeatures`, `SmartCorrelatedSelection`, `SelectByShuffling`, `ProbeFeatureSelection`, `MRMR`, `DropHighPSIFeatures`, …). They are usable inside a `Pipeline`. — installed feature-engine 1.9.4 package; [feature-engine selection API](https://feature-engine.trainindata.com/en/latest/api_doc/selection/index.html); [GitHub](https://github.com/feature-engine/feature_engine)

### Inferences

#### The fit/transform contract from first principles
A transformer is a function T_θ(x) whose parameters θ are *estimated from data*. Estimating θ on data that includes the evaluation rows is like peeking at exam answers: the evaluation rows influenced θ, so the score is no longer an out-of-sample estimate. This holds even when y is never touched; a scaler mean is enough. The amount of leakage scales with how much θ depends on individual rows:
- small for a mean over 10⁶ rows;
- large for a target encoding of a rare category, a supervised selection over 10⁴ candidate features, or a k-NN imputer.

The `Pipeline` guarantees "θ estimated on the training fold only", and `clone` guarantees a fresh θ for every fold. Rules for custom transformers:
1. `__init__` only stores hyperparameters under the same names. `clone`/`get_params` rely on this, so put no validation or computation there.
2. `fit(X, y=None)` estimates θ and stores it in attributes with a trailing underscore (`self.lo_`), and returns `self`.
3. `transform(X)` uses θ only. It must work on a single new row at serving time, so it has no access to y, to other rows' statistics or to the test set.
4. Implement `get_feature_names_out` so that `set_output(transform="pandas")` and downstream inspection work.

*Stateless versus stateful.* Row-wise deterministic transforms are safe anywhere, in SQL or in a `FunctionTransformer`: `log1p`, ratios, date parts, string length, and past-only aggregates computed with a per-row cutoff. Anything that looks at *other rows* is stateful and belongs inside the pipeline: means, quantiles, category frequencies, target means, PCA, selection.

#### Where each kind of transform should live (PostgreSQL → Python)
- **SQL (feature view/table):**
  - joins and point-in-time aggregates over *each entity's own past* (`WHERE event_ts < cutoff_ts`);
  - row-wise arithmetic, ratios, date parts and flags;
  - casting and type cleaning.
  - These have no cross-row fitted state across the population, so they cannot leak test-set information, *provided* every aggregate is cut off at the row's own prediction moment.
- **Python `Pipeline`:** anything estimated across rows, namely imputation values, scaling, clipping limits, rare-category grouping, target/WoE encodings, binning edges, selection and dimensionality reduction.
- **Grey zone:** "population" features computed in SQL, e.g. the category's average price. If computed over all rows they leak test-period information. Either compute them as of each row's cutoff (expanding, past-only) or move them into the pipeline.

#### Minimal leakage-safe pipeline (tested on scikit-learn 1.9.1, pandas 3.1.2)
```python
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from sklearn.compose import ColumnTransformer, make_column_selector as selector
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer, TargetEncoder
from sklearn.linear_model import LogisticRegression

class WinsorClipper(TransformerMixin, BaseEstimator):        # mixins left, BaseEstimator right
    """Clip each column to quantiles learnt in fit - a fitted statistic, so it lives in the pipeline."""
    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower; self.upper = upper                 # store hyperparameters verbatim only
    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.lo_, self.hi_ = X.quantile(self.lower), X.quantile(self.upper)   # learnt state ends in "_"
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self
    def transform(self, X):
        check_is_fitted(self, ["lo_", "hi_"])
        return pd.DataFrame(X).clip(self.lo_, self.hi_, axis=1)
    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_

num_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="median", add_indicator=True)),
    ("clip",   WinsorClipper()),
    ("log",    FunctionTransformer(np.log1p, feature_names_out="one-to-one")),  # stateless
    ("scale",  StandardScaler()),
])
pre = ColumnTransformer([
    ("num",       num_pipe, selector(dtype_include="number", pattern="^(amount|n_orders)$")),
    ("low_card",  OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                                sparse_output=False), ["region"]),   # sparse_output=False needed for pandas output
    ("high_card", TargetEncoder(target_type="binary"), ["city"]),   # internal cross-fitting in fit_transform
], remainder="drop", verbose_feature_names_out=False)

model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))]).set_output(transform="pandas")
# model[:-1].fit_transform(X, y) returns a DataFrame with readable column names
```
*Gotcha found in testing.* With `set_output(transform="pandas")`, a default `OneHotEncoder` (sparse output) raises `ValueError: Pandas output does not support sparse data`. Set `sparse_output=False`, or drop pandas output for very wide one-hot matrices.

#### Nested CV with groups (tested; metadata routing required)
```python
import sklearn
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_validate

sklearn.set_config(enable_metadata_routing=True)      # needed so `groups` reaches BOTH loops
# scikit-learn 1.9.1: with routing ON, TargetEncoder() with an int cv raised KeyError: 'groups'.
# Giving it a group splitter fixes this AND makes its internal cross-fitting group-aware.
model_g = clone(model).set_params(pre__high_card=TargetEncoder(target_type="binary", cv=GroupKFold(5)))
inner = GridSearchCV(model_g, {"clf__C": [0.1, 1.0]}, cv=GroupKFold(3), scoring="roc_auc")
outer = cross_validate(inner, X, y, cv=GroupKFold(5), scoring="roc_auc",
                       params={"groups": customer_id})  # outer estimate the tuner never saw
sklearn.set_config(enable_metadata_routing=False)
print(outer["test_score"].mean(), outer["test_score"].std())
```
*Gotcha found in testing (scikit-learn 1.9.1).* With `enable_metadata_routing=True`, even a bare `TargetEncoder().fit_transform(X, y)` raised `KeyError: 'groups'`, both with the default integer `cv` and with an explicit `StratifiedKFold`. It worked when `cv=GroupKFold(...)` and `groups` were routed. Without routing, passing `groups=` to the *outer* `cross_validate` works, but then the inner `GridSearchCV` uses non-group folds. I did not find a bug report for this (see Gaps).

#### Why nested CV, intuitively
Selecting the best of *m* configurations by CV score selects partly on noise. The winner's CV score is the maximum of *m* noisy estimates and is biased upwards ("winner's curse"). The bias grows with *m*, with the variance of the CV estimate (small data, unstable models) and with how many feature-engineering variants you try. The outer loop measures the whole *procedure*: "tune, then fit". Use nested CV:
- to *report* performance when you have tuned on small or medium data;
- otherwise, keep a final out-of-time hold-out that no decision ever touched.

The model you ship is the inner search refitted on all the data. The outer loop exists only to estimate how well that procedure works.

#### Where feature-engine helps, and its pitfalls
- *Helps:* pandas-native selectors and transformers with readable names (`DropHighPSIFeatures`, `SmartCorrelatedSelection`, `ProbeFeatureSelection`) that slot into a `Pipeline`, so selection is refitted per fold.
- *Pitfall found in testing:* `ProbeFeatureSelection` (default `collective=True`) relies on `feature_importances_`/`coef_`. With `HistGradientBoostingClassifier`, which exposes neither, it failed with `ValueError: Length mismatch` (feature-engine 1.9.4, pandas 3.1.2). It worked with `RandomForestClassifier`.

### Gaps
- The `TargetEncoder` plus metadata-routing `KeyError` is my own observation on 1.9.1. GitHub issue search was unavailable from the sandbox, so I could not tell whether it is a known bug or fixed in `main`. Re-test on the next release.
- The current rendered feature-engine documentation (narrative guides) could not be reached; claims rely on the installed package's docstrings.

## 3. Cross-validation schemes (KFold, StratifiedKFold, GroupKFold, StratifiedGroupKFold, TimeSeriesSplit, purged/embargoed CV) and aligning validation with deployment

### Takeaway
Choose the splitter by answering one question: **"When this model is used, what will be new?"**
- New *rows* from the same stationary population: `KFold`/`StratifiedKFold`.
- New *entities* (customers, patients, stores): `GroupKFold`/`StratifiedGroupKFold`.
- The *future*: time-ordered splits (`TimeSeriesSplit` or a timestamp-based walk-forward). Add a **gap**, or **purging**, of at least the label horizon, and an **embargo** if features are autocorrelated.
- Often several at once (future *and* new entities).

Then hold out the most recent period as a final test that no decision touched.

### Cited Findings
- The i.i.d. assumption is that "all samples stem from the same generative process and that the generative process is assumed to have no memory of past generated samples"; KFold-type iterators assume it. — [scikit-learn cross-validation guide](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-i-i-d-data)
- **Grouped data.** "The i.i.d. assumption is broken if the underlying generative process yields groups of dependent samples… An example would be when there is medical data collected from multiple patients, with multiple samples taken from each patient." To measure generalisation to unseen groups, "all the samples in the validation fold [must] come from groups that are not represented at all in the paired training fold". `GroupKFold` "makes it possible to detect this kind of overfitting situations". — [scikit-learn cross-validation guide, grouped data](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)
- `GroupKFold(n_splits=5, *, shuffle=False, random_state=None)`: "Each group will appear exactly once in the test set across all folds". `shuffle` and `random_state` were **added in 1.6**. — [GroupKFold API](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html) (installed 1.9.1 docstring)
- `StratifiedGroupKFold` "combines both `StratifiedKFold` and `GroupKFold`… try to preserve the distribution of classes in each split while keeping each group within a single split", which is useful for unbalanced data where `GroupKFold` "might produce skewed splits". "With the current implementation full shuffle is not possible in most scenarios." — [scikit-learn cross-validation guide, StratifiedGroupKFold](https://scikit-learn.org/stable/modules/cross_validation.html#stratifiedgroupkfold)
- **Time series.** Classical CV "assume[s] the samples are independent and identically distributed, and would result in unreasonable correlation between training and testing instances (yielding poor estimates of generalization error) on time series data". Key properties of `TimeSeriesSplit`:
  - "successive training sets are supersets of those that come before them";
  - "it adds all surplus data to the first training partition";
  - it is meant for data "observed at fixed time intervals" so that "the folds… represent the same duration".
  - — [scikit-learn cross-validation guide, time series](https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split)
- `TimeSeriesSplit(n_splits=5, *, max_train_size=None, test_size=None, gap=0)`. `gap` is the "Number of samples to exclude from the end of each train set before the test set", and both `gap` and `test_size` were added in 0.24. — [TimeSeriesSplit API](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) (installed 1.9.1 docstring)
- **Purging and embargo** (skfolio 1.15.10 `CombinatorialPurgedCV`, after López de Prado, *Advances in Financial Machine Learning*, 2018):
  - "Purging consists of removing from the training set all observations whose labels overlapped in time with those labels included in the testing set."
  - "Embargoing consists of removing from the training set all observations that immediately follow an observation in the testing set, since financial features often incorporate series that exhibit serial correlation."
  - Combinatorial purged CV uses `k − p` training folds and `p > 1` test folds, so it "can recombine multiple testing paths".
  - — [skfolio `_combinatorial.py` source](https://github.com/skfolio/skfolio/blob/main/src/skfolio/model_selection/_combinatorial.py)
- **Randomness.** "Passing integers to CV splitters is usually the safest option and is preferable." For estimators, pass `RandomState` instances or `None` for robustness, but "for reproducible results across executions, remove any use of `random_state=None`". — [scikit-learn, Controlling randomness](https://scikit-learn.org/stable/common_pitfalls.html#controlling-randomness)

### Inferences

#### Decision table: deployment question → validation design

| Deployment reality | Problem type | Splitter | Notes |
|---|---|---|---|
| New rows, stationary, independent | Regression | `KFold(shuffle=True, random_state=int)` | Rare in business data; check for time and entities first |
| New rows, imbalanced classes | Classification | `StratifiedKFold(shuffle=True, random_state=int)` | Stratification reduces fold-to-fold variance of the class ratio, so metric variance falls |
| Score new customers/patients/devices | Either | `GroupKFold(groups=entity_id)` or `StratifiedGroupKFold` | If the *same* entities are rescored later (existing customers), plain or time-based splits may match deployment better. Group CV is then pessimistic |
| Predict next period for existing entities | Either | Walk-forward by **timestamp** with gap ≥ label horizon | Rows for many entities share timestamps, so split on time, not row position |
| Next period *and* new entities | Either | Walk-forward plus exclusion of test entities from training | Strictest; mirrors cold-start |
| Forecast h steps ahead from an origin | Forecasting | Rolling-origin/expanding window, `test_size` = h, `gap` = 0 for recursive one-step, or gap = lead time when there is a data-availability lag | Report the error *per horizon* |
| Labels span windows (e.g. "churn in next 90 days") | Either | Purge training rows whose label window overlaps the test block; embargo after the test block | Otherwise training labels "see" test-period outcomes |

#### Why each scheme works (first principles)
- **Stratification.** It does not remove bias. It reduces the *variance* of the CV estimate by stopping folds from having, by chance, 2% versus 8% positives, which would swing threshold-dependent metrics and calibration.
- **Groups.** Rows from the same entity share unobserved traits. A flexible model can memorise an "entity fingerprint", e.g. an ID-like feature, a rare combination of stable attributes, or historical aggregates. Random splits put the same fingerprint on both sides, so validation rewards memorisation. Group splits make the validation set contain only fingerprints the model has never seen, which is the right question *only* if deployment also scores unseen entities.
- **Time order.** Random K-fold on temporal data lets the model train on t+1 while validating on t. That leaks seasonality, trends, regime changes and, through rolling features, actual future values. Walk-forward simulates the real sequence: fit on the past, predict the next block, roll forward. Expanding windows use all history. Sliding windows (`max_train_size`) adapt faster to change but are noisier.
- **Gap/purge.** A label defined over (t, t+h] is *not known* until t+h. At deployment time T you can only train on rows whose labels have matured, i.e. t + h ≤ T. A training row at T − h/2 has a label that partly uses test-period outcomes. Purging removes such rows; scikit-learn's `gap` approximates this in row units.
- **Embargo.** Needed when training data also lie *after* the test block (combinatorial or K-fold-style time CV). Features at t+1 are correlated with targets at t through serial correlation, so dropping a buffer after the test block stops it leaking back. For pure walk-forward, where training is always before the test block, a gap before the test block is what you need.

#### Purged, embargoed walk-forward on timestamps (tested)
`TimeSeriesSplit` works on row *positions*. For panel data (many entities per day) or irregular timestamps, split on the timestamp itself:
```python
import numpy as np, pandas as pd

def purged_walk_forward(times, n_splits=4, test_span="30D", horizon="14D", embargo="7D"):
    """Expanding-window CV on timestamps. Train rows whose label window [t, t+horizon]
    reaches into (cutoff - embargo, ...) are purged; the test block is the next `test_span`."""
    times = pd.to_datetime(pd.Series(times)).reset_index(drop=True)
    end = times.max(); test_span, horizon, embargo = map(pd.Timedelta, (test_span, horizon, embargo))
    for k in range(n_splits, 0, -1):
        test_start = end - k * test_span
        test = np.where((times > test_start) & (times <= test_start + test_span))[0]
        train = np.where(times + horizon <= test_start - embargo)[0]   # label fully matured before cutoff
        yield train, test

# works anywhere scikit-learn accepts `cv=`: an iterable of (train, test) index arrays
# cross_validate(model, X, y, cv=list(purged_walk_forward(X["event_ts"])), scoring="roc_auc")
```
[local test] All four folds satisfied max(train time) + 21 days ≤ min(test time). The equivalent row-based version is `TimeSeriesSplit(n_splits=4, test_size=30, gap=7)`; in the test, its first fold trained on rows 0–172 and tested on rows 180–209, so the gap of 7 was respected.

#### Forecasting-specific rules
1. Build lags and rolling statistics so that the value at origin t uses data ≤ t only. In SQL, use window frames ending at `1 PRECEDING` for the target itself (see the relational/temporal note in this folder).
2. Validate with rolling origins and report error by horizon (h = 1…H). Direct multi-step models need the gap equal to any reporting delay. Recursive models must be evaluated recursively, with predictions fed back, not with true lags.
3. Folds should cover the same duration and include the seasonality you care about. scikit-learn notes `TimeSeriesSplit` assumes fixed intervals.
4. Anything fitted (scalers, target encoders, Box–Cox λ) is refitted per origin. This is again a `Pipeline` inside the splitter.

#### Group, time and stratification measured on the practice data [local test]
On a synthetic 3,000-row dataset with about 600 customers and no entity-specific signal, `StratifiedKFold`, `GroupKFold` and `StratifiedGroupKFold` gave AUC 0.728 ± 0.017, 0.732 ± 0.019 and 0.732 ± 0.019. As expected, grouping changes nothing when the model cannot memorise entities. The difference appears only when features carry entity fingerprints, so always compare grouped and ungrouped CV. **A large gap between them is itself a leakage or memorisation diagnostic.**

### Gaps
- I could not reach the sktime or skforecast documentation, so their splitter APIs (`ExpandingWindowSplitter`, `SlidingWindowSplitter`, backtesting helpers) are not verified here. Only the sktime 1.3.0 release (8 Nov 2026) was confirmed on PyPI.
- No maintained, scikit-learn-native purged K-fold splitter was verified apart from skfolio's `CombinatorialPurgedCV`, which is designed around financial return matrices. `timeseriescv` is abandoned (2018). The hand-rolled helper above is the safest general option.

## 4. Feature selection and interpretation (filter, wrapper, embedded, permutation importance, SHAP, null importance, VIF, stability selection)

### Takeaway
There are two different questions, and they need different tools.
- **"What should the model use?"** (*minimal-optimal* selection, for performance, cost and simplicity). Use cheap filters to remove junk, then embedded or wrapper methods *inside CV*, and confirm with ablation (section 5).
- **"What carries signal at all?"** (*all-relevant* selection, for understanding). Use permutation-based tests against a null: Boruta, null importance by target permutation, probe features. Use stability selection for robustness.

All importance measures are model-relative and fragile under **correlated features**. Permutation importance under-states correlated groups, L1 picks one arbitrarily, SHAP splits credit, and MDI favours high-cardinality features. So cluster correlated features, interpret them as groups, and never read importances from an overfit or unvalidated model. Every *selection* step is a fitted transform and must run inside the CV loop.

### Cited Findings

#### Filter methods
- "The methods based on F-test estimate the degree of linear dependency between two random variables. On the other hand, mutual information methods can capture any kind of statistical dependency, but being nonparametric, they require more samples for accurate estimation. Note that the χ²-test should only be applied to non-negative features, such as frequencies." Also: "Beware not to use a regression scoring function with a classification problem, you will get useless results." — [scikit-learn feature selection guide, univariate selection](https://scikit-learn.org/stable/modules/feature_selection.html#univariate-feature-selection)
- `VarianceThreshold(threshold=0.0)` and `mutual_info_classif(X, y, *, discrete_features='auto', n_neighbors=3, ...)` are the 1.9.1 signatures (installed package).

#### Wrapper methods
- Forward sequential feature selection "is a greedy procedure that iteratively finds the best new feature to add… that maximizes a cross-validated score"; backward selection works in reverse. Signature: `SequentialFeatureSelector(estimator, *, n_features_to_select='auto', tol=None, direction='forward', scoring=None, cv=5)`. Also `RFECV(estimator, *, step=1, min_features_to_select=1, cv=None, scoring=None, ..., importance_getter='auto')`. — [scikit-learn feature selection guide, sequential selection](https://scikit-learn.org/stable/modules/feature_selection.html#sequential-feature-selection); installed 1.9.1 signatures
- **Boruta** (Kursa & Rudnicki, *Journal of Statistical Software* 36(11), 2010):
  - It is an all-relevant wrapper around random forests.
  - It compares each attribute's importance with that of **shadow** attributes (permuted copies) and repeats until every attribute is confirmed or rejected, or a run limit is reached.
  - — [JSS article](https://www.jstatsoft.org/article/view/v036i11); [CRAN Boruta manual](https://cran.r-project.org/web/packages/Boruta/refman/Boruta.html)
- **BorutaPy** (scikit-learn-contrib):
  - "Boruta is an all relevant feature selection method, while most other are minimal optimal… it tries to find all features carrying information usable for prediction".
  - It uses Gini (impurity) importances instead of R's mean-decrease-accuracy, and recommends "pruned trees with a depth between 3-7".
  - It adds `perc` to use a percentile of shadow importances rather than the maximum (default 100 = maximum, as in R), and a two-step multiple-testing correction instead of a harsh one-step Bonferroni.
  - — [boruta_py README](https://github.com/scikit-learn-contrib/boruta_py)
- **BorutaShap:**
  - It replaces the importance with SHAP values, uses the maximum shadow importance as the threshold, and runs two-sided tests per feature. It offers `train_or_test` to compute importances out of sample and a "tentative rough fix" for undecided features.
  - The README notes that the TreeExplainer "scales linearly with the number of observations", hence its sampling option.
  - Last PyPI release is 1.0.17 (14 Dec 2023), so treat it as unmaintained.
  - — [Boruta-Shap README](https://github.com/Ekeany/Boruta-Shap); [PyPI BorutaShap](https://pypi.org/project/BorutaShap/)

#### Embedded methods and tree-importance bias
- L1-penalised linear models "have sparse solutions: many of their estimated coefficients are zero", and they can be used with `SelectFromModel` (`Lasso` for regression; `LogisticRegression`/`LinearSVC` for classification). — [scikit-learn feature selection guide, L1-based](https://scikit-learn.org/stable/modules/feature_selection.html#l1-based-feature-selection)
- Impurity-based (MDI) importance "can give high importance to features that may not be predictive on unseen data when the model is overfitting", and "is **strongly biased** and **favor[s] high cardinality features** (typically numerical features) over low cardinality features such as binary features or categorical variables with a small number of possible categories". Permutation importances "do not exhibit such a bias". — [scikit-learn permutation importance guide](https://scikit-learn.org/stable/modules/permutation_importance.html#relation-to-impurity-based-importance-in-trees)
- Strobl, Boulesteix, Zeileis & Hothorn, *BMC Bioinformatics* 8:25 (2007), "Bias in random forest variable importance measures":
  - Importances are unreliable when predictors differ in scale or number of categories, because of biased variable selection in the individual trees and the effects of bootstrap sampling with replacement.
  - In their simulation (a continuous predictor plus categoricals with 2, 4, 10 and 20 categories, none informative), Gini importance preferred the many-category and continuous variables.
  - They propose subsampling without replacement together with conditional-inference trees.
  - — [BMC Bioinformatics article](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-8-25)

#### Permutation importance and correlated features
- The algorithm: compute a reference score on data D; for each feature j and repeat k, permute column j and rescore; importance is the reference minus the permuted score. `permutation_importance(estimator, X, y, *, scoring=None, n_repeats=5, n_jobs=None, random_state=None, sample_weight=None, max_samples=1.0)`. Multiple scorers can be passed at once. — [scikit-learn permutation importance guide](https://scikit-learn.org/stable/modules/permutation_importance.html)
- "Features that are deemed of **low importance for a bad model** (low cross-validation score) could be **very important for a good model**… Permutation importance does not reflect the intrinsic predictive value of a feature by itself but **how important this feature is for a particular model**." — [scikit-learn permutation importance guide](https://scikit-learn.org/stable/modules/permutation_importance.html)
- "When two features are correlated and one of the features is permuted, the model still has access to the latter through its correlated feature. This results in a lower reported importance value for both features, though they might *actually* be important." Remedy: "cluster features that are correlated and only keep one feature from each cluster". — [scikit-learn guide, misleading values on strongly correlated features](https://scikit-learn.org/stable/modules/permutation_importance.html#misleading-values-on-strongly-correlated-features); [multicollinear example](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance_multicollinear.html)
- **Molnar** (*Interpretable Machine Learning*):
  - Permutation feature importance (PFI) was introduced by Breiman (2001) and generalised as "model reliance" by Fisher, Rudin & Dominici.
  - With correlated features, shuffling creates "unrealistic or at least unlikely data points" (a 2 m person weighing 30 kg), and "adding a correlated feature can decrease the importance of the associated feature by splitting the importance between both features".
  - PFI includes interaction effects, so importances "do not add up to the total drop in performance".
  - PFI "does not require retraining the model".
  - Conditional PFI samples from P(X_j | X_−j) and measures only the information *unique* to a feature; "strongly dependent features usually have very low conditional importance, even when they are used by the model".
  - Molnar favours computing PFI within subgroups.
  - — [Molnar, Permutation feature importance](https://christophm.github.io/interpretable-ml-book/feature-importance.html) (source: [GitHub manuscript](https://github.com/christophM/interpretable-ml-book/blob/master/manuscript/feature-importance.qmd))

#### SHAP
- SHAP (Lundberg & Lee 2017) estimates Shapley values and satisfies local accuracy (prediction = φ₀ + Σφⱼ), missingness and consistency. KernelSHAP is slow, and "the `shap` Python package no longer uses it" by default. TreeSHAP reduces the cost from O(TL2^M) to O(TLD²). It comes in an "interventional" variant (classic Shapley values) and a "tree-path dependent" variant ("akin to conditional SHAP values"). — [Molnar, SHAP chapter](https://christophm.github.io/interpretable-ml-book/shap.html) (source: [GitHub manuscript](https://github.com/christophM/interpretable-ml-book/blob/master/manuscript/shap.qmd))
- Marginal (interventional) sampling ignores dependence, so it "potentially puts weight on unlikely instances". Conditional SHAP changes the game: "a feature that might not have been used by the model at all can have a non-zero Shapley value when the conditional sampling is used". — [Molnar, SHAP chapter](https://christophm.github.io/interpretable-ml-book/shap.html)
- **shap 0.54.1, verified in the installed source:** `TreeExplainer(model, data=None, model_output='raw', feature_perturbation='auto', ...)`, where `'auto'` resolves to **`interventional` if background `data` is supplied, otherwise `tree_path_dependent`**. So `shap.TreeExplainer(model)` without data gives path-dependent values. Fast exact C++ TreeSHAP supports XGBoost, LightGBM, CatBoost, scikit-learn and pyspark tree models, and `shap_interaction_values` gives pairwise interactions. — [shap `_tree.py` source](https://github.com/shap/shap/blob/master/shap/explainers/_tree.py); [shap README](https://github.com/shap/shap)
- [local test, shap 0.54.1] Passing a background `data` frame larger than 100 rows triggers a message that it is subsampled to `max_samples=100`. Use `shap.maskers.Independent(X, max_samples=…)` to keep more. Interventional values still satisfy base value + Σφ = raw margin for LightGBM. — behaviour observed with the installed [shap](https://github.com/shap/shap) package
- SHAP makes correlations transparent, but "making correlations transparent does not make them causal!" Answering what-if questions needs causal models and assumptions. — [SHAP docs: "Be careful when interpreting predictive models in search of causal insights"](https://shap.readthedocs.io/en/latest/example_notebooks/overviews/Be%20careful%20when%20interpreting%20predictive%20models%20in%20search%20of%20causal%20insights.html)

#### Null importance, VIF and stability selection
- **Null importance (PIMP).** Altmann, Toloşi, Sander & Lengauer, "Permutation importance: a corrected feature importance measure", *Bioinformatics* 26(10):1340–1347 (2010):
  - They permute the **outcome** (preserving the relations between features), recompute importances many times to form a null distribution, and fit a parametric distribution to obtain a p-value per feature.
  - This corrects biased measures such as Gini importance, and it applies to any learner that produces importances.
  - — [PubMed 20385727](https://pubmed.ncbi.nlm.nih.gov/20385727/)
- **VIF.** statsmodels 0.15.0 provides `variance_inflation_factor(exog, exog_idx)` in `statsmodels.stats.outliers_influence`. The design matrix must include a constant column. — installed statsmodels 0.15.0; [statsmodels API](https://www.statsmodels.org/stable/generated/statsmodels.stats.outliers_influence.variance_inflation_factor.html)
- **Stability selection.** Meinshausen & Bühlmann, "Stability selection", *JRSS-B* 72(4):417–473 (2010; arXiv 0809.2932):
  - It applies a selection procedure (e.g. lasso) to many subsamples and keeps variables whose selection probability exceeds π_thr.
  - It gives finite-sample control of the expected number of false selections. The commonly quoted bound is E[V] ≤ q²/((2π_thr − 1)p), under an exchangeability assumption.
  - The authors suggest π_thr in about 0.6–0.9 and say results are not very sensitive to it.
  - This is from secondary summaries; verify against the paper. — [arXiv 0809.2932](https://arxiv.org/abs/0809.2932); [ETH manuscript](https://stat.ethz.ch/Manuscripts/buhlmann/stability.pdf)
- **feature-engine 1.9.4 selectors** (installed signatures):
  - `ProbeFeatureSelection(estimator, ..., collective=True, scoring='roc_auc', n_probes=1, distribution='normal', threshold='mean', cv=5, groups=None, ...)` adds random probe features and drops real features that rank below them;
  - `SelectByShuffling(estimator, scoring='roc_auc', cv=3, threshold=None, ...)`;
  - `SmartCorrelatedSelection(threshold, method, selection_method in {'variance','cardinality','missing_values','model_performance'}, ...)`;
  - `MRMR(method='MIQ', ...)`;
  - `DropCorrelatedFeatures(threshold=...)`.
  - — [feature-engine selection API](https://feature-engine.trainindata.com/en/latest/api_doc/selection/index.html)

### Inferences

#### First-principles map of the methods

| Method | What it actually measures | Use when | Fails or leaks when |
|---|---|---|---|
| `VarianceThreshold`, constant/duplicate drop | Whether a column can carry *any* information | Always, first, cheap; unsupervised, so safe outside CV | Near-constant but highly predictive flags (fraud indicators) get dropped if the threshold is too high |
| Pairwise correlation / VIF | Linear redundancy among features | Linear/GLM models (coefficient stability, interpretability); before PFI to define clusters | Misses non-linear redundancy. VIF is only meaningful for linear models. Trees don't need it for accuracy, but correlated features still confuse their importances |
| ANOVA F / χ² | Linear mean shift (F); dependence for non-negative counts (χ²) | Quick screens with many features, e.g. one-hot or text counts | Misses non-linear and interaction effects. Supervised: **must run inside CV** (the pitfalls demo) |
| Mutual information | Any dependence, univariate | Non-linear screens | Needs larger samples (k-NN estimator, `n_neighbors=3`); noisy with small n; still univariate (XOR-type interactions are invisible); supervised, so inside CV |
| RFE / RFECV | Backward elimination by model importance | Moderate p, linear models or small forests | Inherits importance biases (MDI, correlation); expensive; must be nested if you report its score |
| SequentialFeatureSelector | Greedy CV-score gain | Small p (cost ~p² fits); final pruning | Greedy, so it misses pairs that only work together. The inner CV score is optimistic: report from an outer loop |
| Boruta / BorutaShap | "Is this feature better than the best random copy?" (all-relevant) | Understanding; removing pure noise before modelling | Keeps redundant correlated features by design (all-relevant). MDI-based BorutaPy inherits cardinality bias. BorutaShap is unmaintained |
| L1 (lasso, L1-logistic) | Sparse linear fit | High-dimensional linear problems; scaled inputs | Picks *one* of a correlated group, essentially arbitrarily, and the choice flips across resamples. Needs standardisation; the penalty is scale-dependent |
| Tree MDI (gain/split) | Training-set impurity reduction | Never for selection decisions; quick look only | Biased to high-cardinality/continuous features; computed on training data, so it rewards overfitting (Strobl; scikit-learn) |
| Permutation importance (held-out) | Loss increase when the feature's link to y is broken | Model-agnostic importance on validation data | Correlated features hide each other. Unrealistic permuted rows. Includes interactions. Meaningless if the model is poor |
| SHAP (mean \|φ\|) | Average contribution to the *prediction* (not the loss) | Local explanations; global ranking; interaction discovery | Splits credit across correlated features. Interventional versus path-dependent values differ. Not causal. A large \|φ\| on training data can be overfitting, so compute on held-out data |
| Null importance (target permutation) | "Is this importance larger than what noise achieves for this feature?" | Correcting cardinality bias; screening many features | Costly (B refits). With B permutations the smallest attainable p-value is 1/(B+1). Correlated features still split importance |
| Stability selection | Selection frequency across subsamples and penalties | Robust sparse selection; reporting which features are reliably chosen | Correlated groups split frequency (each member may fall below π_thr). The error bound needs assumptions |

#### Tested demonstrations of the correlated-feature problem [local test]
Setup: `make_classification` with 2,000 rows and 12 features (4 informative, 4 redundant), plus `f0_copy = f0 + N(0, 0.05²)`.
- **Permutation importance (HistGB, validation AUC drop):**
  - f0 = 0.082 and f0_copy = 0.002;
  - permuting the *cluster* {f0, f0_copy} jointly = 0.140 ± 0.011;
  - so the group matters far more than either member's individual score suggests.
- **Spearman/Ward clustering** (distance threshold 0.5) put f0 and f0_copy in the same cluster. This is the scikit-learn recipe.
- **VIF:** f0 ≈ 2,581 and f0_copy ≈ 2,582, against about 1.0–1.3 for the other features.
- **Stability selection** (L1-logistic, 50 half-subsamples, C ∈ {0.01, 0.03, 0.1}, π_thr = 0.8) kept only f6 and f7, not f0 or f0_copy. Selection frequency was split across the pair. Forward SFS (`tol=0.002`) also chose f6 and f7.
- **SHAP** on a LightGBM model (a different model from the HistGB above): mean |φ| was f0 1.96 and f0_copy 1.28. SHAP *shares* credit rather than hiding it.
- **Null importance** (LightGBM gain, 30 target permutations): f0 p = 0.032, which is the minimum possible 1/31; an added pure-noise column p = 1.0.

*Interpretation:* each method answers a different question, and none of them is "the" importance. Report importance for **clusters** of correlated features. Choose one representative per cluster (domain-meaningful, cheapest, least missing) if you need a lean model. Always confirm a drop decision by ablation (section 5).

#### Code: the selection toolkit (tested)
```python
import numpy as np, pandas as pd, lightgbm as lgb
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import RFECV, SequentialFeatureSelector, SelectFromModel, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

# 1) Held-out permutation importance (fit on train, score on validation)
pi = permutation_importance(fitted_model, X_val, y_val, scoring="roc_auc", n_repeats=10, random_state=0)
keep_signal = pi.importances_mean - 2 * pi.importances_std > 0          # scikit-learn's "> 2 sd" reading

# 2) Correlated clusters (Spearman + Ward), then grouped permutation of a whole cluster
corr = stats.spearmanr(X_train).correlation; corr = (corr + corr.T) / 2; np.fill_diagonal(corr, 1)
clusters = hierarchy.fcluster(hierarchy.ward(squareform(1 - np.abs(corr))), t=0.5, criterion="distance")

def grouped_pi(est, X, y, cols, scorer, n_repeats=10, seed=0):
    r = np.random.default_rng(seed); base = scorer(est, X, y); drops = []
    for _ in range(n_repeats):
        Xp = X.copy(); Xp[cols] = X[cols].to_numpy()[r.permutation(len(X))]   # permute rows jointly
        drops.append(base - scorer(est, Xp, y))
    return np.mean(drops), np.std(drops)

# 3) Null importance by target permutation (Altmann-style, empirical p-value)
def lgb_gain(X, y, seed):
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, importance_type="gain", random_state=seed, verbose=-1)
    return pd.Series(m.fit(X, y).feature_importances_, index=X.columns)
actual = lgb_gain(X_train, y_train, 0)
null = pd.DataFrame([lgb_gain(X_train, np.random.default_rng(s).permutation(y_train), s) for s in range(100)])
p_value = ((null >= actual).sum() + 1) / (len(null) + 1)                 # floor = 1/(B+1)

# 4) VIF (linear models only; include a constant)
Xv = add_constant(X_train[numeric_cols])
vif = pd.Series([variance_inflation_factor(Xv.values, i) for i in range(Xv.shape[1])], index=Xv.columns).drop("const")

# 5) Wrappers / embedded - ALWAYS inside a pipeline so selection is refitted per fold
rfecv = RFECV(LogisticRegression(max_iter=1000), cv=StratifiedKFold(5), scoring="roc_auc", min_features_to_select=2)
sfs = SequentialFeatureSelector(LogisticRegression(max_iter=1000), n_features_to_select="auto", tol=0.002,
                                direction="forward", scoring="roc_auc", cv=3)
l1_pipe = make_pipeline(StandardScaler(),
                        SelectFromModel(LogisticRegression(penalty="l1", solver="liblinear", C=0.05)),
                        LogisticRegression(max_iter=1000))
outer_auc = cross_val_score(l1_pipe, X, y, cv=5, scoring="roc_auc")     # honest score of "select then fit"

# 6) Stability selection (hand-rolled: max selection probability over a small regularisation path)
def stability_selection(X, y, C_grid=(0.01, 0.03, 0.1), n_boot=50, seed=0):
    r = np.random.default_rng(seed); Xs = StandardScaler().fit_transform(X); freq = np.zeros((len(C_grid), X.shape[1]))
    for _ in range(n_boot):
        idx = r.choice(len(X), len(X) // 2, replace=False)               # half-subsamples
        for i, C in enumerate(C_grid):
            freq[i] += LogisticRegression(penalty="l1", solver="liblinear", C=C).fit(Xs[idx], y[idx]).coef_.ravel() != 0
    return pd.Series((freq / n_boot).max(axis=0), index=X.columns)
stable = stability_selection(X_train, np.asarray(y_train)); stable = stable[stable >= 0.8].index
```
```python
# SHAP on a tree model (shap 0.54.1). Pass background data for interventional values;
# without `data`, feature_perturbation="auto" falls back to "tree_path_dependent".
import shap
explainer = shap.TreeExplainer(lgb_model, data=X_train.sample(100, random_state=0))   # interventional
# (shap 0.54.1 subsamples a larger background to max_samples=100 with a warning; to use more, pass
#  data=shap.maskers.Independent(X_train, max_samples=500))
sv = explainer(X_val)                                                   # Explanation object; base + sum(phi) == raw margin
global_rank = pd.Series(np.abs(sv.values).mean(0), index=X_val.columns).sort_values(ascending=False)
# Path-dependent version (no background) satisfies base + sum(phi) == raw margin:
sv_pd = shap.TreeExplainer(lgb_model)(X_val)
assert np.allclose(sv_pd.base_values + sv_pd.values.sum(1), lgb_model.predict(X_val, raw_score=True), atol=1e-4)
```
```python
# feature-engine selectors as pipeline steps (feature-engine 1.9.4)
from feature_engine.selection import SmartCorrelatedSelection, ProbeFeatureSelection, DropHighPSIFeatures
from sklearn.ensemble import RandomForestClassifier
scs = SmartCorrelatedSelection(threshold=0.8, method="pearson", selection_method="variance")   # one per cluster
probe = ProbeFeatureSelection(estimator=RandomForestClassifier(n_estimators=200, max_depth=6, random_state=0),
                              scoring="roc_auc", n_probes=3, distribution="normal", cv=3, random_state=0)
# NB: estimator must expose feature_importances_ or coef_ (HistGradientBoosting failed in testing)
```

#### A practical selection protocol for the learner
1. **Unsupervised clean-up** (safe anywhere): drop constant, duplicate and all-missing columns, and ID-like columns (`n_distinct ≈ n_rows`).
2. **Leakage screen** (section 1): timing audit, single-feature AUC, adversarial validation.
3. **Redundancy map:** Spearman clusters (plus VIF for linear models). Decide representatives on domain grounds.
4. **Signal screen inside CV:** null importance or probe features, or Boruta for an all-relevant view. Discard features that never beat noise.
5. **Model-specific pruning inside CV:** L1/`SelectFromModel` for linear models; RFECV or SFS for small p; gradient boosting usually just needs steps 1–4.
6. **Confirm by ablation** with repeated CV and an outer or out-of-time estimate (section 5).
7. **Interpret the final model** with held-out permutation importance at cluster level, plus SHAP for local explanations and interactions. State clearly that these are *associational*.

### Gaps
- I did not verify a maintained Python package for stability selection. The scikit-learn-contrib `stability-selection` project's status was not checked, so the hand-rolled version is offered instead. Complementary-pairs stability selection (Shah & Samworth 2013), which relaxes the exchangeability assumption, appears in secondary summaries only.
- The exact theorem statement of the stability-selection error bound, and the full methods of Altmann et al. (including which parametric null distributions they fit), were not verified against the full texts.
- I did not verify whether BorutaShap installs cleanly with shap 0.54.x and pandas 3.x; given its 2023 last release, assume it may not.

## 5. Measuring whether a new feature genuinely helps: ablation protocol, variance across folds and repeated CV, experiment tracking (MLflow)

### Takeaway
A new feature "helps" only if adding it improves the **deployment-aligned** validation score by more than the noise of the evaluation:
- compare with and without the feature on the **same folds**;
- repeat the CV with several seeds;
- test the paired fold differences with a variance correction for overlapping training sets (Nadeau–Bengio corrected resampled t-test);
- look at the per-fold win rate and the effect size, not just a p-value;
- log every attempt, including failures, so the total number of comparisons is visible;
- do the final confirmation on an untouched out-of-time hold-out.

### Cited Findings
- Comparing models with a naive paired t-test on CV folds is anti-conservative. Dietterich (1998) found that the standard t-test "underestimates the variance", driving a high Type I error. Nadeau & Bengio (2003) proposed a corrected variance, and Bouckaert & Frank (2004) extended it to repeated k-fold CV and preferred it to the 5×2cv test. The R package `correctR` implements it as `repkfold_ttest`. — [correctR vignette](https://search.r-project.org/CRAN/packages/correctR/vignettes/correctR.html); [correctR reference manual](https://cran.r-project.org/web/packages/correctR/refman/correctR.html)
- For r repeats of k folds, the corrected statistic is the mean fold difference divided by √((1/(rk) + n_test/n_train) · s²), with rk − 1 degrees of freedom. Bengio & Grandvalet (2004) proved that no universal unbiased estimator of the variance of k-fold CV exists, so the correction is a bias–variance compromise and its p-values are conservative. This formula is from a 2026 preprint, so check it against Bouckaert & Frank. — [arXiv 2606.04010](https://arxiv.org/abs/2606.04010)
- Demšar (2006) is the standard reference for statistical comparison of classifiers over multiple datasets. — [Demšar, JMLR 7](https://jmlr.org/papers/volume7/demsar06a/demsar06a.pdf)
- Integer `random_state` for splitters makes repeated `split` calls identical. That is what you want so that both arms see identical folds. — [scikit-learn, Controlling randomness](https://scikit-learn.org/stable/common_pitfalls.html#controlling-randomness)
- **MLflow** provides experiment tracking (parameters, metrics, models and evaluation results across experiments), model evaluation, a model registry and deployment. Version 3.18.0 was released on 3 Nov 2026. — [MLflow README](https://github.com/mlflow/mlflow); [PyPI mlflow](https://pypi.org/project/mlflow/)
- **MLflow 3.18 file store, [local test].** Pointing MLflow 3.18 at a local file store raised: "The filesystem tracking backend (e.g., './mlruns') is in maintenance mode… Please migrate to a database backend (e.g., 'sqlite:///mlflow.db')". It suggests the `mlflow migrate-filestore` tool, or setting `MLFLOW_ALLOW_FILE_STORE=true` to opt out. Older tutorials that use `./mlruns` are therefore **superseded**. — message emitted by mlflow 3.18.0 (`mlflow/store/tracking/file_store.py`); [MLflow migration guide referenced in the message](https://mlflow.org/docs/latest/self-hosting/migrate-from-file-store)

### Inferences

#### Why a single CV score is not enough (first principles)
A k-fold CV score is a random variable. Its value depends on which rows fall in which fold, and on the model's own randomness. When you compare feature sets A and B:
- **Pair the comparison.** Use identical splits for both, so the large fold-to-fold variation in difficulty cancels out. The quantity to analyse is the paired difference d = score_B − score_A per fold.
- **Repeat the CV.** With different splitter seeds, you average over partition luck.
- **Correct the variance.** Training sets overlap heavily (80% of rows are shared between 5-fold training sets), so the per-fold d values are positively correlated. Their naive standard error is too small, which produces false "significant" improvements. The Nadeau–Bengio term n_test/n_train inflates the variance to compensate.
- **Effect size versus significance.** On large data, a ΔAUC of 0.0005 can be "significant" yet worthless. Decide a minimum effect worth the feature's cost first: compute cost, SQL complexity, a new data dependency, serving latency, monitoring burden.

#### Ablation protocol (classification, regression and forecasting)
1. **Freeze the evaluation design.** That means the splitter (grouped, time-based or purged, per section 3), the metric(s), the model family and the tuning budget. For forecasting, freeze the origins and horizons.
2. **Baseline:** run the current feature set with r × k repeated CV (e.g. 5 × 5; 3 × 5 for slow models), or the full set of walk-forward origins for time series.
3. **Candidate:** the same folds, plus the new feature or feature group. Add *groups* of related features together, then ablate within the group.
4. **Leave-one-group-out ablation** for an existing set: remove each feature cluster in turn and record the loss in score.
5. **Analyse:** mean Δ, corrected t and p, share of folds won, and Δ per segment and per time block (a feature can help on average and hurt recent periods).
6. **Guard against forking paths:**
   - log every variant;
   - if you tried 30 features and kept 3, the honest estimate of the final model comes from a nested or out-of-time hold-out, not from the ablation folds;
   - with time series, never tune on the last block you report.
7. **Confirm** on the untouched out-of-time hold-out. Then ship, and keep monitoring (section 6).

#### Code: paired repeated-CV ablation with corrected t-test, logged to MLflow (tested)
```python
import numpy as np
from scipy import stats
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.ensemble import HistGradientBoostingClassifier

def corrected_paired_ttest(scores_new, scores_base, n_train, n_test):
    """Nadeau-Bengio / Bouckaert-Frank corrected resampled t-test on paired fold scores."""
    d = np.asarray(scores_new) - np.asarray(scores_base); J = len(d)
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))
    return d.mean(), t, 2 * stats.t.sf(abs(t), df=J - 1)

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)   # int seed -> identical folds for both arms
clf = HistGradientBoostingClassifier(random_state=0)
s_new  = cross_val_score(clf, X[base_cols + ["candidate"]], y, cv=cv, scoring="roc_auc")
s_base = cross_val_score(clf, X[base_cols], y, cv=cv, scoring="roc_auc")
delta, t, p = corrected_paired_ttest(s_new, s_base, n_train=len(X) * 4 / 5, n_test=len(X) / 5)
win_rate = np.mean(s_new > s_base)

import mlflow                                                            # mlflow 3.18: use a DB backend
mlflow.set_tracking_uri("sqlite:///mlflow.db")                           # './mlruns' file store is in maintenance mode
mlflow.set_experiment("fe-ablation")
with mlflow.start_run(run_name="add_candidate"):
    mlflow.log_params({"feature_set": "base+candidate", "cv": "RSKF5x5", "model": "HGB", "sql_view": "features_v3"})
    mlflow.log_metrics({"auc_mean": s_new.mean(), "auc_std": s_new.std(), "delta_auc": delta,
                        "p_corrected": p, "win_rate": win_rate})
    mlflow.set_tags({"hypothesis": "candidate adds signal beyond base", "decision": "pending"})
runs = mlflow.search_runs(experiment_names=["fe-ablation"])              # DataFrame of every attempt
```
[local test] Adding an informative feature (f0) to three weaker ones gave mean ΔAUC = 0.155, corrected t = 12.8, p < 10⁻⁴, and a 100% fold win rate. In real projects, expect Δ of 0.001–0.01 with mixed win rates, which is exactly where the correction matters.

For **time series**, replace `RepeatedStratifiedKFold` with the walk-forward origins. Treat each origin as a paired observation. Note that origins overlap in training data, so the same caution applies; there is no exact correction.

#### What to log for every feature experiment
- The feature-set definition: the git SHA of the SQL view and pipeline code, and the list of columns.
- The data snapshot: query time, row counts, label window, prediction moment.
- The splitter and seeds.
- Per-fold scores (log as an artefact so paired tests can be recomputed).
- Mean and standard deviation, Δ against the baseline run ID, corrected p, win rate, and the decision with its rationale.

MLflow's `search_runs` then returns the entire history as a DataFrame. That makes the number of comparisons visible, which is the antidote to cherry-picking.

### Gaps
- The Bouckaert & Frank (2004) and Nadeau & Bengio (2003) originals could not be fetched. The formula is taken from a 2026 preprint and the `correctR` documentation, and should be cross-checked before formal use.
- MLflow's current ML-tracking documentation pages (e.g. dataset logging with `mlflow.log_input`, LoggedModel in MLflow 3) could not be read. Only the README and the tested basic tracking API (`set_tracking_uri`, `set_experiment`, `start_run`, `log_params`, `log_metrics`, `set_tags`, `search_runs`) are verified.

## 6. Train/serve skew, feature drift monitoring (PSI, KS test), and feature documentation (registries, data contracts)

### Takeaway
The safest pipeline still fails if the features computed at serving time differ from those used in training. Skew has three common causes:
- different code paths (SQL in training, application code in production);
- different data timing (a training join against today's table instead of the value at prediction time);
- population drift.

Defences:
- one shared feature definition, used by both training and serving (the same SQL view and the same pickled `Pipeline`);
- logging features at serving time and training on those logs where possible;
- monitoring each feature's distribution against its training reference;
- documenting each feature's owner, definition, availability time and expected ranges in a registry or data contract.

For drift metrics:
- **PSI** is an interpretable, bin-based effect size. Its folklore thresholds (0.1, 0.25) ignore sample size and bin count.
- The **KS test** is a significance test that flags trivial shifts at large n.
- Use an effect size for alerts, and investigate with per-feature adversarial AUC.

### Cited Findings
- **Google's Rules of ML:**
  - Rule #29: "The best way to make sure that you train like you serve is to save the set of features used at serving time, and then pipe those features to a log to use them at training time."
  - Rule #31: if you join a table at training and serving time, "the data in the table may change". Log features at serving time, or snapshot slowly changing tables hourly or daily.
  - Rule #37: "Measure training/serving skew."
  - — [Google, Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) (rule numbering confirmed via mirrors; the search summary noted a cross-reference inconsistency between Rules 31 and 32 in one copy)
- **PSI definition.** PSI = Σᵢ (testᵢ − basisᵢ) · ln(testᵢ / basisᵢ) over bins i. feature-engine `DropHighPSIFeatures` defaults: `threshold=0.25`, `bins=10`, `strategy='equal_frequency'`, `min_pct_empty_bins=0.0001`. It has supported categorical features since 1.7. — installed feature-engine 1.9.4 docstring; [DropHighPSIFeatures API](https://feature-engine.trainindata.com/en/latest/api_doc/selection/DropHighPSIFeatures.html)
- **PSI thresholds.** The conventional reading — < 0.1 no substantial change, 0.1–0.25 small change, ≥ 0.25 substantial change — is attributed to Lewis (1994). Reviewers call these cut-offs arbitrary and not universally accepted. — [A critical review of population stability testing procedures in credit risk scoring, arXiv 2303.01227](https://arxiv.org/abs/2303.01227); [Measures of population stability, MPRA 117818](https://mpra.ub.uni-muenchen.de/117818/)
- **Statistical properties of PSI.** Yurdakul & Naranjo (*Journal of Risk Model Validation*) show that PSI has an asymptotic distribution whose mean and variance depend on the number of bins and both sample sizes. They argue PSI should be judged against sample-size-aware critical values instead of rules of thumb, because the rules of thumb are "used without reference to statistical type I or type II error rates". — [Journal of Risk Model Validation abstract](https://www.risk.net/journal-of-risk-model-validation/7725371/statistical-properties-of-the-population-stability-index); [Yurdakul dissertation, WMU 2018](https://scholarworks.wmich.edu/dissertations/3208/)
- **feature-engine's `threshold='auto'`** implements this as threshold = χ²(q, B−1) × (1/N + 1/M), where q = 1 − p-value (default `p_value=0.001`), B = number of bins, and N, M are the basis and test sizes. It cites formula 5.2 of Yurdakul (2018). — installed feature-engine 1.9.4 docstring
- **Evidently's default drift tests**, in its legacy stattest registry (`_get_default_stattest`), which is still in the codebase of evidently 0.7.x:
  - reference ≤ 1,000 rows: **KS** for numeric features with > 5 unique values, **χ²** for categorical features with > 2 categories (also for numeric with ≤ 5 values), and a **z-test** for binary;
  - reference > 1,000 rows: **Wasserstein distance** for numeric and **Jensen–Shannon distance** for categorical.
  - Its PSI implementation defaults to `n_bins=30`, with a threshold of 0.1 for drift.
  - — [Evidently registry.py](https://github.com/evidentlyai/evidently/blob/main/src/evidently/legacy/calculations/stattests/registry.py); [Evidently psi.py](https://github.com/evidentlyai/evidently/blob/main/src/evidently/legacy/calculations/stattests/psi.py)
- Evidently describes itself as offering "100+ built-in metrics from data drift detection to LLM judges", with Reports, Test Suites (pass/fail conditions) and a monitoring UI. — [Evidently README](https://github.com/evidentlyai/evidently)
- **Data contracts.** The Open Data Contract Standard (ODCS) from Bitol (Linux Foundation, Apache-2.0):
  - first release November 2023; v3.0.0 October 2024; a v3.1.0 release followed;
  - sections for schema (generalised to "elements", covering hierarchical and streaming data), data quality rules (v3.1 added predefined checks such as null, missing, invalid, duplicate and row-count) and SLAs (latency, retention, availability, frequency);
  - v3.1 made the JSON Schema strict by default.
  - Martin Fowler's article calls it the de facto standard.
  - *Version conflict:* sources disagree on the latest version (3.0.2 / 3.1.0 / an example using v3.2.0), so check the releases page.
  - — [ODCS GitHub](https://github.com/bitol-io/open-data-contract-standard); [ODCS releases](https://github.com/bitol-io/open-data-contract-standard/releases); [Martin Fowler, Data Contracts](https://martinfowler.com/articles/data-contracts.html); [Bitol v3 announcement](https://bitol.io/odcs-version-3-transforming-data-contracts-with-enhanced-flexibility-integration-and-global-collaboration/)

### Inferences

#### Kinds of train/serve skew and their PostgreSQL-flavoured causes
1. **Code-path skew.** The feature is computed by SQL for training but re-implemented in application code for serving. Rounding, time zones (`timestamp` versus `timestamptz`), NULL handling and category spellings all diverge.
   - *Fix:* one definition, e.g. a SQL view or function that both paths call, or a pickled `Pipeline` that both paths load. Also add parity tests that recompute serving features offline for a sample and compare.
2. **Timing skew.** Training joins to a table's *current* state (SCD type 1), while serving saw the value at decision time. This is target leakage in disguise.
   - *Fix:* point-in-time joins on effective-dated history, or train on logged serving features (Rule #29).
3. **Availability skew.** A feature that is complete in the warehouse arrives late in production (e.g. carrier scans post hours later), so at serving time it is NULL more often.
   - *Fix:* record and test the *availability latency* per feature; simulate it in training by masking.
4. **Population drift** (covariate shift) and **concept drift** (P(y|x) changes). Monitor inputs (PSI, Wasserstein, adversarial AUC) and, once labels arrive, performance.

#### PSI versus KS versus distances (first principles)
- **PSI** is the symmetrised Kullback–Leibler divergence between binned distributions: Σ (a − e)·ln(a/e) = KL(a‖e) + KL(e‖a). It is an effect size: it does not grow with n (beyond reducing noise). It is interpretable as "how much the histogram moved".
  - *Weaknesses:* it depends on binning (quantile bins from the reference are standard); empty bins need an ε; and it ignores ordering within the distribution.
  - *Quantile-bin sensitivity [local test]:* a 0.5 sd mean shift of a normal gave PSI ≈ 0.25 at the "substantial" boundary, and two samples from the same N(0, 1) gave PSI ≈ 0.004.
- **KS test** uses the maximum distance between the two empirical CDFs and returns a p-value. With large n, tiny, harmless shifts become "significant".
  - [local test] A 0.05 sd shift with n = 5,000 versus 50,000 gave KS = 0.029, p = 0.001.
  - Use the KS *statistic* (0–1) as an effect size if you use KS at all. This is presumably why Evidently switches to distances above 1,000 reference rows.
- **Wasserstein / Jensen–Shannon** are distances with no p-value and no binning (Wasserstein). They are good for alerting thresholds tuned on history.
- **Sample-size-aware PSI thresholds.** Using Yurdakul's formula with B = 10, p = 0.001 (χ²₀.₉₉₉,₉ ≈ 27.88) and N = M = 5,000, the threshold is ≈ 27.88 × (2/5,000) ≈ 0.011 (my arithmetic). At millions of rows it falls towards zero. So the "statistical" threshold answers "is there *any* shift?", while 0.1/0.25 answer "is the shift *big*?". In monitoring you usually want the latter, plus a check on model performance.
- **Olist [local test].** Using quantile deciles from 2017, `freight_value` PSI for 2018-H1 versus 2017 was **0.18**: a "moderate" shift by the folklore scale, and statistically certain given tens of thousands of rows. Whether to retrain depends on how much the model relies on freight, so check per-feature permutation or SHAP importance alongside drift.

#### SQL: PSI computed in PostgreSQL with reference-period bins (tested)
```sql
WITH x AS (
  SELECT oi.freight_value::float8 AS v, o.order_purchase_timestamp AS ts
  FROM olist.order_items oi JOIN olist.orders o USING (order_id)
), ref AS (SELECT v FROM x WHERE ts >= '2017-01-01' AND ts < '2018-01-01'),
cur AS (SELECT v FROM x WHERE ts >= '2018-01-01' AND ts < '2018-07-01'),
edges AS (   -- interior decile edges from the REFERENCE period only (a fitted statistic)
  SELECT percentile_cont(ARRAY[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]) WITHIN GROUP (ORDER BY v) AS e FROM ref
), binned AS (
  SELECT 'ref' AS s, width_bucket(v, (SELECT e FROM edges)) AS b FROM ref   -- array form: open-ended outer bins
  UNION ALL
  SELECT 'cur', width_bucket(v, (SELECT e FROM edges)) FROM cur
), dist AS (
  SELECT b,
    greatest(count(*) FILTER (WHERE s='ref')::float8 / sum(count(*) FILTER (WHERE s='ref')) OVER (), 1e-4) AS p_ref,
    greatest(count(*) FILTER (WHERE s='cur')::float8 / sum(count(*) FILTER (WHERE s='cur')) OVER (), 1e-4) AS p_cur
  FROM binned GROUP BY b
)
SELECT round(sum((p_cur - p_ref) * ln(p_cur / p_ref))::numeric, 4) AS psi, count(*) AS n_bins FROM dist;
-- Olist result: psi = 0.1797 over 10 bins
```
*Why `width_bucket(v, array)`.* The array form of `width_bucket` returns 0 for values below the first edge and n for values above the last edge. Out-of-range production values therefore land in the open-ended outer bins instead of being dropped.

#### Python: PSI and KS (tested)
```python
import numpy as np
from scipy import stats

def psi(expected, actual, bins=10, eps=1e-4):
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(expected[~np.isnan(expected)], np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf                                 # open-ended outer bins
    e = np.histogram(expected, edges)[0] / np.isfinite(expected).sum()
    a = np.histogram(actual, edges)[0] / np.isfinite(actual).sum()
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))

ks = stats.ks_2samp(reference_values, current_values)                  # read ks.statistic as the effect size
# feature-engine alternative with sample-size-aware threshold:
# DropHighPSIFeatures(split_col="event_ts", split_frac=0.75, threshold="auto", p_value=0.001, bins=10)
```
Also monitor missing-value rates and category novelty separately. PSI on imputed values hides a jump in NULLs: compute the NULL share per feature per day in SQL.

#### Feature documentation: a minimal registry or data contract per feature
Store this alongside the SQL view, e.g. as YAML in the repo. It can also be expressed in ODCS v3 (schema, quality and SLA sections):
```yaml
- name: cust_orders_90d
  owner: analytics@team
  description: Number of orders by the customer in the 90 days strictly before the prediction moment
  entity: customer_unique_id
  source_sql: sql/features/customer_orders.sql   # git-versioned single definition (training AND serving)
  prediction_moment: orders.order_purchase_timestamp
  availability_latency: "0 minutes (computed from committed orders only)"
  point_in_time_rule: "event_ts < cutoff_ts"     # leakage guard, checked by query A
  dtype: integer
  null_policy: "0 when no history (not NULL)"
  expected_range: [0, 200]
  fitted_in_pipeline: false                       # row-wise/past-only -> safe in SQL
  monitoring: {psi_ref_period: "2017-01-01/2018-01-01", psi_alert: 0.25, null_rate_alert: 0.05}
  introduced_in_run: <mlflow run id of the ablation that justified it>
```
*Why this matters.* Most leaks and skews are discovered by asking "when is this value known, and who changes it?". A registry forces that question once per feature, rather than once per incident. Recording the prediction moment and availability latency turns the timing audit (section 1, query A) into an automated test.

### Gaps
- The Feast and other feature-store documentation could not be reached in this session, so registry and feature-store specifics are not cited here. The relational/temporal note in this folder covers point-in-time feature stores.
- The current (non-legacy) Evidently 0.7 API defaults were not verified. The cited logic is from the `legacy` module, which may differ from the new `presets/drift.py` path.
- I found no authoritative source for "good" Wasserstein or Jensen–Shannon alert thresholds. These should be calibrated on historical, non-incident periods for each feature.
- Google's Rules of ML text was confirmed only through search summaries and mirrors. Exact rule wording and numbering should be checked on the official page.
