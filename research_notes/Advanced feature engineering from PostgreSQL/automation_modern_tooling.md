# Automated and modern feature engineering for tabular data (2024 to December 2026): what works, what is hype, and what top practitioners actually do

*Scope: automated feature-engineering (AutoFE) libraries, LLM-assisted feature engineering, tabular foundation models (TFMs), GBDT-versus-deep-learning benchmarks, Kaggle Grandmaster practice, and text-embedding / dimensionality-reduction features. The learner's data sits in PostgreSQL and modelling is in Python; problem types are classification, regression and time-series forecasting.*

*Method and evidence caveats (read first):*
- *Research date: 3 December 2026. Direct page fetches to arxiv.org, developer.nvidia.com and papers.neurips.cc were blocked by this session's network policy, so findings below come from search-engine extracts of those primary pages (paper abstracts/HTML, NVIDIA posts, Kaggle write-ups, GitHub READMEs). Numbers were cross-checked across more than one extract where possible; anything resting on a single extract or an aggregator is flagged. To re-verify, those three hosts need to be allowed in the session's network settings.*
- *Evidence labels used throughout: **[peer-reviewed]** = conference/journal paper; **[preprint]** = arXiv, not (yet) peer-reviewed; **[vendor]** = written by the company selling the model/hardware; **[practitioner]** = Kaggle write-up or blog; **[aggregator]** = third-party summary site (weakest).*
- *Code snippets marked "run" were executed in this repository's `.venv` (pandas 3.1.2, scikit-learn 1.9.1, LightGBM 4.7.0, feature-engine 1.9.4) on synthetic data on 3 December 2026. Snippets marked "not run" use libraries that are not installed in the `.venv` (Polars, OpenFE, Featuretools, tsfresh, TabPFN, sentence-transformers, cuDF) or need a live database; their APIs are written from documentation knowledge and must be tested before being put in the 30-day plan.*

---

## 1. Automated feature-engineering tools (Featuretools, OpenFE, AutoFeat, tsfresh, feature-engine): evidence of effectiveness and costs

### Takeaway
"Expand-then-select" AutoFE tools can produce striking wins on the right problem (OpenFE's headline Kaggle results), but independent 2025-2026 comparisons show the gains are inconsistent across datasets and the compute/memory cost is large (autofeat and OpenFE failed on 33 and 22 TabArena datasets respectively, and inflated training time by a median 180x and 19x where they did run). Featuretools' real value is relational, time-aware aggregation with cut-off times (directly relevant to a PostgreSQL schema) rather than proven benchmark lift; feature-engine is a leakage-safe *transformer* library, not an automatic generator.

### Cited Findings

**OpenFE (Zhang et al., ICML 2023) [peer-reviewed]**
- OpenFE was accepted to ICML 2023 (announced 26 April 2023) and is published as "OpenFE: Automated Feature Generation with Expert-level Performance" in PMLR volume 202 — [GitHub README](https://github.com/IIIS-Li-Group/OpenFE); [PMLR](https://proceedings.mlr.press/v202/zhang23ay).
- Mechanism: OpenFE combines a "FeatureBoost" step (estimating the incremental gain of a candidate feature cheaply, by boosting from the base model's predictions) with a two-stage pruning algorithm to cut an enormous candidate pool down — [arXiv 2211.12507](https://arxiv.org/pdf/2211.12507).
- Headline result on IEEE-CIS Fraud Detection: a baseline XGBoost without feature generation ranked 2,286 of 6,351 teams on the private leaderboard; the same model with OpenFE features ranked 42/6,351, and the authors state the OpenFE features gave a larger improvement than the features supplied by the first-place team — [arXiv 2211.12507](https://arxiv.org/pdf/2211.12507); [OpenReview](https://openreview.net/forum?id=CnG8rd1hHeT&noteId=OhEP681JJL).
- The ICML abstract summarises two Kaggle competitions (IEEE-CIS and BNP Paribas Cardif Claims) as beating 99.3% and 99.6% of data-science teams respectively — [PMLR](https://proceedings.mlr.press/v202/zhang23ay). (A search extract reports a rank of 31/2,920 for BNP Paribas with CatBoost; I could not confirm from the full text whether that rank is with or without OpenFE features.)
- Framing changed between versions: the ICLR 2023 submission was titled "beyond expert-level performance", the ICML version "with expert-level performance" — [OpenReview (ICLR draft)](https://openreview.net/pdf?id=CnG8rd1hHeT); [PMLR](https://proceedings.mlr.press/v202/zhang23ay).
- OpenFE (like autofeat) still "materialises a large candidate features pool" before pruning; autofeat "generates a large pool of non-linear features first, and then selects a subset" — [Learned Feature Importance Scores for AutoFE, arXiv 2406.04153 (2024) [preprint]](https://arxiv.org/pdf/2406.04153).

**Independent comparisons, 2025-2026**
- TabPrep (June 2026) [preprint]: on the TabArena suite, autofeat and OpenFE failed because of memory or time limits on 33 and 22 datasets respectively, whereas TabPrep ran on all of them; even on successful runs the median single-model training-time increase was 180x for autofeat and 19x for OpenFE — [TabPrep, arXiv 2606.02384](https://arxiv.org/pdf/2606.02384).
- TabPrep also reports that, despite using far fewer candidate features, it is not outperformed by feature-selection-based methods, and argues that supervised selection offers no advantage over *budgeted* feature generation in its setting — [TabPrep PDF](https://arxiv.org/pdf/2606.02384).
- BSD-FE (2025, IOP *Machine Learning: Science and Technology*) [peer-reviewed]: OpenFE was fast but showed the lowest average performance on the regression datasets (0.6688) and was among the lowest on classification (0.7247); AutoFeat scored well on several datasets — [BSD-FE, IOPscience](https://iopscience.iop.org/article/10.1088/2632-2153/ae2e7c).
- KnowFeat (September 2026) [preprint]: "OpenFE wins 2 datasets via exhaustive search, AutoFeat wins 3 via polynomial expansion yet fails entirely on 3 others"; OpenFE's features slightly degraded F1 on one dataset where the baseline was already near-perfect — [KnowFeat, arXiv 2609.03529](https://arxiv.org/pdf/2609.03529).
- Featuretools: the only direct comparison found was an informal Medium experiment on one housing dataset (autofeat +1%, Featuretools +4.2%) — [Medium post [practitioner, weak]](https://medium.com/@jimliu741523/comparsion-of-feature-engineering-tool-autofeat-featuretools-headjack-e8eef972fec9).
- A 2024 survey of automated data processing and feature engineering notes AutoFE faces scalability limits on high-dimensional data and that its processes are often opaque — [arXiv 2403.11395 [preprint]](https://arxiv.org/pdf/2403.11395); a separate data-centric AI survey makes the same scalability/opacity point — [arXiv 2502.08828 [preprint]](https://arxiv.org/pdf/2502.08828).
- Newer research AutoFE methods exist but are mostly self-evaluated: IIFE (interaction-information-based, 2024) — [arXiv 2409.04665](https://arxiv.org/pdf/2409.04665); CAFE (causally guided, multi-agent RL, February 2026) — [arXiv 2602.16435](https://arxiv.org/pdf/2602.16435); TabDAG (structured evolutionary search, November 2026) — [arXiv 2611.22828](https://arxiv.org/pdf/2611.22828).

**tsfresh and Polars-based rewrites**
- A PyData Global 2023 talk, "We rewrote tsfresh in Polars and why you should too", introduced the functime project's Polars re-implementation of tsfresh-style features — [PyData Global 2023](https://global2023.pydata.org/cfp/speaker/G8NTG8); [functime GitHub](https://github.com/miroslaavi/functime).
- A separate third-party package, polars-tsfresh, released 0.1.1 on 12 January 2026; it is not the official tsfresh project — [PyPI RSS](https://pypi.org/rss/project/polars-tsfresh/releases.xml).

**feature-engine**
- Latest version 1.9.4, released 27 February 2026 (per a third-party download tracker) — [pepy.tech](https://pepy.tech/project/feature-engine). This matches the version pinned in this repository's `requirements.txt`.

### Inferences

- **The pattern in the evidence**: AutoFE shines when (a) the base model is weak at representing the needed interaction, (b) the dataset is large enough that selection noise is small relative to signal, and (c) someone has already done the domain-specific aggregations. OpenFE's IEEE-CIS win is a high-cardinality, many-column fraud dataset where cheap operator combinations (frequency counts, group-by statistics, ratios) matter; the BSD-FE, KnowFeat and TabPrep results show that on a broad suite the average effect is small or negative and the cost is high. Treat OpenFE/autofeat as an *idea generator*, not a final pipeline.
- **Why feature explosion overfits (first principles)**: if you generate *m* candidate features and keep whichever scores best on the same validation folds, you are performing *m* hypothesis tests. Under pure noise, the best-of-*m* validation gain grows roughly with the square root of 2 ln *m* times the score's standard error, so with 10,000 candidates a junk feature will look "significant" by chance. Protection: (1) select on inner folds and report on an untouched outer fold or a time-based hold-out; (2) require a paired improvement larger than about 2 standard errors across repeated folds; (3) cap the budget (TabPrep's evidence supports budgeted generation over generate-everything-then-select).
- **Featuretools for a PostgreSQL learner**: Deep Feature Synthesis (DFS) is essentially automated `GROUP BY` aggregation along foreign keys ("for each customer, mean/sum/count/max over their orders, and over the items in those orders"). Its one indispensable concept is `cutoff_time`: every feature for a row is computed only from data timestamped before that row's prediction time. That is the same discipline the learner must apply in SQL, so Featuretools is best used to *learn* the shape of relational features and then re-express the good ones as SQL views.
- **tsfresh for forecasting**: tsfresh computes hundreds of summary statistics per series window and runs per-feature hypothesis tests (with false-discovery-rate control) against the target. It suits *series-classification* or "summarise the last N days per entity" problems; for one-step-ahead forecasting, simple lags/rolling windows in SQL usually capture most of the value at a fraction of the cost.

#### Technique card: budgeted "generate then validate" (OpenFE-style) — not run (OpenFE not installed)
- **Why it works**: GBDTs split on one feature at a time, so a ratio or a group-relative value (price minus the group mean) can need many splits to approximate; supplying it directly turns many splits into one.
- **When to use**: medium-to-large datasets (tens of thousands of rows plus), many raw columns, a GBDT model, a reliable validation scheme.
- **When it fails or leaks**: small data (selection noise dominates), time-ordered data with random K-fold (future rows inform group statistics), memory blow-up with wide tables.
```python
# pip install openfe   (check the current release on PyPI first)
from openfe import OpenFE, transform
ofe = OpenFE()
candidates = ofe.fit(data=X_train, label=y_train, n_jobs=4)      # ranked list of feature definitions
X_train_fe, X_test_fe = transform(X_train, X_test, candidates[:30], n_jobs=4)  # keep a small budget
# Then re-validate the 30 on an outer fold / time hold-out the selection never saw.
```

#### Technique card: Featuretools DFS with cut-off times — not run
- **Why it works**: aggregating child tables (orders, payments, events) to the prediction grain (customer, order) converts a one-to-many relationship into fixed-width columns a model can use.
- **When to use**: star/snowflake schemas exported from PostgreSQL; to brainstorm which aggregations matter.
- **When it fails or leaks**: without `cutoff_time`, aggregations include events after the prediction moment (classic leakage); `max_depth>2` explodes the feature count.
```python
import featuretools as ft
es = ft.EntitySet("shop")
es = es.add_dataframe(dataframe_name="customers", dataframe=customers, index="customer_id")
es = es.add_dataframe(dataframe_name="orders", dataframe=orders, index="order_id", time_index="order_ts")
es = es.add_relationship("customers", "customer_id", "orders", "customer_id")
# cutoff_df: columns customer_id, time  (the moment each prediction is made)
fm, defs = ft.dfs(entityset=es, target_dataframe_name="customers", cutoff_time=cutoff_df,
                  agg_primitives=["mean", "sum", "count", "max", "num_unique"], max_depth=2)
```
The equivalent PostgreSQL pattern (not run; illustrative schema):
```sql
-- One row per (customer, prediction time); aggregate ONLY orders strictly before that time.
SELECT c.customer_id, c.pred_ts,
       COUNT(o.order_id)                         AS n_orders_before,
       AVG(o.amount)                             AS avg_amount_before,
       MAX(o.order_ts)                           AS last_order_ts,
       EXTRACT(EPOCH FROM c.pred_ts - MAX(o.order_ts))/86400 AS days_since_last_order
FROM   prediction_points c
LEFT JOIN orders o
       ON o.customer_id = c.customer_id
      AND o.order_ts   <  c.pred_ts              -- the cut-off: no future rows
GROUP BY c.customer_id, c.pred_ts;
```

#### Technique card: pruning an exploded candidate set with feature-engine — run
- **Why it works**: near-constant and highly collinear features add variance without information; dropping them before model-based selection makes later importance estimates more stable.
```python
from sklearn.pipeline import make_pipeline
from feature_engine.selection import DropConstantFeatures, SmartCorrelatedSelection
prune = make_pipeline(DropConstantFeatures(tol=0.98),
                      SmartCorrelatedSelection(threshold=0.95, selection_method="variance"))
X_train_kept = prune.fit_transform(X_train_numeric)   # fit on TRAIN only, then prune.transform(X_valid)
# On the synthetic test: 22 candidate columns -> 16 kept.
```

#### Technique card: tsfresh per-entity window features — not run
```python
from tsfresh import extract_features, select_features
from tsfresh.utilities.dataframe_functions import impute
# long_df: one row per (entity_id, ts, value), restricted to the window BEFORE each prediction time
X = extract_features(long_df, column_id="entity_id", column_sort="ts", column_value="value")
X = select_features(impute(X), y)    # per-feature tests with FDR control; run inside training folds only
```

### Gaps
- No rigorous, independent benchmark of **Featuretools** (DFS) on held-out data was found for 2024-2026; only an informal blog experiment.
- No 2024-2026 benchmark directly measured **held-out overfitting as a function of candidate-set size**; the overfitting argument above is first-principles, supported indirectly by TabPrep's "budgeted generation is as good as selection" finding.
- Current release versions of **Featuretools, tsfresh, OpenFE and autofeat** (as of December 2026) were not found in the search extracts; check PyPI before pinning. OpenFE's GitHub activity level in 2025-2026 was not established.
- The full TabArena per-dataset tables in TabPrep (which datasets AutoFE helped on) could not be read because arxiv.org was blocked.

---

## 2. LLM-assisted feature engineering: CAAFE (2023) and later work 2024-2026; practical workflows; risks

### Takeaway
LLMs are good at proposing *semantically sensible* features from column names and descriptions, and LLM-driven methods generally beat classic AutoFE in their authors' own benchmarks, but the gains reported by independent or broad benchmarks are modest, LLMs are biased towards trivially simple operators (addition, ratios) and under-use group-by aggregations, and benchmark results can be inflated by memorisation of public datasets. The safe workflow is "LLM proposes code and rationale; a deterministic, fold-respecting harness decides".

### Cited Findings

**CAAFE (Hollmann, Müller and Hutter; NeurIPS 2023) [peer-reviewed]**
- CAAFE uses an LLM to iteratively write Python feature-generation code from a dataset description, keeping features that improve validation performance; it improved performance on 11 of 14 datasets, raising mean ROC AUC from 0.798 to 0.822 — [CAAFE, arXiv 2305.03403](https://arxiv.org/pdf/2305.03403).
- The authors themselves warn that evaluation on established benchmarks "can be biased since a textual description of these benchmarks might have been used in the training of the LLM" — [CAAFE, arXiv 2305.03403](https://arxiv.org/pdf/2305.03403).

**Critical evidence 2024-2026**
- Küken, Purucker and Hutter (October 2024; NeurIPS 2024 Table Representation Learning workshop) [workshop paper]: across 27 tabular datasets and four LLMs, LLMs are "biased toward simple operators, such as addition, and can fail to utilize more complex operators, such as grouping followed by aggregations"; the study includes a memorisation test and compares operator frequencies against OpenFE — [arXiv 2410.17787](https://arxiv.org/abs/2410.17787); [NeurIPS 2024 workshop page](https://neurips.cc/virtual/2024/103120).
- In that study, GPT-4o-mini and Gemini-1.5-flash showed strong bias and a *negative* impact on performance, whereas the small open models Llama3.1-8B and Mistral-7B-v0.3 were less biased or negatively affected — [arXiv 2410.17787](https://arxiv.org/html/2410.17787v2).
- "Tabular Feature Discovery With Reasoning Type Exploration" (June 2025) [preprint]: on a 59-dataset benchmark the mean gain over the base model was modest for CAAFE; its ablation without reasoning prompts is "functionally equivalent to CAAFE" — [arXiv 2506.20357](https://arxiv.org/pdf/2506.20357).
- TabPrep (June 2026) notes that LLM-based AutoFE "raise[s] concerns about data leakage, hindering a fair evaluation", and its own protocol nests feature engineering inside inner folds using training data only — [TabPrep, arXiv 2606.02384](https://arxiv.org/pdf/2606.02384).
- LATTEArena (June 2026, Zhejiang University) [preprint]: an evaluation framework that decomposes 15 representative LLM-powered tabular FE ("LATTE") methods into a six-dimensional taxonomy and evaluates 24 configurations across 7 research questions, producing 17 empirical findings on accuracy, token cost and execution robustness, with more than 4,000 execution logs released — [arXiv 2606.09004](https://arxiv.org/html/2606.09004); [GitHub](https://github.com/goodenhak/LATTEArena). (The specific 17 findings could not be read; see Gaps.)
- A "multi-level diagnosis and evaluation" paper (September 2025) targets robustness of LLM tabular FE — [arXiv 2509.25207](https://arxiv.org/pdf/2509.25207) (contents not retrieved).

**Method papers claiming gains (self-reported)**
- FeatLLM, "Large Language Models Can Automatically Engineer Features for Few-Shot Tabular Learning" (2024) — [arXiv 2404.09491](https://arxiv.org/pdf/2404.09491).
- LLM-FE (March 2025) frames the LLM as an evolutionary optimiser over feature programs; its authors report it outperforms CAAFE and other baselines and "consistently lies on the Pareto frontier", with runtime similar to OCTree and substantially below CAAFE — [arXiv 2503.14434](https://arxiv.org/html/2503.14434v3). (Authors' own comparison.)
- Human-LLM collaborative FE (January 2026) reports LLM methods (CAAFE, OCTree and theirs) "generally outperform traditional automatic feature engineering methods such as OpenFE and AutoGluon" — [arXiv 2601.21060](https://arxiv.org/pdf/2601.21060v1). (Authors' own comparison.)
- A frozen-TFM paper (September 2026) reports an LLM-written feature pipeline around a frozen tabular foundation model improved 41 of 51 datasets, ten by more than 10% — [TabFM, arXiv 2609.37959](https://arxiv.org/pdf/2609.37959) (single search extract; not verified in full text).
- Other 2025-2026 variants: fine-tuning LLMs specifically for AutoFE — [OpenReview](https://openreview.net/pdf?id=FqbkgaMf8O); KnowFeat (knowledge-guided LLM agents) — [arXiv 2609.03529](https://arxiv.org/pdf/2609.03529); LLM genetic FE — [arXiv 2611.31277](https://arxiv.org/pdf/2611.31277).
- TabFSBench (January 2025) found LLM-based AutoFE can generate matching features under feature shift, improving robustness compared with mean imputation — [arXiv 2501.18935](https://arxiv.org/pdf/2501.18935).

**Practitioner evidence: LLM coding agents in competition**
- NVIDIA's Chris Deotte describes winning the March 2026 Kaggle Playground churn-prediction competition with three LLM agents (GPT-5.4 Pro, Gemini 3.1 Pro, Claude Opus 4.6) that produced over 600,000 lines of code and ran 850 experiments; the final solution was a four-level stack of 150 models, with agents handling EDA, baselines, feature engineering and ensembling under the Grandmaster playbook — [NVIDIA Technical Blog [vendor/practitioner]](https://developer.nvidia.com/blog/winning-a-kaggle-competition-with-generative-ai-assisted-coding/); [NVIDIA forum announcement](https://forums.developer.nvidia.com/t/winning-a-kaggle-competition-with-generative-ai-assisted-coding/368041).
- A third-party commentary frames this as an "experiment-volume game" in which agents plus GPUs raise iteration speed — [thelgtm.dev [aggregator]](https://thelgtm.dev/nvidias-latest-developer-pitch-is-simple-gpus-turn-kaggle-tricks-into-production-habits/).

### Inferences

- **What the LLM actually contributes**: world knowledge that maps column *names* to plausible mechanisms ("debt" and "income" suggest debt-to-income; "check-in date" and "booking date" suggest lead time). That is valuable precisely where a GBDT cannot discover the feature from data alone (small data, ratios spanning orders of magnitude). It contributes nothing where semantics are missing (anonymised columns `V1..V300`), and it tends to stop at row-wise arithmetic, missing the cross-row aggregations that Grandmasters find most powerful (Küken et al.). Prompt explicitly for group-by, lag and "relative to group" features.
- **Three distinct risks**:
  1. *Target leakage by construction*: an LLM, asked to "maximise AUC", may write code that touches the target or uses whole-dataset statistics (`df.groupby(k).target.transform("mean")` on all rows). Mitigation: never pass `y` into the generated function; execute it inside each training fold.
  2. *Temporal leakage*: proposals such as "customer's total lifetime spend" silently include the future. Mitigation: the harness computes features as of the prediction timestamp (SQL cut-off join above).
  3. *Hallucinated semantics / contamination*: the LLM may "know" the public dataset's answer (CAAFE's own caveat) or invent a meaning for a code column. Mitigation: evaluate on private data, require a written rationale per feature, and check it against a data dictionary.
- **Operational rule**: the LLM is a *proposal generator*; acceptance is a statistical decision made by code with a fixed validation protocol and a significance threshold. This mirrors CAAFE's design (generate, validate, keep or discard), and the multiple-testing argument from Section 1 applies: every accepted proposal costs a little validation-set "budget", so keep the time-based final hold-out untouched.
- **Privacy for a PostgreSQL learner**: send the LLM the schema, column descriptions and aggregate statistics, not raw rows, especially if the data are personal; this also reduces prompt size.

#### Technique card: CAAFE-style accept/reject harness — run
- **Why it works**: paired comparison on *identical* folds removes between-fold variance, so the test detects small real gains and rejects noise.
- **When to use**: any time a human or LLM proposes a feature.
- **When it fails or leaks**: random folds on time-ordered data (use `TimeSeriesSplit` or a date cut-off), features that read `y`, or re-using the final hold-out to decide.
```python
import numpy as np, lightgbm as lgb
from sklearn.model_selection import RepeatedKFold, cross_val_score

def fold_scores(X, y, seed=0):
    cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=seed)        # same splits every call
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, min_child_samples=10, n_jobs=2, verbose=-1)
    return -cross_val_score(m, X, y, cv=cv, scoring="neg_root_mean_squared_error")

def accept_feature(X, y, make_feature, z=2.0):
    """Paired test on identical folds. make_feature is a row-wise function of X only (never y)."""
    base = fold_scores(X, y)
    new  = fold_scores(X.assign(**{make_feature.__name__: make_feature(X)}), y)
    d = base - new                                        # positive = feature lowers RMSE
    return bool(d.mean() > z * d.std(ddof=1) / np.sqrt(len(d))), base.mean(), new.mean()

def debt_to_income(df): return df.debt / df.income        # an LLM-style proposal with a rationale
# Synthetic result (600 rows, target driven by the ratio): debt_to_income accepted (RMSE 0.393 -> 0.383);
# a pure-noise feature rejected (0.393 -> 0.394).
```
Note from testing: LightGBM's default threading oversubscribed a 4-core container and made the same code take more than two minutes; setting `n_jobs=2` cut it to about 9 seconds. Also notice how small the gain is even for the "true" ratio: a GBDT approximates a ratio reasonably well on its own, which is exactly why many LLM-proposed arithmetic features show modest benefit.

A prompt skeleton (not run) that counters the "too simple" bias:
```text
You are proposing features for a {classification|regression|forecasting} model predicting {target} at {prediction_time}.
Schema and descriptions: {column: type, meaning, units} ...   Summary statistics: {...}
Rules: (1) Use only information available strictly before {prediction_time}. (2) Never use the target column.
(3) Propose at least 3 GROUP-BY / window aggregation features (entity history, group-relative values),
    3 interaction or ratio features, and 2 date/time features. (4) For each, give: name, pandas or SQL code,
    and a one-sentence causal rationale. (5) Flag any proposal that might leak.
```

### Gaps
- The **17 findings of LATTEArena** (cost-effectiveness, robustness, which LLM/strategy works best) could not be read in full because arxiv.org was blocked; this is the most comprehensive 2026 evaluation and should be checked before finalising recommendations.
- No independent replication study of CAAFE/LLM-FE on *private* (uncontaminated) industrial data was found.
- No source quantified how often LLM-generated feature code contains leakage in practice; the risks above are documented qualitatively (CAAFE caveat, TabPrep concern) rather than measured.
- The NVIDIA agent-driven win is a single, vendor-authored playground case; synthetic Playground data may favour brute-force search more than real business data.

---

## 3. Tabular foundation models (TabPFN v2 and successors, TabICL, CARTE, TabSTAR, Mitra, LimiX): do they reduce the need for manual feature engineering? Limits

### Takeaway
Yes, partly. TFMs have moved from "small data only" (TabPFN v2: up to 10,000 samples and 500 features, Nature, January 2025) to TabPFN-2.5 (50,000 rows / 2,000 features, November 2025) and TabPFN-3 (up to about 1 million rows at 200 features on one H100, May 2026). A controlled 2026 study across 12 TabPFN/TabICL generations found the benefit of conventional feature engineering shrinks as models strengthen, with no feature family consistently positive for the latest models. But domain-specific, cross-row (relational/historical) features and related-data context still help, a competing 2026 paper (TabPrep) finds explicit feature engineering still lifts TFMs, and licences on recent TabPFN weights restrict commercial use.

### Cited Findings

**TabPFN v2 (Nature, 2025) [peer-reviewed]**
- Hollmann, Müller et al., "Accurate predictions on small data with a tabular foundation model", *Nature* 637, 319-326, published online 8 January 2025 — [PubMed](https://pubmed.ncbi.nlm.nih.gov/39780007/); [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/).
- The paper reports dominant performance for datasets with up to 10,000 samples and 500 features, outperforming previous methods "by a wide margin" with substantially less training time; it is trained on more than 100 million synthetic tasks and performs in-context learning — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/); [PubMed](https://pubmed.ncbi.nlm.nih.gov/39780007/).
- University of Freiburg press release: TabPFN needs only 50% of the data to match the previously best model's accuracy — [Uni Freiburg [press release]](https://uni-freiburg.de/en/new-ai-model-tabpfn-enables-faster-and-more-accurate-predictions-on-small-tabular-data-sets/).

**TabPFN-2.5 (November 2025) [vendor preprint]**
- Recommended maximum of 50,000 rows and 2,000 features; the row limit is soft, with strong results reported up to 100,000 training samples; per-estimator feature subsampling is capped at 500 features; compute scales roughly quadratically in rows — [arXiv 2511.08667](https://arxiv.org/pdf/2511.08667); [Prior Labs](https://priorlabs.ai/tabpfn-2).
- On an 80 GB H100, classification up to about 160k rows x 500 features and regression up to about 85k x 500 fitted in memory in exploratory runs; the model adds 64 learned "thinking" rows; Prior Labs introduced a distillation engine for lower-latency serving — [arXiv 2511.08667](https://arxiv.org/pdf/2511.08667).
- A fine-tuned-on-real-data variant (Real-TabPFN-2.5) is reported as stronger still; the comparison line in the headline figure is AutoGluon 1.4 "extreme" mode tuned for 4 hours, an ensemble that itself includes TabPFNv2 — [arXiv 2511.08667v2 HTML](https://arxiv.org/html/2511.08667v2).
- Licence: the report releases weights under the "TABPFN-2.5 License v1.0", described as permissive for research and internal evaluation; a third-party summary calls it non-commercial; Wikipedia states the *package* was relicensed under Apache 2.0 at version 9.0.0, which may not cover the weights — [arXiv 2511.08667](https://arxiv.org/pdf/2511.08667); [Wikipedia](https://en.wikipedia.org/wiki/TabPFN). (Sources conflict; check the model card.)

**TabPFN-3 (12 May 2026) and TabPFN-3.5 (2026) [vendor preprints]**
- TabPFN-3 was released on 12 May 2026 — [Wikipedia](https://en.wikipedia.org/wiki/TabPFN); [Prior Labs technical report](https://priorlabs.ai/technical-reports/tabpfn-3).
- A reduced KV cache and row-chunking let TabPFN-3 scale to 1 million rows on one H100; it is benchmarked along a "cell budget" frontier of 1M rows x 200 features, 100k x 2,000, or 1k x 20,000; it is up to 20x faster than TabPFN-2.5 and beats 8-hour-tuned GBDT baselines on datasets up to 1M training rows and 200 features; the authors note early feature compression can become a bottleneck when both rows and features are large — [TabPFN-3, arXiv 2605.13986](https://arxiv.org/pdf/2605.13986).
- TabPFN-3-Plus ("Thinking"), using test-time computation, significantly outperforms open TabPFN-3 on TabArena — [TabPFN-3 report HTML](https://arxiv.org/html/2605.13986v2).
- TabPFN-3.5: weights are under a licence permitting research and evaluation, but "the models, their derivatives, and their outputs cannot be used for commercial or production purposes"; Plus and Thinking variants are only in the commercial tier — [TabPFN-3.5, arXiv 2609.17895](https://arxiv.org/pdf/2609.17895). Wikipedia states weights from TabPFN-2.5 onwards are non-commercial — [Wikipedia](https://en.wikipedia.org/wiki/TabPFN).
- A TabPFN-2.6 version also exists (referenced as a baseline in TabPrep) — [TabPrep](https://arxiv.org/html/2606.02384).

**Other TFMs**
- TabICLv2 (February 2026) [preprint]: the authors claim it beats TabPFN-2.5, TabICL and LimiX on binary-classification accuracy and roughly ties RealTabPFN-2.5, with the best accuracy/compute trade-off among models tested including Mitra; it uses a column-embedding stage then row-wise attention, keeping large tables tractable, and is described as "open" — [arXiv 2602.11139](https://arxiv.org/html/2602.11139v1).
- Independent out-of-distribution study (July 2026) [preprint]: of nine models, TabICL and TabICLv2 achieved the highest OOD scores despite moderate in-distribution performance; Mitra showed the largest drop (sensitive to label shift); LimiX also fell below others OOD — [arXiv 2607.26000](https://arxiv.org/html/2607.26000v1).
- Mitra uses mixed synthetic priors (structural causal models plus tree ensembles); LimiX uses hierarchical SCMs; a Mitra-v2 technical report (September 2026) and LimiX-2M paper (June 2026) exist — [Mitra-v2, arXiv 2609.04540](https://arxiv.org/pdf/2609.04540); [LimiX-2M, arXiv 2606.04485](https://arxiv.org/pdf/2606.04485).
- A 19-dataset blog benchmark ranks LimiX-2 above TabICLv2, Mitra-v2 and TabPFN 3 and reports TabICLv2 latency of 3.1 s versus 111.9 s for LimiX-2 — [AIMultiple [aggregator, indicative only]](https://aimultiple.com/tabular-models).
- CARTE represents each row as a star-shaped graph keyed by column names using static (frozen) word embeddings; one summary puts its practical scale at roughly 2,000 samples. TabSTAR (NeurIPS 2025) converts every column, including the target, into templated text and fine-tunes an unfrozen text encoder end to end, reporting state-of-the-art results on text-inclusive classification benchmarks against GBDTs and other TFMs — [TabSTAR, arXiv 2505.18125](https://arxiv.org/html/2505.18125); [paper notes on TabSTAR vs TabPFN-v2](https://github.com/zhaoyang97/Paper-Notes-en/blob/main/docs/NeurIPS2025/self_supervised/tabstar_a_tabular_foundation_model_for_tabular_data_with_text_fields.md).
- Critical review (MDPI *Machine Learning and Knowledge Extraction*, 2026) [peer-reviewed narrative review]: 98 studies retained from 961 screened; amortised in-context prediction "now works", but independent evidence on generalisation, calibration, robustness and fairness lags behind benchmark claims; TFMs tend to trade calibration/conformal coverage against accuracy relative to GBDTs — [MDPI 2504-4990/8/8/244](https://www.mdpi.com/2504-4990/8/8/244).

**Do TFMs still need feature engineering? (direct 2026 evidence)**
- "Do Tabular Foundation Models Still Need Feature Engineering?" (September 2026) [preprint]: across 12 generations of TabPFN and TabICL on 13 TabArena datasets, the benefit of conventional feature engineering decreases as models get stronger; for the latest models no evaluated feature family yields a consistently positive aggregate effect; a transformation can help one dataset and hurt another; adding in-context rows from related datasets still improved performance; the TabPrep pipeline's median effects were negative in all four settings tested — [arXiv 2609.13202](https://arxiv.org/html/2609.13202).
- TabPrep (June 2026) [preprint] reaches a more positive conclusion: integrated into the TabArena protocol it raises peak performance and improves tree, neural, linear and foundation models, "in some cases more than model-side innovations"; TabPFN-2.5 + TabPrep beats TabPFN-2.6 and TabICLv2; gains are smaller for models already strong without FE; even NNs and TFMs benefit from explicit arithmetic-interaction features — [arXiv 2606.02384](https://arxiv.org/abs/2606.02384); [HTML](https://arxiv.org/html/2606.02384).
- An independent review of TabPrep notes its choice of three structural patterns lacks visible justification — [Pith review](https://pith.science/paper/2606.02384).
- Practitioner view: within-row arithmetic looks redundant for TabPFN, while cross-row aggregates can still pay off — [The Tabular Guy, Substack [practitioner]](https://thetabularguy.substack.com/p/feature-engineering-is-not-dead-for).

**Time-series forecasting with a TFM**
- TabPFN-TS (January 2025; NeurIPS 2024 TRL and TSALM workshops) treats forecasting as tabular regression over timestamp-derived features and originally did "not rely on lagged or auto-regressive features (e.g., moving averages and lag terms)"; it reported top rank on the GIFT-Eval leaderboard (23 datasets, 97 tasks) at the time — [arXiv 2501.02945](https://arxiv.org/pdf/2501.02945); [GitHub](https://github.com/PriorLabs/tabpfn-time-series).
- The current package (v1.3.0+) uses TabPFN-3.5 by default and adds a `KnownCovariateLagFeature` (lag 1, seasonal lag, trailing one-season mean) for *known* covariates only; horizon rows never read target values — [tabpfn-time-series GitHub](https://github.com/PriorLabs/tabpfn-time-series).
- Later independent comparisons ran TabPFN-TS as a competitor rather than the top model; heat-load forecasting evaluations against Chronos-2 exist (August 2026) — [arXiv 2608.20024](https://arxiv.org/html/2608.20024v1); [Chronos-2/TabPFN-TS covariate study](https://arxiv.org/pdf/2605.12200).

### Inferences

- **Why TFMs reduce the need for *some* feature engineering (first principles)**: a TFM is pre-trained to perform Bayesian-style prediction across millions of synthetic data-generating processes that include non-linear transformations, interactions and noise features. At inference it attends across all training rows and columns, so monotone transforms (log, rank), simple interactions and scaling are, in effect, already "in its prior". Row-wise arithmetic you add is therefore often redundant, matching the 2026 controlled study.
- **Why they do *not* remove it**: a TFM only sees the single flat table you give it. It cannot invent information that lives in *other rows of other tables* (a customer's last-90-day order count, a product's historical return rate), nor respect time ordering on its own. Relational aggregation from PostgreSQL, as-of joins, lags and domain knowledge remain the learner's job, and are also exactly the features LLMs under-propose.
- **Practical decision rule (December 2026)**: for under ~50k rows and under ~2k features, a TFM is a strong *baseline* to run before heavy feature engineering, because it tells you how much signal is in the raw table; if a GBDT with your engineered features cannot beat it, your features add little. Above ~1M rows, or where commercial deployment is required and the licence forbids it, GBDTs remain the default. Check calibration if probabilities matter (critical review).
- **Leakage note specific to TFMs**: because "fit" is just storing the context, any preprocessing fitted on train+test (target encoding, scaling, PCA) leaks exactly as with other models; keep preprocessing inside folds.

#### Technique card: TFM as a "signal ceiling" baseline — not run (tabpfn not installed)
- **When to use**: small/medium tables; quick check before investing in feature engineering.
- **When it fails**: >1M rows; many classes (verify current limits); time-dependent data evaluated with random splits; commercial use under a non-commercial licence.
```python
# pip install tabpfn    (check licence of the weights you download; GPU strongly recommended)
from tabpfn import TabPFNClassifier
from sklearn.metrics import roc_auc_score
clf = TabPFNClassifier()                    # no hyperparameter tuning needed for a baseline
clf.fit(X_train, y_train)                   # "fit" stores the context set
print(roc_auc_score(y_valid, clf.predict_proba(X_valid)[:, 1]))
# Compare: LightGBM on raw features vs LightGBM on engineered features vs TabPFN on raw features.
```

### Gaps
- The **maximum number of classes** supported by TabPFN v2/2.5/3 (the v2 paper is commonly cited as 10 classes) was not confirmed in this session's sources.
- The exact **licence text of TabPFN-3 weights** was not found; sources agree that 2.5 and 3.5 weights restrict commercial/production use but differ in wording.
- No independent (non-vendor) benchmark of TabPFN-3 on >100k-row datasets was found; the 1M-row claims are vendor-reported.
- CARTE's original paper (Kim et al., ICML 2024) was not retrieved directly; the 2,000-sample scale figure comes from a summary.
- "TabRepo" (a repository of precomputed model predictions used for ensembling studies) was not covered by any retrieved source in this session.

---

## 4. GBDTs versus deep learning on tabular data (Grinsztajn et al. 2022 to TabArena 2025-2026) and implications for feature-engineering choices

### Takeaway
The 2022 consensus ("trees beat neural nets on medium-sized tabular data") has been revised: TabArena (NeurIPS 2025) found that with post-hoc ensembling, deep learning models match or surpass GBDTs, TFMs excel on small datasets, and the top group of statistically indistinguishable models always contains at least one GBDT and one deep model. Feature-engineering choices should follow the model: GBDTs need group-relative, ratio and aggregation features but are robust to junk columns; neural nets need clean, scaled, low-noise inputs; TFMs need cross-row/relational context more than row-wise arithmetic.

### Cited Findings
- Grinsztajn, Oyallon and Varoquaux (NeurIPS 2022 Datasets and Benchmarks) [peer-reviewed]: on 45 datasets with hyperparameter tuning, tree-based models remained state of the art on medium-sized data (~10k samples) even ignoring their speed advantage — [arXiv 2207.08815](https://arxiv.org/abs/2207.08815); [NeurIPS 2022 paper](https://papers.nips.cc/paper_files/paper/2022/file/0378c7692da36807bdec87ab043cdadc-Paper-Datasets_and_Benchmarks.pdf).
- Their mechanistic findings: neural networks struggle to learn irregular target functions; MLP-like networks are hurt much more than trees by uninformative features; and neural nets' rotation invariance is harmful (randomly rotating the data reverses the performance order), so tabular models should be robust to uninformative features, preserve data orientation and learn irregular functions easily; the gap is not mainly due to categorical features and does not vanish with tuning — [arXiv 2207.08815](https://ar5iv.labs.arxiv.org/html/2207.08815); [NeurIPS poster](https://nips.cc/virtual/2022/poster/55627).
- TabArena (NeurIPS 2025 Datasets and Benchmarks; arXiv June 2025) [peer-reviewed]: the first "living" tabular benchmark with maintenance protocols and a public leaderboard; 51 datasets curated from 1,053 candidates; 16 models evaluated — [arXiv 2506.16791 (alphaXiv)](https://www.alphaxiv.org/abs/2506.16791v1); [NeurIPS 2025 paper](https://papers.neurips.cc/paper_files/paper/2025/file/1697e3fb412da11dc9488249f9e7bbc9-Paper-Datasets_and_Benchmarks_Track.pdf).
- TabArena findings: under post-hoc ensembling, deep learning models match or surpass GBDTs; TFMs excel on small datasets; there is always a group of statistically indistinguishable top models containing at least one deep learning model and one GBDT, and, when applicable, TabPFNv2 and TabICL — [TabArena paper](https://papers.neurips.cc/paper_files/paper/2025/file/1697e3fb412da11dc9488249f9e7bbc9-Paper-Datasets_and_Benchmarks_Track.pdf); [paper note](https://en.papernotes.org/NeurIPS2025/self_supervised/tabarena_a_living_benchmark_for_machine_learning_on_tabular_data/).
- Current leaderboard (late 2026, aggregator): the top four single models are all TFMs, with the best GBDT configuration about 240 Elo lower — [CodeSOTA [aggregator; verify on the official leaderboard]](https://www.codesota.com/tasks/tabular-ml).
- TabPrep (June 2026) argues there is a "feature engineering gap" in tabular benchmarks: TabArena-style benchmarks evaluate models on raw features, and adding a modest, leakage-safe FE stage improves all model families, sometimes more than model innovations — [arXiv 2606.02384](https://arxiv.org/abs/2606.02384).

### Inferences
- **Why trees and nets want different features (first principles)**:
  - A tree splits on one column at a time with axis-aligned thresholds. It is invariant to monotone transforms (log, rank, scaling do nothing), ignores useless columns well, and copes with irregular step-like relationships, but it is inefficient at representing *sums, ratios, differences and group-relative quantities*, which need many splits. So for GBDTs, engineer ratios, differences, "value minus group mean", counts/frequencies, target encodings and historical aggregates; do not bother with scaling or log transforms.
  - An MLP learns smooth functions of linear combinations of all inputs, so it is sensitive to scale, skew and noise columns (Grinsztajn). For neural nets, engineer *less* but *clean* more: quantile/standard scaling, log of skewed counts, embeddings for categories, and aggressive removal of uninformative columns.
  - A TFM is closest to "Bayesian inference over a prior of data-generating processes": row-wise transforms matter least; cross-row context matters most (Section 3).
- **Benchmark implication for the learner**: most public benchmarks (Grinsztajn, TabArena) compare models on *already-flattened* tables. Real PostgreSQL problems are relational and temporal, so the largest gains typically come from building the flat table well (aggregations with cut-offs), which none of these benchmarks measure. Treat model rankings as a guide to the *final* modelling step, not as evidence that feature engineering is obsolete.
- **Ensembling interacts with FE**: TabArena's "deep learning matches GBDTs under post-hoc ensembling" means diversity matters; models trained on *different feature views* (raw for TFM, engineered for GBDT) ensemble well, which is also standard Grandmaster practice (Section 5).

### Gaps
- Exact TabArena Elo numbers and per-model ranks (official leaderboard, December 2026) could not be read directly; only the paper's qualitative findings and an aggregator's summary were available.
- No 2024-2026 benchmark was found that evaluates models on *relational/multi-table* data end to end (e.g. directly from a database schema); relational benchmarks such as RelBench were outside the retrieved sources.
- TabRepo and the TabZilla benchmark (McElfresh et al., 2023) were not retrieved in this session.

---

## 5. Kaggle Grandmaster practice: group-by aggregations at scale, target encoding, GPU acceleration (cuDF/cuML), generating thousands of features then selecting; Polars

### Takeaway
The best-documented Grandmaster recipe (NVIDIA, 2025-2026) is: fast experimentation plus careful validation; generate very many `groupby(COL1)[COL2].agg(STAT)` features (Chris Deotte generated more than 10,000 and kept the best 500 to win the February 2025 Backpack Prices competition); use out-of-fold target encoding; select by validation; ensemble/stack diverse models; and use GPUs (cuDF-pandas, cuML) so this search takes days rather than months. In 2026 the same loop is increasingly driven by LLM coding agents. Polars is the CPU-side equivalent for fast group-by/window features.

### Cited Findings
- "The Kaggle Grandmasters Playbook: 7 Battle-Tested Modeling Techniques for Tabular Data" (NVIDIA Technical Blog, September 2025) names fast experimentation and careful validation as its two core principles; its techniques include smarter EDA, diverse baselines, large-scale feature engineering, ensembling (hill climbing / stacking), pseudo-labelling and final-model strengthening — [NVIDIA blog [vendor/practitioner]](https://developer.nvidia.com/blog/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data/); [daily.dev summary [aggregator]](https://app.daily.dev/posts/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data-l9wf9m7oo).
- The playbook credits large-scale feature engineering with first places in the Kaggle Backpack and Insurance competitions, and says cuDF makes group-by, aggregation and encoding fast enough to "generate and test thousands of new features in days instead of months" — [NVIDIA blog](https://developer.nvidia.com/blog/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data/).
- Chris Deotte (NVIDIA): cuDF-pandas let him generate and test more than 10,000 engineered features for the February 2025 Playground competition (Backpack Prices, playground-series-s5e2); the best 500 "significantly boosted" his XGBoost model's accuracy, securing first place — [NVIDIA blog: Grandmaster Pro Tip, feature engineering with cuDF-pandas](https://developer.nvidia.com/blog/grandmaster-pro-tip-winning-first-place-in-kaggle-competition-with-feature-engineering-using-nvidia-cudf-pandas); [Kaggle write-up](https://www.kaggle.com/competitions/playground-series-s5e2/writeups/chris-deotte-1st-place-single-model-feature-engine).
- He describes group-by aggregation as "the most powerful feature engineering technique", in the form `groupby(COL1)[COL2].agg(STAT)`, exploring thousands of (COL1, COL2, STAT) combinations; examples include histogram bins and quantiles of Price grouped by weight capacity, and a mean-price feature from the original (pre-synthetic) dataset that a commenter likened to real-world MSRP influence — [NVIDIA blog](https://developer.nvidia.com/blog/grandmaster-pro-tip-winning-first-place-in-kaggle-competition-with-feature-engineering-using-nvidia-cudf-pandas); [Kaggle notebook "First Place - Single Model - [LB 38.81]"](https://www.kaggle.com/code/cdeotte/first-place-single-model-lb-38-81).
- That notebook used RAPIDS 25.02 with GPU XGBoost and ran for 1 h 47 min on Kaggle's 2x T4 GPUs — [Kaggle notebook](https://www.kaggle.com/code/cdeotte/first-place-single-model-lb-38-81).
- A June 2025 Playground first place (s5e6) was written up as "Fast GPU Experimentation with RAPIDS cuDF cuML" — [Kaggle write-up](https://www.kaggle.com/competitions/playground-series-s5e6/writeups/chris-deotte-1st-place-fast-gpu-experimentation-wi).
- An ACM KDD 2025 hands-on tutorial by NVIDIA uses cuDF and cuML to accelerate the feature-search loop — [NVIDIA-Merlin GitHub](https://github.com/NVIDIA-Merlin/publications/tree/main/tutorials/KDD2025tutorial).
- March 2026: LLM agents ran 850 experiments and produced a 150-model, four-level stack to win a Playground churn competition — [NVIDIA blog](https://developer.nvidia.com/blog/winning-a-kaggle-competition-with-generative-ai-assisted-coding/).
- Polars: Rust Polars 0.54.4 was published 4 June 2026 (the Python package uses its own version numbering) — [Zenodo](https://zenodo.org/records/20539346). Polars-native AutoFE helpers exist (e.g. polarsmith, "automated feature engineering in one function, 100% Polars-native") — [PyPI polarsmith](https://pypi.org/project/polarsmith/).

### Inferences
- **Why group-by aggregation is so powerful (first principles)**: a row's raw value is often only meaningful *relative to its peers*. "£80 backpack" says little; "£80 when backpacks of this weight capacity average £55" says a lot. `groupby(k)[c].agg(stat)` estimates the conditional distribution of `c` given `k` (mean, spread, quantiles, counts) and attaches it to each row; the model can then learn deviations from the group norm with a single split instead of reconstructing the group effect from scratch. Counts (`size`, `nunique`) also act as frequency/popularity encodings.
- **Why it can leak or overfit**: (1) if `c` is the target, a group mean of the target is target encoding, and computing it on all rows leaks the row's own label, so it must be out-of-fold; (2) on time-ordered data, group statistics must use only past rows; (3) with 10,000 candidates, selection noise is serious (Section 1), so Deotte-style search is credible mainly with large data and a trustworthy CV that matches the leaderboard. Note that Playground datasets are synthetic and large, which favours brute-force search more than small business datasets do.
- **Target encoding (first principles)**: replace a category by a shrunken estimate of the target mean for that category: `(n_k * mean_k + m * global_mean) / (n_k + m)`. Shrinkage (`m`) pulls rare categories towards the global mean, preventing a category seen twice from receiving an extreme value. scikit-learn's `TargetEncoder.fit_transform` cross-fits (each row is encoded using the other folds), which is exactly the out-of-fold discipline Grandmasters use.
- **PostgreSQL first, Python second**: many group-by features are cheapest as SQL window functions (`AVG(price) OVER (PARTITION BY weight_bucket)`), but *fold-respecting* statistics must be fitted on training rows only, which is awkward in SQL; a good split is: SQL for historical/as-of aggregates (naturally leakage-safe with time predicates), Python for cross-sectional group statistics and target encoding inside CV folds.
- **GPU or not**: cuDF-pandas accelerates unchanged pandas code (`python -m cudf.pandas script.py`, or `%load_ext cudf.pandas` in Jupyter); it matters when you are generating thousands of candidates on millions of rows. For a learner on a laptop with a PostgreSQL extract of modest size, Polars on CPU is usually sufficient.

#### Technique card: fold-safe group-by feature generator — run (pandas)
```python
import itertools
def groupby_feats(train, valid, keys, cols, stats=("mean", "std", "count", "nunique")):
    """Statistics are estimated on TRAIN only and mapped onto VALID (no peeking)."""
    out_tr, out_va = train.copy(), valid.copy()
    for k, c, s in itertools.product(keys, cols, stats):
        if k == c:
            continue
        m = train.groupby(k)[c].agg(s)
        name = f"{c}_{s}_by_{k}"
        out_tr[name] = train[k].map(m)
        out_va[name] = valid[k].map(m)
        # Optional: deviation from group norm, often the most useful form
        if s == "mean":
            out_tr[f"{c}_minus_{name}"] = train[c] - out_tr[name]
            out_va[f"{c}_minus_{name}"] = valid[c] - out_va[name]
    return out_tr, out_va
# Synthetic tests: without the deviation lines, 3 keys x 2 numeric columns x 4 stats -> 20 new features;
# with them, 2 keys x 2 columns (3 valid pairs) -> 12 stats + 3 deviations = 15 features, no NaNs on the valid fold.
# (Unseen categories in VALID would map to NaN; LightGBM handles NaN, other models need imputation.)
```
Caveat: the training-fold rows' own values contribute to the training-fold group statistics, so train-fold features are slightly optimistic versus valid-fold ones; for statistics of the *target* always use out-of-fold estimates (next card).

#### Technique card: out-of-fold target encoding inside a pipeline — run
```python
from sklearn.preprocessing import TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, cross_val_score
import lightgbm as lgb
pre = ColumnTransformer([("te", TargetEncoder(target_type="continuous", smooth="auto", random_state=0), cat_cols)],
                        remainder="passthrough")
pipe = make_pipeline(pre, lgb.LGBMRegressor(n_estimators=200, verbose=-1))
rmse = -cross_val_score(pipe, X[cat_cols + num_cols], y, cv=KFold(5, shuffle=True, random_state=0),
                        scoring="neg_root_mean_squared_error").mean()
# TargetEncoder.fit_transform cross-fits internally (cv=5 by default); .transform uses the full-train fit.
```

#### Technique card: the same features in Polars and in PostgreSQL — not run
```python
import polars as pl
# Read straight from PostgreSQL (needs connectorx or ADBC installed):
# df = pl.read_database_uri("SELECT * FROM orders", uri="postgresql://user@host/db")
stats = (train.group_by("weight_bucket")
              .agg(pl.col("price").mean().alias("price_mean_by_wb"),
                   pl.col("price").std().alias("price_std_by_wb"),
                   pl.len().alias("n_by_wb")))
valid_fe = valid.join(stats, on="weight_bucket", how="left") \
                .with_columns((pl.col("price") - pl.col("price_mean_by_wb")).alias("price_dev_wb"))
# Within one frame (exploration only, not fold-safe): pl.col("price").mean().over("weight_bucket")
```
```sql
-- Historical (as-of) group statistics: leakage-safe because the frame ends before the current row.
-- PostgreSQL 11+ supports RANGE frames with interval offsets.
SELECT order_id, customer_id, order_ts, amount,
       AVG(amount)  OVER w90 AS cust_avg_amount_prev_90d,
       COUNT(*)     OVER w90 AS cust_n_orders_prev_90d
FROM   orders
WINDOW w90 AS (PARTITION BY customer_id ORDER BY order_ts
               RANGE BETWEEN INTERVAL '90 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING);
```

### Gaps
- The full text of the NVIDIA playbook (all seven techniques with code) could not be fetched; the list above comes from search extracts and an aggregator summary.
- The "10,000 features / best 500" figures are Deotte's own and were not independently verified; the selection method used to choose the 500 was not retrieved.
- No independent benchmark quantifying Polars versus pandas versus cuDF speed for feature-engineering workloads (2025-2026) was retrieved.
- The Insurance competition write-up referenced by the playbook was not retrieved.

---

## 6. Embedding features from text columns (sentence-embedding models) and dimensionality reduction (PCA/UMAP) as features

### Takeaway
For genuine free text, pre-trained sentence embeddings compressed with PCA are a cheap, robust way to give a GBDT access to meaning; 2025 text-aware TFMs (TabSTAR) go further by fine-tuning the text encoder end to end. But a 2026 benchmark (STRABLE) finds most real-world string columns are short and repetitive (categories in disguise), where modular pipelines beat end-to-end string-tabular architectures, so try categorical/target encoding first and reserve embeddings for real prose. Evidence on UMAP-as-features is thin.

### Cited Findings
- STRABLE (May 2026) [preprint] argues real-world string columns are mostly short and repetitive rather than free text, and that modular pipelines outperform end-to-end string-tabular architectures — [arXiv 2605.12292](https://arxiv.org/pdf/2605.12292v1).
- TabSTAR (NeurIPS 2025) tokenises and pools each templated column string into an embedding with an *unfrozen* text encoder and reports state-of-the-art results on text-inclusive classification benchmarks, outperforming GBDTs and TabPFN-v2 there; code is public — [arXiv 2505.18125](https://arxiv.org/pdf/2505.18125); [paper notes](https://github.com/zhaoyang97/Paper-Notes-en/blob/main/docs/NeurIPS2025/self_supervised/tabstar_a_tabular_foundation_model_for_tabular_data_with_text_fields.md).
- CARTE, by contrast, uses static word embeddings of column names and values without fine-tuning — [TabSTAR, arXiv 2505.18125](https://arxiv.org/html/2505.18125).
- TabPFN-2.5 caps per-estimator feature subsampling at 500 features, so raw 384- or 768-dimensional embeddings consume most of a TFM's feature budget — [arXiv 2511.08667](https://arxiv.org/pdf/2511.08667).
- Grinsztajn et al. (2022) showed MLP-like models are hurt by many uninformative features — [arXiv 2207.08815](https://arxiv.org/abs/2207.08815) — which bears on dumping hundreds of raw embedding dimensions into a model.

### Inferences
- **Why sentence embeddings work (first principles)**: a sentence-embedding model maps text to a vector where semantically similar texts are close. Directions in that space correspond to topics/sentiment, so a GBDT can split on "how complaint-like is this review" without you hand-coding keywords. PCA keeps the few directions of largest variance, which removes noise dimensions (helpful given the Grinsztajn finding and TFM feature caps) and makes the features more tree-friendly.
- **When to use**: product descriptions, support-ticket text, reviews (for example, the review comments in an e-commerce schema), free-text notes; enough rows to estimate the link from embedding to target.
- **When it fails or leaks**: (1) short repetitive strings (city names, status codes): treat as categorical (STRABLE); (2) PCA/UMAP fitted on train+test leaks distribution information, so fit on training folds only; (3) text written *after* the outcome (a review written after a late delivery, used to predict late delivery) is temporal leakage, and the most common real-world embedding leak; (4) UMAP is stochastic and non-parametric, its features shift between runs and new points are placed approximately, so it is risky in production; prefer PCA (or the raw embedding with a small k) for features and use UMAP for visualisation.
- **Alternatives to raw PCA**: cluster the embeddings (k-means on training data) and use cluster id / distance-to-centroid features; or compute cosine similarity to a few hand-written "prototype" texts ("item arrived damaged"), which gives interpretable, low-dimensional features.

#### Technique card: sentence embeddings, then PCA inside the training fold — PCA part run on a simulated 384-dimensional matrix; embedding part not run
```python
# pip install sentence-transformers   (downloads a model on first use)
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
enc = SentenceTransformer("all-MiniLM-L6-v2")                 # 384-dimensional embeddings
E_tr = enc.encode(train_text.fillna("").tolist(), batch_size=256, normalize_embeddings=True)
E_va = enc.encode(valid_text.fillna("").tolist(), batch_size=256, normalize_embeddings=True)
pca = PCA(n_components=16, random_state=0).fit(E_tr)          # fit on TRAIN only
X_tr_text, X_va_text = pca.transform(E_tr), pca.transform(E_va)   # 16 dense features per row
# Tested: PCA(16) on a simulated 4000 x 384 matrix -> (800, 16) valid-fold features.
```
PostgreSQL note (not run): if the database has the `pgvector` extension, embeddings can be stored in a `vector(384)` column and nearest-neighbour features (for example "mean target of the 10 most similar *past* tickets") computed in SQL, which must still respect a time cut-off.

### Gaps
- Grinsztajn, Oyallon, Kim and Varoquaux's 2023 study on when larger language models are better for vectorising string entries in tables was not surfaced by this session's searches, so no peer-reviewed numbers on sentence-embedding versus simpler string encoders (e.g. skrub's encoders) are cited here.
- No 2024-2026 benchmark specifically evaluating **UMAP or PCA outputs as model features** (as opposed to visualisation) was found; the UMAP cautions above are first-principles.
- Which sentence-embedding model is best for tabular feature use in late 2026 was not established; `all-MiniLM-L6-v2` is used only as a small, widely available example.
