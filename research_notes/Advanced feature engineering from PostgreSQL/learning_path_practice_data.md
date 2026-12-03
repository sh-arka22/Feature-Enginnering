# Learning path, learning methods and practice data for a 30-day feature-engineering programme (PostgreSQL → Python)

> Research notes, 3 December 2026. British English.
> **Method and access caveat.** Web search worked throughout. Direct page fetches were blocked by this session's network policy for bookdown.org, kaggle.com, otexts.com, feaz-book.com, trainindata.com, scikit-learn.org, openml.org, huggingface.co, jse.amstat.org and unb.ca, and the GitHub REST API was not enabled. `raw.githubusercontent.com` and `pypi.org` **were** reachable, so GitHub-hosted dataset mirrors and READMEs were downloaded and checked directly, and library versions were read from PyPI's JSON API on 3 Dec 2026. Anything marked **(verified locally)** was downloaded and counted in this session. Anything that rests on a single secondary source is flagged.

---

## 1. Which books, courses and free resources should the learner use, in what order, and which chapters map to which skills?

### Takeaway
The best combination for 2026 is: start with **Kaggle Learn Feature Engineering** (about 5 hours, free) for a quick tour, then use **Kuhn & Johnson's *Feature Engineering and Selection*** (free online, R, 2019) to learn *why* each technique works and how to validate it, and use **Galli's *Python Feature Engineering Cookbook*, 3rd edition (Packt, August 2024)** plus Feature-engine 1.9.x as the hands-on Python reference. **Hvitfeldt's *Feature Engineering A–Z*** (free, R and Python, still being written) is a technique-by-technique encyclopaedia. **Forecasting: Principles and Practice**, either fpp3 (R) or the 2025/2026 Python edition built on Nixtla's libraries, covers time-series features and time-aware validation. Zheng & Casari (O'Reilly, 2018) is still the best short book for intuition, but its code is older.

### Cited Findings

**Kuhn & Johnson, *Feature Engineering and Selection: A Practical Approach for Predictive Models* (Chapman & Hall/CRC, 2019)**
- The tidymodels site describes it as covering "techniques for finding good representations of features and an optimal subset of them". All worked examples are in R, and "the complete contents of the book are also available for free online" — [tidymodels.org/books/fes](https://www.tidymodels.org/books/fes)
- The online edition is at bookdown.org/max/FES, and the code and data sets are in the `topepo/FES` GitHub repository. The README says "there is no code for chapter 10" — [topepo/FES README (raw, verified locally)](https://raw.githubusercontent.com/topepo/FES/master/README.md)
- The book has 12 chapters. Search results list these titles in order: Introduction; A Review of the Predictive Modeling Process; Exploratory Visualizations; Encoding Categorical Predictors; Engineering Numeric Predictors; Detecting Interaction Effects; Handling Missing Data; Working with Profile Data; Feature Selection Overview; Greedy Search Methods; Global Search Methods — [tidymodels.org/books/fes](https://www.tidymodels.org/books/fes); [Machine Learning Mastery review](https://machinelearningmastery.com/feature-engineering-and-selection-book-review/)
- The print date is 2019 in reviews and library records. A bookseller lists a June 2021 paperback (ISBN 9781032090856) — [Routledge](https://www.routledge.com/Feature-Engineering-and-Selection-A-Practical-Approach-for-Predictive-Models/Kuhn-Johnson/p/book/9781032090856); [TUM library record](https://search.ub.tum.de/vufind/Record/DE-604.BV047404212?lng=en)

**Zheng & Casari, *Feature Engineering for Machine Learning* (O'Reilly, April 2018)**
- Chapter 2, "Fancy Tricks with Simple Numbers", covers quantisation/binning, log transforms and power transforms. Chapter 5, "Categorical Variables: Counting Eggs in the Age of Robotic Chickens", covers one-hot and dummy coding, feature hashing and bin counting. Other parts of the book cover PCA, k-means featurisation and image features — [O'Reilly catalogue](https://www.oreilly.com/library/view/feature-engineering-for/9781491953235/); [Göttingen library record](https://library.informatik.uni-goettingen.de/book/1637747594?page=11)

**Soledad Galli, *Python Feature Engineering Cookbook*, 3rd edition (Packt, August 2024, 396 pp., ISBN 9781835883587)**
- It is aimed at intermediate to advanced readers. It uses pandas, scikit-learn and Galli's open-source Feature-engine library. The 3rd edition adds recipes for transactional data, time-series data and text — [Packt product page](https://www.packtpub.com/en-US/product/python-feature-engineering-cookbook-third-edition-9781835883587); [O'Reilly preface](https://www.oreilly.com/library/view/python-feature-engineering/9781835883587/B22396_Preface.xhtml)
- The confirmed chapter order starts: Imputing Missing Data; Encoding Categorical Variables; Transforming Numerical Variables; Performing Variable Discretization; Working with Outliers; Extracting Features from Date and Time Variables — [Packt "What this book covers"](https://packtpub.com/en-at/product/python-feature-engineering-cookbook-third-edition-9781835883587/chapter/preface-pref/section/what-this-book-covers-preflvl1sec03)
- The 2nd edition (ISBN 9781804611302) has a different imputation chapter, so it is superseded by the 3rd — [Packt 2nd-edition preface](https://subscription.packtpub.com/book/data/9781804611302/pref/preflvl1sec03/B18894_02.xhtml)

**Galli's courses (Train in Data)**
- *Feature Engineering for Time Series Forecasting* is co-taught with Kishan Manani. It covers lag, window and seasonal features and "how to avoid data leakage and look-ahead bias". Listed prices differ between pages ($33.99 and $49.99) — [Train in Data course page](https://www.trainindata.com/courses/1736587); [Teachable listing](https://trainindata.teachable.com/p/feature-engineering-for-forecasting)
- *Feature Engineering for Machine Learning* covers imputation, encoding, discretisation, datetime and outliers ($37.99). *Feature Selection for Machine Learning* covers filter, wrapper and embedded methods, RFE and feature shuffling — [Train in Data author catalogue](https://www.trainindata.com/courses/author/1345560)

**Kaggle Learn: Feature Engineering (free)**
- There are six lessons: What Is Feature Engineering; Mutual Information; Creating Features; Clustering With K-Means; Principal Component Analysis; Target Encoding. There is also a "Feature Engineering for House Prices" exercise. Class Central estimates about 5 hours — [Kaggle Learn](https://www.kaggle.com/learn/feature-engineering); [Class Central](https://www.classcentral.com/course/feature-engineering-74253)
- The Mutual Information lesson uses scikit-learn's `mutual_info_regression` and `mutual_info_classif`. The target-encoding lesson covers smoothing — [Class Central](https://www.classcentral.com/course/feature-engineering-74253); [Junfan Zhu course notes (secondary)](https://junfanz1.github.io/blog/course%20notes%20series/Kaggle-Course-Notes/)

**Emil Hvitfeldt, *Feature Engineering A–Z* (free online at feaz-book.com)**
- Examples are in both R and Python. The author says no AI was used to generate prose or code — [feature-engineering-az README (raw, verified locally)](https://raw.githubusercontent.com/emilhvitfeldt/feature-engineering-az/main/README.md)
- The book's `_quarto.yml` lists these parts: Numeric (log, sqrt, Box–Cox, Yeo–Johnson, percentile, normalisation, robust, binning, splines, polynomial); Categorical (23 chapters, including dummy, frequency, target, hashing, leave-one-out, GLMM, CatBoost, WoE, James–Stein, M-estimator); Datetime; Missing Data; Text; Periodic (trig, splines, indicators); Too Many Variables (PCA, ICA, NMF, PLS, UMAP, autoencoders); Correlated Data; Outliers; Imbalanced Data (SMOTE variants, Tomek and others); Miscellaneous; Spatial; Time-Series (smoothing, sliding, differencing, lag, rolling and expanding windows, Fourier, wavelets); Image. Many chapters are still marked `# draft` — [_quarto.yml (raw, verified locally)](https://raw.githubusercontent.com/emilhvitfeldt/feature-engineering-az/main/_quarto.yml)
- One aggregator says the repository was last pushed in December 2024. The README now mentions "AI Skills", which suggests more recent activity, so this is unresolved — [ecosyste.ms](https://awesome.ecosyste.ms/projects/github.com%2Femilhvitfeldt%2Ffeature-engineering-az)

**Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* (fpp3, R) and the Python edition**
- In time-series regression, trend and seasonality are handled with `trend()` and `season()` dummies. Fourier terms replace seasonal dummies when the seasonal period *m* is long. "For short seasonal periods such as quarterly data, there is little advantage". Lagged predictors are covered in the dynamic-regression chapter (Ch. 10) — [UNM course slides based on fpp3](https://math.unm.edu/~lil/Stat581/5-regression.pdf); [fpp3 notes, Ch. 10](https://daluchkin.github.io/fpp3_notes/dynamic-regression-models.html); [fpp3 §12.1 Complex seasonality](https://otexts.com/fpp3/complexseasonality.html)
- *Forecasting: Principles and Practice, the Pythonic Way* was announced by the International Institute of Forecasters in April 2025. It has Nixtla co-authors and uses the nixtlaverse (statsforecast, mlforecast and related libraries). The IIF reported the print edition as available in June 2026 — [IIF blog, April 2025](https://forecasters.org/blog/2025/04/25/forecasting-principles-and-practice-the-pythonic-way); [IIF blog, June 2026](https://forecasters.org/blog/2026/06/08/online-and-print-edition-of-the-python-version-of-forecasting-principles-and-practice-is-now-available/)
- The nixtlaverse libraries the Python edition uses (statsforecast, mlforecast) are Apache-2.0 on PyPI — [PyPI statsforecast](https://pypi.org/project/statsforecast/); [PyPI mlforecast](https://pypi.org/project/mlforecast/)
- Nixtla's older `fpp3-python` repository describes itself as ongoing work, which suggests it predates the official book — [Nixtla/fpp3-python README (raw, verified locally)](https://raw.githubusercontent.com/Nixtla/fpp3-python/main/README.md)

**Current library versions (PyPI JSON API, read 3 Dec 2026)**
- feature-engine **1.9.4** (27 Feb 2026, BSD-3) — [PyPI](https://pypi.org/project/feature-engine/)
- scikit-learn **1.9.1** (10 Sep 2026) — [PyPI](https://pypi.org/project/scikit-learn/)
- category-encoders **2.11.2** (24 Oct 2026) — [PyPI](https://pypi.org/project/category-encoders/)
- pandas **3.1.2** (30 Nov 2026) — [PyPI](https://pypi.org/project/pandas/)
- polars **2.2.0** (24 Nov 2026) — [PyPI](https://pypi.org/project/polars/)
- skrub **0.12.0** (24 Nov 2026) — [PyPI](https://pypi.org/project/skrub/)
- mlforecast **1.1.0** (10 Jul 2026) and statsforecast **2.1.1** (16 Jul 2026), both Apache-2.0 — [PyPI mlforecast](https://pypi.org/project/mlforecast/); [PyPI statsforecast](https://pypi.org/project/statsforecast/)
- sktime **1.3.0** (8 Nov 2026) — [PyPI](https://pypi.org/project/sktime/)
- tsfresh **0.21.2** (31 May 2026) — [PyPI](https://pypi.org/project/tsfresh/)
- **featuretools 1.31.0 was released on 14 May 2024 and nothing since.** That is about 2.5 years without a release, so treat it as stale — [PyPI](https://pypi.org/project/featuretools/)

### Inferences
- **Recommended order (breadth first, then depth):**
  1. **Days 1–3, the map.** Do Kaggle Learn FE (6 short lessons). It gives a whole-field vocabulary (MI ranking, created features, clustering and PCA features, target encoding) in about 5 hours. Read Kuhn & Johnson Ch. 1 and Ch. 3 (modelling process and resampling) at the same time, because every later technique is judged by resampled performance.
  2. **Days 4–12, core tabular depth.** For each topic, read the "why" chapter in Kuhn & Johnson, then the matching Galli recipe chapter, then the Hvitfeldt entry if you need a particular variant:
     - categorical: K&J Ch. 5 ↔ Galli Ch. 2 ↔ FEAZ Categorical part ↔ Zheng & Casari Ch. 5
     - numeric: K&J Ch. 6 ↔ Galli Ch. 3–5 ↔ FEAZ Numeric part ↔ Zheng & Casari Ch. 2
     - missing data: K&J Ch. 8 ↔ Galli Ch. 1 ↔ FEAZ Missing Data part
     - interactions: K&J Ch. 7 ↔ Galli's "creating new features" recipes
  3. **Days 13–18, relational and temporal aggregation.** K&J Ch. 9 (profile data, i.e. many rows per entity) is the closest conceptual match to aggregating one-to-many PostgreSQL tables. Galli's 3rd-edition transactional/relational recipes give the Python side. Write the SQL yourself in PostgreSQL rather than relying on featuretools, which is stale.
  4. **Days 19–25, time series.** Use fpp3 or the Python edition for trend, seasonal dummies, Fourier terms, lagged predictors and time-series cross-validation. Use the Train in Data forecasting course, or the mlforecast docs, for lag and window features and look-ahead bias. Use the FEAZ Time-Series and Periodic parts as a reference.
  5. **Days 26–30, selection and capstone.** K&J Ch. 10–12 (selection overview, greedy and global search) and Galli's Feature Selection course.
- **Superseded or dated material to flag in the plan:** Zheng & Casari (2018) and K&J (2019, R only) are conceptually sound but predate scikit-learn's 1.x pipeline and set_output APIs and pandas 3. Use them for intuition, not for copy-paste code. Use Galli's 3rd edition (2024), not the 1st or 2nd. Note that Feature-engine has moved on to 1.9.4 since the book went to print.
- Kaggle Learn suits day 1 because its exercises are small and auto-graded, so the learner gets fast feedback before taking on harder books.

### Gaps
- The full Kuhn & Johnson chapter numbering could not be checked against bookdown.org (blocked). The numbering above combines the search-listed order with the 12-chapter count. Chapter 2 is believed to be an illustrative stroke-risk example, but that is not verified here.
- Galli 3rd-edition chapters after Ch. 6 (scaling, creating features, relational/Featuretools, tsfresh time series, text) were not confirmed from a primary page. Only the preface statement that transactional, time-series and text recipes were added is confirmed.
- No source said which Feature-engine version the 3rd-edition code was tested with.
- Kaggle Learn's author and the library versions it uses could not be confirmed (kaggle.com blocked).
- fpp3 Chapter 4 ("Time series features", feasts) did not come up in search, so its contents are unverified here.
- The licence of the Python FPP edition was not confirmed with OTexts. A search summary attributed "CC BY-NC-ND 4.0" to it via an unnamed third-party repository. That claim is unverified and should not be repeated without checking otexts.com/fpppy.
- No independent, reputable comparative review ranking these resources against each other was found. The order above is reasoned, not taken from a cited ranking.

---

## 2. Evidence-based learning techniques for technical skills, and how to turn them into daily routines with objective exit criteria

### Takeaway
The strongest evidence supports **retrieval practice (self-testing)** and **spacing**. These were rated "high utility" by Dunlosky et al. (2013). **Self-explanation**, **elaborative interrogation** and **interleaving** have moderate but real support. Worked examples help novices but should be faded as skill grows (the expertise-reversal effect). "Deliberate practice" explains less variance than popular accounts suggest, especially in education and professional work. Highlighting, rereading and summarising are low utility. Each day should therefore open with a closed-book quiz on earlier days, move from a worked example to a faded one to an independent problem, mix problem types, and finish with a pass/fail test that can be checked objectively.

### Cited Findings
- **Dunlosky, Rawson, Marsh, Nathan & Willingham (2013), *Psychological Science in the Public Interest* 14(1), 4–58, doi:10.1177/1529100612453266.** They reviewed ten techniques:
  - **High utility:** practice testing and distributed practice.
  - **Moderate utility:** elaborative interrogation, self-explanation and interleaved practice.
  - **Low utility:** summarisation, highlighting, keyword mnemonic, imagery for text and rereading.
  - Sources: [APS press release](https://www.psychologicalscience.org/news/releases/which-study-strategies-make-the-grade.html); [full text (WKU mirror)](https://www.wku.edu/senate/documents/improving_student_learning_dunlosky_2013.pdf); [Kent State news](https://www.kent.edu/kent/news/success/all-study-strategies-not-created-equal-according-kent-state-researchers)
- The monograph says interleaving's moderate rating partly reflects that "many fewer studies" have measured achievement-relevant outcomes. It "naturally covaries with distributed practice", so some of its benefit may really be spacing — [Dunlosky et al. 2013 full text](https://www.wku.edu/senate/documents/improving_student_learning_dunlosky_2013.pdf)
- **Roediger & Karpicke (2006), *Psychological Science* 17(3), 249–255.** Restudying beat testing on a test 5 minutes later. On delayed tests (2 days, 1 week) prior testing produced "substantially greater retention", even though restudying made students *more confident*. At one week, the study–test–test–test group recalled 61% against 40% for repeated study — [PubMed](https://pubmed.ncbi.nlm.nih.gov/16507066/); [WashU press release](https://source.washu.edu/2006/03/repeated-testtaking-better-for-retention-than-repeated-studying-research-shows/)
- **Cepeda, Vul, Rohrer, Wixted & Pashler (2008), *Psychological Science*.** The study had more than 1,350 participants, gaps of up to 3.5 months and tests up to a year later. The optimal gap between study sessions is about **20–40% of the retention interval for a 1-week test**, falling to about **5–10% for a 1-year test**. The ratio shrinks as the retention interval grows — [PubMed 19076480](https://pubmed.ncbi.nlm.nih.gov/19076480/); [eScholarship preprint](https://escholarship.org/uc/item/0kp5q19x)
- **Brunmair & Richter (2019), *Psychological Bulletin*, "Similarity matters".** Across 59 studies and 238 effect sizes, interleaving gave an overall Hedges' g = 0.42 and g = 0.34 for mathematical tasks. It works better when categories are **similar to each other**, when examples **within** a category vary, and when material is **complex**. Blocking was better for word lists (g = −0.39). Heterogeneity was high (I² ≈ 77%) — [PubMed 31556629](https://pubmed.ncbi.nlm.nih.gov/31556629/); [author PDF](https://www.psychologie.uni-wuerzburg.de/fileadmin/06020400/2019/Brunmair_Richter_in_press__2019_META-ANALYSIS_OF_INTERLEAVED_LEARNING.pdf)
- **Bisra, Liu, Nesbit, Salimi & Winne (2018), *Educational Psychology Review* 30:703–725.** Self-explanation meta-analysis of 69 effect sizes from 64 reports: overall g = 0.55. By prompt type: interrogative prompts ("why does…?") 0.56, imperative 0.40, predirected 0.70 (secondary-source moderator figures). Most participants were undergraduates — [doi:10.1007/s10648-018-9434-x](https://doi.org/10.1007/s10648-018-9434-x); [Clearing House Unterricht summary](https://www.clearinghouse.edu.tum.de/wp-content/uploads/2023/09/CHU-KR-25_ENG_Bisra_2018_Selbsterklaerungen.pdf); [BPS Research Digest](https://www.bps.org.uk/research-digest/self-explanation-powerful-learning-technique-according-meta-analysis-64-studies)
- **Worked examples and expertise reversal.** Novices learn more from worked examples than from solving problems unaided. The advantage shrinks or reverses as knowledge grows. "Fading" (removing steps progressively) is the recommended transition — [Kalyuga 2007, *Educational Psychology Review*](https://link.springer.com/article/10.1007%2Fs10648-007-9054-3); [Salden et al. 2010, *Instructional Science*](https://link.springer.com/doi/10.1007/s11251-009-9107-8)
- **Deliberate practice, limits.** Macnamara, Hambrick & Oswald (2014) meta-analysis: 157 effect sizes and more than 11,000 participants. Deliberate practice explained about 12% of performance variance overall: 26% in games, 21% in music, 18% in sports, **4% in education and under 1% in professions**. The per-domain figures come via a secondary quotation — [PubMed 24986855](https://pubmed.ncbi.nlm.nih.gov/24986855/); [secondary quotation of domain figures](https://groups.google.com/g/brain-training/c/dLBIJwVLwrA). This is **disputed**: a reanalysis using stricter definitions of deliberate practice found much more variance explained — [PMC6824411](https://pmc.ncbi.nlm.nih.gov/articles/PMC6824411); [Hambrick et al. reply](https://pmc.ncbi.nlm.nih.gov/articles/PMC4101876)

### Inferences
- **Why these work, from first principles.**
  - *Retrieval* strengthens the cue → memory route that you will actually use later (recalling *which* encoder to use when cardinality is high). Rereading only makes the material feel familiar, and Roediger & Karpicke showed that familiarity inflates confidence without improving recall.
  - *Spacing* makes each retrieval effortful. Effortful retrieval strengthens memory more than easy retrieval does.
  - *Interleaving* forces the learner to choose a method rather than just carry one out. Choosing between methods is exactly what feature engineering demands: one-hot or target encoding? log or Yeo–Johnson? lag or rolling feature? Brunmair & Richter found interleaving helps most when categories are similar and the material is complex, which fits choosing between encoders and transforms.
  - *Self-explanation* exposes gaps in your reasoning. Asking yourself "why does target encoding leak without out-of-fold fitting?" is an interrogative prompt, the type with g ≈ 0.56.
  - *Worked → faded → independent* matches how working-memory load changes as skill grows.
- **The Feynman technique** (explain it simply, find the gaps, refine) is best seen as a practical form of self-explanation and elaborative interrogation. Expect the moderate effect sizes above, not more.
- **When each technique fails:**
  - Retrieval without feedback can lock in errors, so always check answers.
  - Spacing that is too long for the 30-day horizon means you forget before reviewing. Interpreting Cepeda for a final test about 1–4 weeks after learning, gaps of about 1, 3, 7 and 14 days are reasonable.
  - Interleaving very dissimilar topics (word-list-like material) can be *worse* than blocking. Block a brand-new technique on its first day and start interleaving from the next review onwards.
  - Worked examples slow down learners who already know the topic. Skip to problems once a 5-minute quiz is passed.
  - Deliberate-practice hours alone do not guarantee skill. Pair them with immediate, objective feedback (a CV score, a leakage test).
- **Daily routine template (about 2–2.5 hours):**
  1. **Retrieval warm-up, 15 minutes, closed book.** Answer 8–10 questions drawn from days *d−1, d−3, d−7 and d−14*. Score them and log the score.
  2. **Map, 10 minutes.** Where today's technique sits in the whole field (breadth first).
  3. **Worked example, 20 minutes.** Read and run a fully solved SQL or Python example on the practice data.
  4. **Faded example, 20 minutes.** Same task with key lines blanked out.
  5. **Independent problem, 40 minutes.** A different table or problem type, interleaved with one earlier technique.
  6. **Self-explanation, 10 minutes.** Write a 5-sentence "why it works, when it leaks" note. Recite it aloud (the Feynman step).
  7. **Objective exit test, 10–20 minutes.** Pass/fail.
- **Objective exit criteria (examples):**
  - ≥ 80% on the closed-book quiz.
  - A unit test passes showing no feature uses data timestamped after the prediction cut-off.
  - A pipeline-wrapped transform gives the same out-of-fold score when refitted from a fresh session.
  - The new feature improves the time-based CV metric over a frozen baseline by more than one fold standard deviation, or the learner writes down why it did not.
  - The learner can name a failure mode for the technique without notes.
- **Minimal retrieval log in PostgreSQL** (illustrative, not executed). It schedules reviews and records objective scores:
  ```sql
  CREATE TABLE IF NOT EXISTS learn.retrieval_log (
    card_id   text, technique text, asked_on date DEFAULT current_date,
    correct   boolean, next_due date
  );
  -- cards due today (expanding gaps 1/3/7/14 days)
  SELECT card_id, technique FROM learn.retrieval_log
  WHERE next_due <= current_date ORDER BY next_due;
  -- daily accuracy (exit criterion: >= 0.8)
  SELECT asked_on, avg(correct::int) AS accuracy
  FROM learn.retrieval_log GROUP BY asked_on ORDER BY asked_on DESC;
  ```

### Gaps
- No peer-reviewed study of the "Feynman technique" under that name was found. Its evidence is inferred from the self-explanation and elaborative-interrogation literature.
- Project-based learning was not researched in depth here. No effect size is reported for it.
- Evidence specifically on adults learning programming or data science (rather than prose, maths or categories) was not found in this pass. Transfer of these effect sizes to feature-engineering skill is an inference.
- The Macnamara per-domain percentages come via a secondary quotation. The primary article could not be fetched.

---

## 3. Public practice datasets suited to feature engineering that can be loaded into PostgreSQL

### Takeaway
**Olist** is the best single practice database for this learner. It has 9 related tables, about 100k orders over 2016–2018, real timestamps along the order lifecycle and enough rows to be realistic without being a strain, and it supports classification, regression *and* daily forecasting from one schema. A full copy is mirrored on GitHub (this project already loads it). Good additions: **M5** or **Favorita** for serious multi-series forecasting, **Home Credit** for heavy one-to-many aggregation, and **pagila/Northwind** for SQL window-function drills only (too small or synthetic for honest modelling). Most Kaggle-competition datasets carry competition or non-commercial terms. **Olist on Kaggle is listed as CC BY-NC-SA 4.0 (single secondary source)**, which allows personal learning but not commercial reuse.

### Cited Findings

**Olist Brazilian E-Commerce (recommended primary practice database)**
- **GitHub mirror:** `olist/work-at-olist-data/datasets` on raw.githubusercontent.com. It was downloaded and counted **(verified locally)**: 9 CSVs, about 119 MiB in total:

  | Table | Rows |
  |---|---|
  | orders | 99,441 |
  | customers | 99,441 |
  | order_items | 112,650 |
  | order_payments | 103,886 |
  | order_reviews | 104,719 (multi-line text, so physical lines overcount) |
  | products | 32,951 |
  | sellers | 3,095 |
  | geolocation | 1,000,163 |
  | category translation | 71 |

  Purchase timestamps run from 2016-09-04 to 2018-10-17 — [olist/work-at-olist-data (raw)](https://raw.githubusercontent.com/olist/work-at-olist-data/master/README.md)
- Olist's README (in Portuguese) says the tables are a sample extracted "directly, without any treatment, from the transactional environment" and are presented in the relational model. It suggests forecasting future sales, optimising delivery times, review-text analysis and feature engineering as tasks — [README (raw, verified locally)](https://raw.githubusercontent.com/olist/work-at-olist-data/master/README.md)
- **Licence conflict:** the GitHub repository's LICENSE file is **MIT** (© 2019 @olist) — [LICENSE (raw, verified locally)](https://raw.githubusercontent.com/olist/work-at-olist-data/master/LICENSE). The Kaggle listing `olistbr/brazilian-ecommerce` is reported as **CC BY-NC-SA 4.0**, about 135 MB unzipped. That figure comes from a single secondary source — [scripts-and-tables course page](https://scripts-and-tables.github.io/daa/data/)
- Existing PostgreSQL loaders include `mara/mara-olist-ecommerce-data` (Python ≥ 3.6, PostgreSQL ≥ 10) and `COPY`-based notebook loaders — [mara-olist mirror](https://github.yxlr123.workers.dev/mara/mara-olist-ecommerce-data); [chinhmaigit SQL project](https://chinhmaigit.github.io/Project-SQL-1/html/project1.html)

**Instacart Market Basket Analysis**
- About 3 million orders, about 200,000 users and about 50,000 products — [TIB dataset listing](https://service.tib.eu/ldmservice/dataset/instacart-dataset)
- The files include `orders.csv`, `order_products__prior.csv`, `products.csv` and `aisles.csv` (a partial list from one loader) — [prefgraph loader source](https://prefgraph.readthedocs.io/en/latest/_modules/prefgraph/datasets/_instacart.html)
- **Licence:** the 2017 dataset terms bind users to Instacart's dataset terms, Terms of Service and Privacy Policy. Instacart may "cancel, modify, or suspend access … at any time". The Kaggle version is labelled "competition-specific (research use)" in one loader's docstring — [Instacart 2017 terms (gist)](https://gist.github.com/jeremystan/582eba13d6ee27ed465c43dc78934700); [prefgraph loader](https://prefgraph.readthedocs.io/en/latest/_modules/prefgraph/datasets/_instacart.html)

**Home Credit Default Risk**

  | Table | Rows × columns | File size |
  |---|---|---|
  | application_train | 307,511 × 122 | — |
  | bureau | 1,716,428 × 17 | ≈163 MB |
  | previous_application | 1,670,214 × 37 | ≈387 MB |
  | installments_payments | 13,605,401 × 8 | ≈690 MB |

  One loan can have many earlier bureau credits, so it is a classic one-to-many aggregation problem. Figures come from community notebooks, not Kaggle's own page — [Medium/Analytics Vidhya](https://medium.com/analytics-vidhya/home-credit-default-risk-part-1-business-understanding-data-cleaning-and-eda-1203913e979c); [harnalashok data linkages](https://harnalashok.github.io/credit_risk/data_linkages.html); [NoxMoon solution repo](https://github.com/NoxMoon/home-credit-default-risk)

**Rossmann Store Sales**
- 1,017,209 daily rows covering about 2.5 years for 1,115 German stores. `train.csv` has Store, Date, Sales, Customers, Open, Promo, StateHoliday and SchoolHoliday. `store.csv` holds store attributes (StoreType and others). It was used in the "Entity Embeddings of Categorical Variables" paper — [Guo & Berkhahn, arXiv:1604.06737](https://arxiv.org/pdf/1604.06737); [fastai lesson notebook](https://nbviewer.org/github/fastai/fastai1/blob/1.0.53.post2/courses/dl1/lesson3-rossman.ipynb)

**Corporación Favorita (Ecuadorian grocer)**
- The original 2017 competition has 125,497,040 training rows and 3,370,464 test rows — [WaveNet paper, arXiv:1803.04037](https://ar5iv.labs.arxiv.org/html/1803.04037)
- Nixtla's processed version has daily item sales with promotions, items, stores and holidays. The raw download is about 980 MB — [Nixtla datasetsforecast: Favorita](https://nixtlaverse.nixtla.io/datasetsforecast/favorita.html)
- A separate, smaller Kaggle "Store Sales – Time Series Forecasting" competition uses store_nbr, family, onpromotion and sales, plus oil prices, stores and holidays/events tables — [Kaggle competition URL as cited](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/); [AmirFARES project](https://github.com/AmirFARES/Store-Sales-Forecasting)

**M5 (Walmart)**
- 3,049 SKUs × 10 stores in 3 US states (CA, TX, WI) give 30,490 bottom-level series, and 42,840 series across a 12-level hierarchy. The data cover 1,941 days, from 2011-01-29 to 2016-06-19. Extra tables: `calendar` (events such as Super Bowl and Christmas, plus SNAP days) and `sell_prices` (weekly prices) — [m5 R package manual](https://search.r-project.org/CRAN/packages/m5/m5.pdf); [arXiv 2409.12856](https://arxiv.org/pdf/2409.12856)
- The M Competitions repository hosts the winners' code and points to a Google Drive folder with the full data set, the benchmarks and the papers — [Mcompetitions/M5-methods README (raw, verified locally)](https://raw.githubusercontent.com/Mcompetitions/M5-methods/master/README.md)
- **The data licence was not found.** Only the m5 R package's code is MIT — [krzjoa/m5](https://github.com/krzjoa/m5)

**NYC TLC Trip Records**
- Published monthly as Parquet, typically with a two-month delay. There are separate data dictionaries for yellow, green, FHV and high-volume FHV trips. The yellow and HVFHS dictionaries are dated 18 March 2025. The site warns the Parquet schema may change. Mirrors exist on the AWS `nyc-tlc` bucket and Azure Open Datasets — [TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page); [Working with Parquet (TLC PDF)](https://www.nyc.gov/assets/tlc/downloads/pdf/working_parquet_format.pdf); [AWS Registry](https://registry.opendata.aws/nyc-tlc-trip-records-pds/); [Azure Open Datasets](https://learn.microsoft.com/en-us/azure/open-datasets/dataset-taxi-yellow)

**pagila (PostgreSQL port of Sakila)**
- Released under the **PostgreSQL licence** and "tested against PostgreSQL 18 and above". A full install needs **pgvector** (for `film_embedding`). pg_partman is optional, for `payment` partitions. It includes JSONB data — [pagila README (raw, verified locally)](https://raw.githubusercontent.com/devrimgunduz/pagila/master/README.md); [LICENSE.txt (raw, verified locally)](https://raw.githubusercontent.com/devrimgunduz/pagila/master/LICENSE.txt)

**Northwind for Postgres (`pthom/northwind_psql`)**
- **Verified locally:** a single SQL file of about 350 KB that creates 14 tables. Row counts: 830 orders, 2,155 order_details, 91 customers, 77 products, 29 suppliers and 9 employees. It also ships a Docker Compose set-up — [northwind_psql README (raw)](https://raw.githubusercontent.com/pthom/northwind_psql/master/README.md); [northwind.sql (raw)](https://raw.githubusercontent.com/pthom/northwind_psql/master/northwind.sql)

**IBM Telco Customer Churn**
- **Verified locally:** 7,043 rows × 21 columns (customerID, demographics, tenure, services, Contract, PaymentMethod, MonthlyCharges, TotalCharges, Churn). 1,869 rows are "Yes", a churn rate of 26.5%. The CSV is in the IBM code-pattern repository, which is licensed **Apache-2.0** — [Telco-Customer-Churn.csv (raw)](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv); [IBM repo README (raw)](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/README.md)

**Ames housing (De Cock 2011)**
- 2,930 observations × 82 columns: 23 nominal, 23 ordinal, 14 discrete, 20 continuous and 2 identifiers. All residential sales in Ames, Iowa, 2006–2010. Reference: De Cock, *Journal of Statistics Education* 19(3), doi:10.1080/10691898.2011.11889627 — [JSE data documentation](https://jse.amstat.org/v19n3/decock/DataDocumentation.txt); [AmesHousing R package](https://cran.r-project.org/web/packages/AmesHousing/refman/AmesHousing.html)

**PostgreSQL constraint relevant to wide datasets (verified locally)**
- In a throwaway PostgreSQL 16.15 cluster, `CREATE TABLE` with 1,941 integer columns failed with `ERROR: tables can have at most 1600 columns`. A 1,600-column table succeeded. M5's wide `sales_train_*` file (6 id columns + `d_1…d_1941`) **cannot be loaded as is**: it must be unpivoted to long format first, which gives 30,490 × 1,941 = **59,181,090 rows** (computed).

### Inferences

**Fit for this learner's three problem types.** C = classification, R = regression, TS = time series. ✓ = natural task; ~ = possible but contrived. Tasks marked "(inference)" are ones the source does not list.

| Dataset | Tables | C | R | TS | Size in PG | Terms | Best use |
|---|---|---|---|---|---|---|---|
| Olist | 9 | ✓ late delivery; review ≤ 2 | ✓ delivery days; freight | ✓ daily orders per category/state | ~120 MB CSV | MIT (GitHub) / CC BY-NC-SA (Kaggle) | **Primary twin** |
| Home Credit | 7–8 (inference) | ✓ default | ~ | ~ (relative DAYS_* offsets) | ~2.5 GB+ (inference from file sizes) | Kaggle comp. rules (unverified) | Deep one-to-many aggregation |
| Instacart | 6 (4 confirmed) | ✓ reorder | ~ basket size | weak: relative ordering only (inference) | ~3M orders, ~32M+ order lines (inference) | Instacart terms, revocable | Behavioural sequence features |
| Rossmann | 2 (+test) | ~ | ✓ | ✓ 1,115 series | 1M rows | Kaggle comp. rules | Calendar/promo/holiday features |
| Favorita (2017) | ~7 (partially confirmed) | ~ | ✓ | ✓ large hierarchy | 125M rows (heavy) | Kaggle comp. rules | Scale and external regressors (oil, holidays) |
| M5 | 3 | ~ zero-sales | ✓ | ✓ 30,490 series, hierarchical | 59M rows long | Not found | Serious global-model forecasting |
| NYC TLC | 1 fact table + zone lookup | ✓ tip > 0 (inference) | ✓ fare/duration | ✓ hourly zone demand | ~3–4M rows/month (unverified) | NYC open data | Big-table SQL, spatio-temporal |
| pagila | ~15 | ~ | ~ | ~ | tiny | PostgreSQL licence | SQL drills, JSONB, partitions |
| Northwind | 14 | ✗ too small | ✗ | ✗ | 830 orders | No licence file seen | SQL window-function warm-ups |
| Telco | 1 | ✓ churn | ~ | ✗ | 7k rows | Apache-2.0 (IBM repo) | Encoding drills; leakage lesson |
| Ames | 1 | ~ | ✓ price | ✗ | 2.9k rows | Educational (unverified) | Numeric transforms, ordinal encoding |

- **Why Olist is the right primary twin, from first principles:** feature engineering on relational data is mostly *(1)* choosing the prediction moment, *(2)* aggregating many-to-one, as of that moment, and *(3)* validating forward in time. Olist has a natural cut-off (`order_purchase_timestamp`). Its targets (`order_delivered_customer_date`, `review_score`) are only known *after* that cut-off, which makes leakage visible and teachable. It also has several one-to-many children (items, payments, reviews) and real history per seller and customer. A learner whose own data are in PostgreSQL meets the same structure at work.
- **Built-in leakage traps worth teaching:**
  - In Telco, `TotalCharges` is roughly `tenure × MonthlyCharges` (inference), so it partly encodes tenure.
  - In Olist, `review_score` is written after delivery. Using it to predict late delivery leaks.
  - `order_delivered_carrier_date` is also only known mid-lifecycle.
  - In Home Credit, everything is relative to the application date (DAYS_*), so the "as-of" time is implicit.
- **Loading pattern (illustrative, not executed here; this project's `scripts/load_olist.py` already does the Olist load):**
  ```sql
  -- psql, after CREATE TABLE olist.orders (...);
  \copy olist.orders FROM 'data/olist/olist_orders_dataset.csv' WITH (FORMAT csv, HEADER true)
  ```
  For M5, melt before loading because of the 1,600-column limit:
  ```python
  import pandas as pd
  wide = pd.read_csv("sales_train_evaluation.csv")
  ids = ["id","item_id","dept_id","cat_id","store_id","state_id"]
  long = wide.melt(id_vars=ids, var_name="d", value_name="units")  # ~59.2M rows
  long.to_csv("m5_sales_long.csv", index=False)  # then \copy into m5.sales_long
  ```
- **Order of datasets across the 30 days:**
  - Weeks 1–3: Olist only. Every technique on one familiar schema means the learner thinks about features, not schemas.
  - One day each of Telco and Ames, for single-table encoding and transform drills, where results show up quickly.
  - Week 4: forecasting on Olist's daily series, then optionally M5 (one state or one category, to keep size down) for a multi-series global model.
  - Home Credit is an optional stretch for aggregation depth.

### Gaps
- Licences could not be confirmed on the primary Kaggle pages (blocked) for Olist, Instacart, Home Credit, Rossmann, Favorita or M5. No competition-specific data-use clause was retrieved. Kaggle's general Terms limit service use to "internal, personal, non-commercial" purposes, but the governing terms are each competition's own rules — [Kaggle terms](https://kaggle.com/terms).
- No GitHub-hosted mirror was verified for Home Credit, Rossmann, Favorita, Instacart or M5. M5's official alternative is a Google Drive folder linked from the M Competitions repository.
- Full table lists for Home Credit (believed to be application, bureau, bureau_balance, previous_application, POS_CASH_balance, credit_card_balance and installments_payments), Favorita (believed to be train, test, items, stores, transactions, oil and holidays_events) and Instacart (believed to also include order_products__train and departments) are from memory and only partly confirmed.
- The NYC TLC per-month row counts and open-data licence wording were not retrieved.
- The Ames licence or terms of use were not found.
- Pagila's date range and row counts were not counted in this session.

---

## 4. Capstone project designs and portfolio evidence that convincingly demonstrate feature-engineering skill

### Takeaway
A convincing capstone proves three things a reviewer can check: **(1) no leakage**, by design and by test, **(2) features that add measurable value** over a fixed baseline under time-aware validation, and **(3) reproducibility**, meaning one command rebuilds the features from PostgreSQL and gives the same scores. The literature on leakage (Kaufman et al. 2012; Kapoor & Narayanan 2023) gives both the vocabulary (learn–predict separation) and a ready-made artefact (the "model info sheet") that a portfolio can include.

### Cited Findings
- Kaufman, Rosset, Perlich & Stitelman define leakage as "the introduction of information about the target … which should not be legitimately available to mine from". They propose avoiding it through data management plus a **learn–predict separation**, and give detection methods for when you do not control data collection. Published as *ACM TKDD* 6(4), article 15 (Dec 2012), doi:10.1145/2382577.2382579, with a KDD 2011 conference version — [ACM DOI](https://www.doi.org/10.1145/2382577.2382579); [dblp KDD 2011](https://dblp.uni-trier.de/rec/conf/kdd/KaufmanRP11.html)
- Kapoor & Narayanan (2023), *Patterns* 4(9), 100804, found leakage in **at least 294 papers across 17 fields**. They propose a leakage taxonomy and **"model info sheets"** to catch leakage. In civil-war prediction, fixing leakage left complex ML models **no better than decades-old logistic regression** — [PMC10499856](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856); [Princeton project page](https://reproducible.cs.princeton.edu/)
- Galli and Manani's forecasting course frames the core forecasting skill as building lag, window and seasonal features while avoiding "data leakage and look-ahead bias" — [Train in Data](https://www.trainindata.com/courses/1736587)
- Kaggle Learn's FE course ends with an applied "Feature Engineering for House Prices" exercise, a small template for a capstone: baseline → MI ranking → created features → clustering/PCA features → target encoding — [Class Central syllabus](https://www.classcentral.com/course/feature-engineering-74253)
- Kuhn & Johnson organise the whole book around a resampled modelling process (Ch. "A Review of the Predictive Modeling Process") and close with feature-selection search methods. That supports "measured against a baseline under resampling" as the standard of evidence — [tidymodels.org/books/fes](https://www.tidymodels.org/books/fes)

### Inferences
- **Capstone A: "Will this Olist order arrive late?" (classification), with a regression twin (delivery days).**
  - The prediction moment is `order_purchase_timestamp`.
  - Every feature comes from a PostgreSQL view that only reads rows with timestamps *strictly before* the cut-off. Examples: seller's historical late rate, seller's 30-day order volume, customer–seller distance, category priors, calendar effects.
  - Validation is forward in time: train on orders up to month *k*, test on month *k+1*, rolled forward.
  - Evidence to show:
    - an ablation table, one feature family at a time, with the mean ± SD of the metric across folds
    - a leakage test suite
    - a model info sheet in the style of Kapoor & Narayanan
- **Capstone B: "Daily orders per category for the next 14 days" (forecasting).**
  - Lags of at least the horizon, or recursive lags; rolling statistics shifted by one step; Fourier/day-of-week terms; Brazilian holidays.
  - Compare against seasonal-naïve and ETS baselines (fpp3 / statsforecast) using time-series cross-validation.
  - Optional extension: an M5 sub-hierarchy, to show global-model skill.
- **Capstone C (stretch): Home Credit-style aggregation** on the learner's *own* PostgreSQL. Start from one entity table and several one-to-many children, build as-of aggregates with SQL window functions, and compare against a hand-picked baseline.
- **Minimal as-of feature (illustrative, not executed here).** It shows learn–predict separation in SQL:
  ```sql
  -- seller's historical late-delivery rate known at each order's purchase time
  SELECT o.order_id,
         avg((h.order_delivered_customer_date > h.order_estimated_delivery_date)::int)
           AS seller_hist_late_rate
  FROM olist.orders o
  JOIN olist.order_items oi ON oi.order_id = o.order_id
  LEFT JOIN olist.order_items hi ON hi.seller_id = oi.seller_id
  LEFT JOIN olist.orders h ON h.order_id = hi.order_id
       AND h.order_delivered_customer_date < o.order_purchase_timestamp  -- only outcomes already known
  GROUP BY o.order_id;
  ```
  - *Why it works:* it encodes the seller's reliability using only history that was observable at the time of the order.
  - *When it leaks:* if the join condition uses `h.order_purchase_timestamp < …` instead of the *delivery* date. Earlier orders that were still undelivered at the cut-off would then contribute outcomes nobody could have known yet.
- **A leakage unit test worth including in every portfolio:**
  ```python
  assert (features["feature_max_source_ts"] < features["cutoff_ts"]).all()
  ```
  Here every feature view also outputs the maximum source timestamp it read.
- **Portfolio checklist:**
  - a README with a problem statement and a diagram of the prediction moment
  - SQL feature views kept in version control
  - a single `make features && make evaluate` command
  - frozen baseline scores
  - an ablation table
  - leakage tests that run in CI
  - a model info sheet
  - a "what did not work" section (it shows judgement)
  - a short note on licences: e.g. Olist on Kaggle is non-commercial (CC BY-NC-SA), so the portfolio should not ship derived data commercially

### Gaps
- No authoritative source (e.g. hiring-manager surveys) was found on which portfolio artefacts employers weight most. The checklist above is reasoned from the leakage and reproducibility literature, not from survey data.
- The individual categories in Kapoor & Narayanan's leakage taxonomy and the exact fields of their model info sheet were not retrieved in this pass. The primary paper should be checked before reproducing the template.
- None of the SQL and Python snippets in these notes were executed in this session, apart from the PostgreSQL 1,600-column test. They should be tested against the project's Olist twin before going into the plan.
