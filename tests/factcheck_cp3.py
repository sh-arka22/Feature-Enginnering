"""Executable fact-check of claims in research_notes/ (CP3).

    python tests/factcheck_cp3.py --reader-env .env.twin.reader

Each check runs the library or PostgreSQL feature a research note relies on and
compares the behaviour with the claim. Writes tests/logs/cp3_factcheck.log.
"""
from __future__ import annotations

import argparse, importlib.metadata as md, inspect, sys, warnings
from pathlib import Path

import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fe.db import connect_readonly, load_settings  # noqa: E402

warnings.filterwarnings("ignore")
LOG: list[str] = []
RES: list[bool] = []


def check(claim, fn):
    try:
        ok, detail = fn()
    except Exception as exc:  # a crash is a failed check, reported verbatim
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    RES.append(bool(ok))
    LOG.append(f"[{'PASS' if ok else 'FAIL'}] {claim} :: {detail}")
    print(LOG[-1])


def target_encoder():
    from sklearn.preprocessing import TargetEncoder
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"c": rng.choice(list("abcdefghij"), 2000)})
    y = rng.integers(0, 2, 2000)  # pure noise target
    te = TargetEncoder(random_state=0)
    a = te.fit_transform(X, y).ravel()
    b = te.transform(X).ravel()
    return (not np.allclose(a, b)), f"fit_transform != fit().transform on training data (max diff {np.abs(a-b).max():.4f}); cross-fitted only in fit_transform"


def tuned_threshold():
    from sklearn.model_selection import TunedThresholdClassifierCV  # noqa: F401
    return True, "importable in scikit-learn " + md.version("scikit-learn")


def kbins():
    from sklearn.preprocessing import KBinsDiscretizer
    sig = inspect.signature(KBinsDiscretizer)
    qm, ss, st = sig.parameters["quantile_method"].default, sig.parameters["subsample"].default, sig.parameters["strategy"].default
    return (qm == "averaged_inverted_cdf" and ss == 200_000 and st == "quantile"), f"quantile_method={qm!r}, subsample={ss}, strategy={st!r}"


def tss_gap():
    from sklearn.model_selection import TimeSeriesSplit
    splits = list(TimeSeriesSplit(n_splits=3, gap=2).split(np.arange(20)))
    tr, te = splits[0]
    return te.min() - tr.max() == 3, f"first split train ends {tr.max()}, test starts {te.min()} (gap of 2 rows)"


def tss_panel():
    from sklearn.model_selection import TimeSeriesSplit
    # stacked panel sorted by series then date: 2 series x 10 days
    df = pd.DataFrame({"sid": np.repeat([0, 1], 10), "day": np.tile(np.arange(10), 2)})
    tr, te = list(TimeSeriesSplit(n_splits=2).split(df))[0]
    leak = df.iloc[tr]["day"].max() >= df.iloc[te]["day"].min()
    return leak, f"on a panel sorted by series, train max day {df.iloc[tr]['day'].max()} >= test min day {df.iloc[te]['day'].min()}: future leaks into training"


def native_nan():
    import lightgbm as lgb
    X = np.r_[np.random.default_rng(0).normal(size=(500, 1)), np.full((50, 1), np.nan)]
    y = np.r_[np.zeros(500), np.ones(50)]
    m = lgb.LGBMClassifier(n_estimators=20, verbose=-1).fit(X, y)
    p = m.predict_proba(np.array([[np.nan], [0.0]]))[:, 1]
    return p[0] > 0.8 and p[1] < 0.05, f"LightGBM routes NaN natively: P(y|NaN)={p[0]:.2f}, P(y|0)={p[1]:.2f}"


def ttr_median():
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.dummy import DummyRegressor
    y = np.random.default_rng(0).lognormal(0, 1, 20000)
    m = TransformedTargetRegressor(DummyRegressor(), func=np.log, inverse_func=np.exp).fit(np.zeros((len(y), 1)), y)
    pred = m.predict([[0]])[0]
    return abs(pred - np.median(y)) < abs(pred - y.mean()), f"log-target back-transform predicts {pred:.3f}: median {np.median(y):.3f}, mean {y.mean():.3f} (retransformation bias)"


def monotone_trees():
    from sklearn.ensemble import HistGradientBoostingRegressor
    rng = np.random.default_rng(0); x = rng.lognormal(0, 1, (3000, 1)); y = np.log(x[:, 0]) + rng.normal(0, .1, 3000)
    a = HistGradientBoostingRegressor(random_state=0).fit(x, y).predict(x)
    b = HistGradientBoostingRegressor(random_state=0).fit(np.log(x), y).predict(np.log(x))
    return np.corrcoef(a, b)[0, 1] > 0.99, f"tree predictions with raw vs log feature correlate at {np.corrcoef(a, b)[0, 1]:.4f}"


def featuretools_pandas3():
    try:
        import featuretools  # noqa: F401
        return False, "featuretools imported under pandas " + pd.__version__
    except ModuleNotFoundError:
        reqs = [r for r in (md.requires("featuretools") or []) if r.startswith("pandas")]
        return None, "not installed"


def sql_checks(reader_env):
    settings = load_settings(reader_env)
    with connect_readonly(settings) as conn:
        q = lambda s: conn.execute(s).fetchall()
        # GROUPS frame and EXCLUDE (PG11+), RANGE with interval offsets on dates
        r = q("""SELECT d, sum(v) OVER (ORDER BY d RANGE BETWEEN interval '2 days' PRECEDING AND interval '1 day' PRECEDING)
                 FROM (VALUES (date '2024-01-01',1),(date '2024-01-02',2),(date '2024-01-05',4)) t(d,v) ORDER BY d""")
        check("RANGE with interval offsets gives a true calendar window, excluding the current day",
              lambda: ([x[1] for x in r] == [None, 1, None], f"sums={[x[1] for x in r]}"))
        r = q("""SELECT d, count(*) OVER (ORDER BY d GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW EXCLUDE GROUP)
                 FROM (VALUES (1),(1),(2),(3)) t(d) ORDER BY d""")
        check("GROUPS frames + EXCLUDE GROUP see only earlier peer groups",
              lambda: ([x[1] for x in r] == [0, 0, 2, 1], f"counts={[x[1] for x in r]}"))
        r = q("SELECT date_bin('15 minutes', timestamp '2024-01-01 10:37', timestamp '2000-01-01')")[0][0]
        check("date_bin (PG14+) buckets timestamps to arbitrary strides", lambda: (str(r) == "2024-01-01 10:30:00", str(r)))
        r = q("SELECT regr_slope(y, x) FROM (VALUES (1,2.0),(2,4.0),(3,6.0)) t(x,y)")[0][0]
        check("regr_slope gives a per-entity linear trend", lambda: (abs(r - 2) < 1e-9, f"slope={r}"))
        r = q("SELECT count(*) FROM pg_roles WHERE rolname = 'pg_read_all_data'")[0][0]
        check("pg_read_all_data predefined role exists (PG14+)", lambda: (r == 1, f"found={r}"))
        r = q("SELECT extract(epoch FROM timestamp '2024-01-03 12:00' - timestamp '2024-01-01 00:00') / 86400")[0][0]
        check("extract(epoch FROM a - b)/86400 gives elapsed days", lambda: (float(r) == 2.5, f"{r}"))
        r = q("""SELECT count(*) FROM olist.orders o JOIN olist.order_items i USING (order_id)
                 JOIN olist.order_payments p USING (order_id)""")[0][0]
        base = q("SELECT count(*) FROM olist.order_items")[0][0]
        check("joining two child tables at once multiplies rows (fan-out)",
              lambda: (r > base, f"order_items={base:,}; orders x items x payments={r:,} "
                                  f"(+{r - base:,} duplicated rows would inflate SUM features)"))
        r = q("""WITH s AS (SELECT count(*) AS n FROM olist.geolocation TABLESAMPLE SYSTEM (1) REPEATABLE (7))
                 SELECT (SELECT n FROM s), (SELECT count(*) FROM olist.geolocation TABLESAMPLE SYSTEM (1) REPEATABLE (7))""")[0]
        check("TABLESAMPLE ... REPEATABLE returns the same sample on an unchanged table", lambda: (r[0] == r[1], f"{r[0]} == {r[1]}"))
    return settings


def adbc_numeric(settings):
    import adbc_driver_postgresql.dbapi as adbc
    uri = f"postgresql://{settings.user}:{settings.password}@{settings.host}:{settings.port}/{settings.dbname}"
    with adbc.connect(uri) as c, c.cursor() as cur:
        cur.execute("SELECT price, price::float8 AS f FROM olist.order_items LIMIT 1")
        t = cur.fetch_arrow_table()
    return "string" in str(t.schema.field("price").type) and "opaque" in str(t.schema.field("price").type) and "double" in str(t.schema.field("f").type), \
        f"numeric -> {t.schema.field('price').type}, numeric::float8 -> {t.schema.field('f').type}"


def connectorx_tz(settings):
    import connectorx as cx
    uri = f"postgresql://{settings.user}:{settings.password}@{settings.host}:{settings.port}/{settings.dbname}"
    df = cx.read_sql(uri, "SELECT timestamptz '2024-06-01 12:00+02' AS t", return_type="pandas")
    t = df["t"].iloc[0]
    return t.tzinfo is None and t.hour == 10, f"timestamptz returned as {t!r} (naive, UTC)"


def tsfresh_count():
    from tsfresh.feature_extraction import extract_features, ComprehensiveFCParameters
    df = pd.DataFrame({"id": 0, "t": range(60), "v": np.sin(np.arange(60) / 3)})
    f = extract_features(df, column_id="id", column_sort="t", default_fc_parameters=ComprehensiveFCParameters(),
                         disable_progressbar=True, n_jobs=0)
    return 700 <= f.shape[1] <= 850, f"{f.shape[1]} features for one channel (note says about 780)"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reader-env", default=".env.twin.reader")
    ap.add_argument("--log", default=str(ROOT / "tests" / "logs" / "cp3_factcheck.log")); a = ap.parse_args()
    LOG.append("CP3 executable fact-check · " + ", ".join(f"{p} {md.version(p)}" for p in
               ("scikit-learn", "pandas", "lightgbm", "tsfresh", "adbc-driver-postgresql", "connectorx")))
    check("TargetEncoder cross-fits only inside fit_transform (scikit-learn >= 1.3)", target_encoder)
    check("TunedThresholdClassifierCV exists (scikit-learn >= 1.5)", tuned_threshold)
    check("KBinsDiscretizer defaults in 1.9: quantile strategy, averaged_inverted_cdf, subsample 200,000", kbins)
    check("TimeSeriesSplit gap parameter leaves rows unused between train and test", tss_gap)
    check("TimeSeriesSplit on a stacked panel mixes future into training", tss_panel)
    check("GBDTs route missing values natively (no imputation needed)", native_nan)
    check("Log-target back-transform estimates the median, not the mean", ttr_median)
    check("Monotonic feature transforms leave tree ensembles essentially unchanged", monotone_trees)
    settings = sql_checks(a.reader_env)
    check("ADBC returns numeric as string unless cast to float8", lambda: adbc_numeric(settings))
    check("ConnectorX returns timestamptz as naive UTC", lambda: connectorx_tz(settings))
    check("tsfresh comprehensive settings give roughly 780 features per channel", tsfresh_count)
    LOG.append(f"SUMMARY: {sum(RES)}/{len(RES)} executable claims confirmed")
    print(LOG[-1])
    Path(a.log).write_text("\n".join(LOG) + "\n", encoding="utf-8")
    return 0 if all(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
