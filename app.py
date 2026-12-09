import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
import lightgbm as lgb
from arch import arch_model
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

st.set_page_config(page_title="AlphaLens", page_icon="📈", layout="wide")
st.title("📈 AlphaLens")
st.markdown("**Pick stocks. Model the edge.**")
st.caption("Research tool only. Not financial advice. Past performance does not predict future results.")

PRESETS = ["CBA.AX", "BHP.AX", "CSL.AX", "WES.AX", "NAB.AX", "AAPL", "MSFT", "NVDA", "TSLA", "SPY"]

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Pick stocks")
    extra = st.text_input("Add tickers (comma separated)", placeholder="e.g. WDS.AX, AMZN")
    options = PRESETS + [t.strip().upper() for t in extra.split(",") if t.strip()]
    tickers = st.multiselect("Tickers (ASX use .AX)", options, default=["CBA.AX", "BHP.AX", "AAPL"])
    start = st.date_input("Start date", pd.Timestamp.today() - pd.DateOffset(years=8))
    horizon = st.select_slider("Forecast horizon (trading days)", [1, 5, 10, 21, 30], value=5)
    cost_bps = st.slider("Transaction cost (bps per trade)", 0, 50, 10)
    threshold = st.slider("Go long if P(up) above", 0.50, 0.65, 0.52, 0.01)

if not tickers:
    st.info("Pick at least one ticker in the sidebar.")
    st.stop()


# ---------------- Data ----------------
@st.cache_data(ttl=3600, show_spinner="Downloading prices...")
def load(ticker, start):
    d = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    return d.dropna()


def make_features(d, h):
    c, v = d["Close"], d["Volume"]
    r = c.pct_change()
    f = pd.DataFrame(index=d.index)
    for n in (1, 5, 10, 21, 63):
        f[f"ret_{n}"] = c.pct_change(n)
    for n in (10, 21, 63):
        f[f"vol_{n}"] = r.rolling(n).std()
    delta = c.diff()
    up = delta.clip(lower=0).rolling(14).mean()
    dn = (-delta.clip(upper=0)).rolling(14).mean()
    f["rsi"] = 100 - 100 / (1 + up / dn)
    f["macd"] = (c.ewm(span=12).mean() - c.ewm(span=26).mean()) / c
    f["ma_gap_50"] = c / c.rolling(50).mean() - 1
    f["vol_spike"] = v / v.rolling(21).mean()
    f["range"] = (d["High"] - d["Low"]) / c
    fwd = c.shift(-h) / c - 1
    return f.replace([np.inf, -np.inf], np.nan), fwd


@st.cache_data(show_spinner="Training walk-forward model...")
def walk_forward(ticker, start, h):
    d = load(ticker, start)
    f, fwd = make_features(d, h)
    y = (fwd > 0).astype(int)
    live = f.iloc[[-1]]  # latest row, no label yet
    data = f.join(y.rename("y")).join(fwd.rename("fwd")).dropna()
    X, yy = data[f.columns], data["y"]
    params = dict(n_estimators=200, learning_rate=0.03, num_leaves=15,
                  min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
                  verbose=-1)
    probs = pd.Series(index=X.index, dtype=float)
    # gap=h purges overlapping labels between train and test
    for tr, te in TimeSeriesSplit(n_splits=5, gap=h).split(X):
        m = lgb.LGBMClassifier(**params).fit(X.iloc[tr], yy.iloc[tr])
        probs.iloc[te] = m.predict_proba(X.iloc[te])[:, 1]
    probs = probs.dropna()
    final = lgb.LGBMClassifier(**params).fit(X, yy)
    p_now = float(final.predict_proba(live.fillna(0))[:, 1][0])
    imp = pd.Series(final.feature_importances_, index=X.columns).sort_values()
    return d, probs, yy.loc[probs.index], p_now, imp


def backtest(d, probs, thr, cost_bps):
    r = d["Close"].pct_change().reindex(probs.index)
    pos = (probs > thr).astype(int).shift(1).fillna(0)  # trade next day, no lookahead
    strat = pos * r - pos.diff().abs().fillna(0) * cost_bps / 1e4
    return strat.fillna(0), r.fillna(0)


def stats(r):
    ann = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0
    eq = (1 + r).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    return ann, dd, eq


# ---------------- Tabs ----------------
focus = st.selectbox("Stock to model", tickers)
t1, t2, t3, t4 = st.tabs(["Overview", "ML forecast + backtest", "Volatility (GARCH)", "Portfolio"])

d = load(focus, start)
if d.empty:
    st.error(f"No data for {focus}. Check the ticker.")
    st.stop()

with t1:
    fig = go.Figure(go.Candlestick(x=d.index, open=d["Open"], high=d["High"],
                                   low=d["Low"], close=d["Close"]))
    fig.update_layout(height=450, xaxis_rangeslider_visible=False, margin=dict(t=20))
    st.plotly_chart(fig, use_container_width=True)
    r = d["Close"].pct_change().dropna()
    c1, c2, c3 = st.columns(3)
    c1.metric("Annual return", f"{(1 + r.mean()) ** 252 - 1:.1%}")
    c2.metric("Annual volatility", f"{r.std() * np.sqrt(252):.1%}")
    c3.metric("Last close", f"{d['Close'].iloc[-1]:,.2f}")

with t2:
    d, probs, y_true, p_now, imp = walk_forward(focus, start, horizon)
    base = max(y_true.mean(), 1 - y_true.mean())
    acc = accuracy_score(y_true, probs > 0.5)
    auc = roc_auc_score(y_true, probs)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"P(up in {horizon}d)", f"{p_now:.1%}")
    c2.metric("OOS accuracy", f"{acc:.1%}", f"{acc - base:+.1%} vs naive")
    c3.metric("OOS AUC", f"{auc:.3f}", help="0.5 = no skill")
    c4.metric("Test days", f"{len(probs):,}")

    strat, bh = backtest(d, probs, threshold, cost_bps)
    s_sh, s_dd, s_eq = stats(strat)
    b_sh, b_dd, b_eq = stats(bh)
    fig = go.Figure()
    fig.add_scatter(x=s_eq.index, y=s_eq, name="Strategy (after costs)")
    fig.add_scatter(x=b_eq.index, y=b_eq, name="Buy & hold")
    fig.update_layout(height=400, title="Out-of-sample equity curve", margin=dict(t=40))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(pd.DataFrame({
        "Sharpe": [s_sh, b_sh], "Max drawdown": [s_dd, b_dd],
        "Total return": [s_eq.iloc[-1] - 1, b_eq.iloc[-1] - 1],
        "Time in market": [(probs > threshold).mean(), 1.0]},
        index=["Strategy", "Buy & hold"]).style.format("{:.2f}"), use_container_width=True)
    st.subheader("Feature importance")
    st.bar_chart(imp)
    st.caption("Walk-forward splits with a purge gap equal to the horizon. "
               "If AUC is near 0.5 and the strategy does not beat buy & hold, there is no usable edge.")

with t3:
    r = 100 * d["Close"].pct_change().dropna()
    res = arch_model(r, vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    fc = res.forecast(horizon=horizon).variance.iloc[-1]
    vol_h = np.sqrt(fc.sum()) / 100
    c1, c2 = st.columns(2)
    c1.metric(f"Expected {horizon}d volatility", f"{vol_h:.2%}")
    c2.metric("Annualised (current)", f"{np.sqrt(fc.iloc[0] * 252) / 100:.1%}")
    fig = go.Figure(go.Scatter(x=r.index, y=res.conditional_volatility * np.sqrt(252) / 100))
    fig.update_layout(height=350, title="GARCH conditional volatility (annualised)", margin=dict(t=40))
    st.plotly_chart(fig, use_container_width=True)
    last = d["Close"].iloc[-1]
    st.write(f"Approx. 95% range for {horizon}d price: "
             f"**{last * (1 - 1.96 * vol_h):,.2f} to {last * (1 + 1.96 * vol_h):,.2f}** (assumes zero drift).")

with t4:
    if len(tickers) < 2:
        st.info("Pick two or more tickers to build a portfolio.")
    else:
        px = pd.concat({t: load(t, start)["Close"] for t in tickers}, axis=1).dropna()
        rets = px.pct_change().dropna()
        mu, cov = rets.mean() * 252, rets.cov() * 252
        n = len(tickers)
        cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
        bnds = [(0, 1)] * n
        w0 = np.ones(n) / n
        w_sharpe = minimize(lambda w: -(w @ mu) / np.sqrt(w @ cov.values @ w),
                            w0, bounds=bnds, constraints=cons).x
        iv = 1 / rets.std()
        W = pd.DataFrame({"Equal weight": w0, "Inverse volatility": (iv / iv.sum()).values,
                          "Max Sharpe": w_sharpe}, index=tickers)
        st.bar_chart(W)
        rows = {}
        for name in W:
            pr = rets @ W[name]
            sh, dd, _ = stats(pr)
            rows[name] = {"Return p.a.": (1 + pr.mean()) ** 252 - 1,
                          "Vol p.a.": pr.std() * np.sqrt(252), "Sharpe": sh, "Max drawdown": dd}
        st.dataframe(pd.DataFrame(rows).T.style.format("{:.2f}"), use_container_width=True)
        st.caption("Max Sharpe is fitted in-sample, so it is optimistic. Mixed currencies (AUD/USD) are not adjusted.")
