"""
vol_skew.py - Measure and track the volatility skew on a stock (default: Exxon, XOM).

What it does, step by step:
  1. INPUTS     Pull an option chain (free, via Yahoo Finance) or load a CSV.
  2. CLEAN      Keep liquid, out-of-the-money (OTM) options, priced at bid-ask mid.
  3. IMPLIED VOL Back out the implied vol at each strike from Black-Scholes.
  4. FIT        Convert strikes to log-moneyness, fit a quadratic and an SVI curve.
  5. METRICS    25-delta risk reversal, 25-delta butterfly, 90/110 skew, SVI rho.
  6. TRACK      Append today's numbers to skew_history.csv and compare to history.

Data note: XOM options are free on Yahoo Finance and heavily traded, so the
curves are clean. Keep in mind this measures the skew of Exxon's STOCK, which
is usually equity-style put skew, not the skew of oil itself. Exxon pays a
dividend, so the script pulls its trailing dividend yield automatically.

Usage examples (run in the VS Code terminal):
  python vol_skew.py                          # XOM, expiry nearest 30 days
  python vol_skew.py --days 60                # expiry nearest 60 days
  python vol_skew.py --ticker SPY             # S&P 500, to compare
  python vol_skew.py --ticker USO             # oil ETF, to compare
  python vol_skew.py --csv my_chain.csv --spot 82.5 --expiry 2026-12-17
  python vol_skew.py --synthetic              # offline demo with fake data
"""

import argparse
import math
import os
from datetime import date, datetime

import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")  # save charts to files, no pop-up window needed
import matplotlib.pyplot as plt

HISTORY_FILE = "skew_history.csv"
MAX_MISS = 1.0  # warn if the SVI curve is further than this (vol pts) from nearby quotes


# ---------------------------------------------------------------------------
# Black-Scholes pieces
# ---------------------------------------------------------------------------
# We price off the FORWARD price F (Black-76 form). This works for an ETF
# (F = S * e^((r - q) * T)) and also for options on a Brent future
# (there, F is just the futures price).

def bs_price(F, K, T, r, sigma, is_call):
    """Black-Scholes price of a European option, written on the forward."""
    if sigma <= 0 or T <= 0:
        intrinsic = max(F - K, 0) if is_call else max(K - F, 0)
        return math.exp(-r * T) * intrinsic
    d1 = (math.log(F / K) + 0.5 * sigma**2 * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    df = math.exp(-r * T)
    if is_call:
        return df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def bs_delta(F, K, T, sigma, is_call):
    """Forward delta: roughly how much the option moves per $1 in the forward."""
    d1 = (math.log(F / K) + 0.5 * sigma**2 * T) / (sigma * math.sqrt(T))
    return norm.cdf(d1) if is_call else norm.cdf(d1) - 1


def implied_vol(price, F, K, T, r, is_call):
    """'Back out' the implied vol: find the sigma where model price = market price.

    There's no formula for this, so we search between 1% and 500% vol using
    Brent's method (a root-finder - no relation to Brent crude!).
    """
    df = math.exp(-r * T)
    intrinsic = df * (max(F - K, 0) if is_call else max(K - F, 0))
    if price <= intrinsic + 1e-8:
        return np.nan  # price below intrinsic value: no vol can explain it
    try:
        return brentq(lambda s: bs_price(F, K, T, r, s, is_call) - price, 0.01, 5.0)
    except ValueError:
        return np.nan


# ---------------------------------------------------------------------------
# Step 1: inputs
# ---------------------------------------------------------------------------

def get_risk_free_rate(default):
    """Try to pull the 13-week T-bill yield (^IRX). Fall back to the default."""
    try:
        import yfinance as yf
        hist = yf.Ticker("^IRX").history(period="5d")
        if not hist.empty:
            return float(hist["Close"].iloc[-1]) / 100
    except Exception:
        pass
    return default


def get_dividend_yield(ticker, spot):
    """Trailing 12-month dividends divided by today's price (e.g. ~0.035 = 3.5%).

    Dividends matter: they lower the forward price, because the stock drops
    by the dividend amount when it goes ex-dividend.
    """
    try:
        import yfinance as yf
        divs = yf.Ticker(ticker).dividends
        if divs.empty:
            return 0.0
        cutoff = divs.index[-1] - pd.Timedelta(days=365)
        return float(divs[divs.index > cutoff].sum()) / spot
    except Exception:
        print("  (Couldn't fetch dividends; using 0. Set --div to override.)")
        return 0.0


def fetch_yahoo_chain(ticker, target_days):
    """Download the option chain for the expiry closest to target_days away."""
    import yfinance as yf

    tk = yf.Ticker(ticker)
    expiries = tk.options
    if not expiries:
        raise SystemExit(f"No options found for {ticker}.")

    today = date.today()
    # Skip anything under 7 days: very short-dated IVs are noisy
    choices = [e for e in expiries
               if (datetime.strptime(e, "%Y-%m-%d").date() - today).days >= 7]
    expiry = min(choices, key=lambda e: abs(
        (datetime.strptime(e, "%Y-%m-%d").date() - today).days - target_days))

    chain = tk.option_chain(expiry)
    calls = chain.calls.assign(type="call")
    puts = chain.puts.assign(type="put")
    df = pd.concat([calls, puts])[["strike", "bid", "ask", "volume", "openInterest", "type"]]

    spot = tk.history(period="1d")["Close"].iloc[-1]
    return df, float(spot), datetime.strptime(expiry, "%Y-%m-%d").date()


def load_csv_chain(path):
    """Load a chain from CSV. Needed columns: strike, bid, ask, type (call/put).
    Optional: volume, openInterest."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["type"] = df["type"].str.lower().str.strip()
    for col in ["volume", "openInterest"]:
        if col not in df.columns:
            df[col] = np.nan
    return df


def make_synthetic_chain(spot=80.0, T=30 / 365, r=0.04):
    """Fake but realistic oil chain with call skew, for testing offline."""
    rng = np.random.default_rng(7)
    true = dict(a=0.006, b=0.06, rho=0.35, m=0.02, s=0.08)  # rho > 0 -> call skew
    F = spot * math.exp(r * T)
    rows = []
    for K in np.arange(round(spot * 0.75), round(spot * 1.30), 1.0):
        k = math.log(K / F)
        iv = math.sqrt(svi_total_variance(k, **true) / T)
        for is_call in (True, False):
            mid = bs_price(F, K, T, r, iv, is_call) * (1 + rng.normal(0, 0.01))
            half = max(0.02, 0.03 * mid)
            rows.append(dict(strike=K, bid=max(mid - half, 0), ask=mid + half,
                             volume=int(rng.integers(5, 500)), openInterest=100,
                             type="call" if is_call else "put"))
    return pd.DataFrame(rows), true


# ---------------------------------------------------------------------------
# Step 2: clean
# ---------------------------------------------------------------------------

def clean_chain(df, F, max_rel_spread):
    df = df.copy()
    df = df[(df["bid"] > 0) & (df["ask"] > df["bid"])]       # needs a real two-sided market
    df["mid"] = (df["bid"] + df["ask"]) / 2                  # midpoint, not last trade
    df = df[(df["ask"] - df["bid"]) / df["mid"] <= max_rel_spread]  # drop very wide spreads
    # Keep only OTM: puts below the forward, calls above it
    otm = ((df["type"] == "put") & (df["strike"] < F)) | \
          ((df["type"] == "call") & (df["strike"] >= F))
    return df[otm].sort_values("strike").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 4: curve fits
# ---------------------------------------------------------------------------

def fit_quadratic(k, iv, weights):
    """IV(k) = a + b*k + c*k^2.  a = ATM level, b = skew slope, c = smile curvature."""
    c, b, a = np.polyfit(k, iv, 2, w=weights)
    return a, b, c


def svi_total_variance(k, a, b, rho, m, s):
    """SVI: total variance w(k) = IV^2 * T as a function of log-moneyness k."""
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s**2))


def fit_svi(k, iv, T, weights):
    """Find the 5 SVI parameters that best match the market implied vols.

    Two rules keep the curve sensible, and both are built into the search:
      - total variance is never negative: search over its lowest point (low >= 0)
      - wings are never steeper than theory allows: b * (1 + |rho|) <= 4 / T
    """
    k, iv = np.asarray(k, float), np.asarray(iv, float)
    root_w = np.sqrt(weights)

    def unpack(x):
        low, wing, rho, m, s = x
        b = wing / (1 + abs(rho))
        return low - b * s * math.sqrt(1 - rho**2), b, rho, m, s

    def misses(x):
        # Compare in vol points (what traders look at), so both wings count
        model_iv = np.sqrt(np.maximum(svi_total_variance(k, *unpack(x)), 1e-10) / T)
        return 100 * root_w * (model_iv - iv)

    lower, upper = [0, 1e-4, -0.999, -1, 1e-3], [5, min(4 / T, 10), 0.999, 1, 2]
    order = np.argsort(k)
    atm_var = max(float(np.interp(0, k[order], iv[order])) ** 2 * T, 1e-4)

    best = None
    # There can be several "locally best" curves, so try different starting points
    for rho0 in (-0.7, 0.0, 0.5):
        for s0 in (0.02, 0.08, 0.25):
            x0 = np.clip([atm_var / 2, atm_var / s0, rho0, 0, s0], np.add(lower, 1e-6), np.subtract(upper, 1e-6))
            res = least_squares(misses, x0, bounds=(lower, upper), x_scale=[0.01, 0.1, 0.5, 0.05, 0.1], max_nfev=1000)
            if best is None or res.cost < best.cost:
                best = res
    return dict(zip(["a", "b", "rho", "m", "s"], map(float, unpack(best.x))))


def fit_miss(k, iv, T, p, n=6):
    """Average gap, in vol points, between the curve and the n quotes nearest the forward."""
    k, iv = np.asarray(k, float), np.asarray(iv, float)
    near = np.argsort(np.abs(k))[:n]
    return 100 * float(np.mean(np.abs(svi_iv(k[near], T, p) - iv[near])))


def svi_iv(k, T, p):
    return np.sqrt(np.maximum(svi_total_variance(k, **p), 1e-10) / T)


# ---------------------------------------------------------------------------
# Step 5: metrics
# ---------------------------------------------------------------------------

def strike_for_delta(target, F, T, p, is_call):
    """Find the strike whose delta (using the fitted SVI vol there) = target."""
    def f(K):
        sigma = svi_iv(math.log(K / F), T, p)
        return bs_delta(F, K, T, sigma, is_call) - target
    return brentq(f, F * 0.2, F * 5.0)


def skew_metrics(F, T, p):
    K_c25 = strike_for_delta(0.25, F, T, p, True)
    K_p25 = strike_for_delta(-0.25, F, T, p, False)
    iv_c25 = svi_iv(math.log(K_c25 / F), T, p)
    iv_p25 = svi_iv(math.log(K_p25 / F), T, p)
    iv_atm = svi_iv(0.0, T, p)
    iv_90 = svi_iv(math.log(0.9), T, p)
    iv_110 = svi_iv(math.log(1.1), T, p)
    return {
        "atm_iv": iv_atm,
        "iv_25d_call": iv_c25,
        "iv_25d_put": iv_p25,
        "rr_25d": iv_c25 - iv_p25,                   # >0 call skew, <0 put skew
        "bf_25d": (iv_c25 + iv_p25) / 2 - iv_atm,    # how much both wings are bid
        "skew_90_110": iv_90 - iv_110,               # >0 put skew, <0 call skew
        "svi_rho": p["rho"],
        "strike_25d_call": K_c25,
        "strike_25d_put": K_p25,
    }


# ---------------------------------------------------------------------------
# Step 6: history
# ---------------------------------------------------------------------------

def update_history(row):
    hist = pd.read_csv(HISTORY_FILE) if os.path.exists(HISTORY_FILE) else pd.DataFrame()
    # One row per ticker per day (rerunning the same day overwrites)
    if not hist.empty:
        hist = hist[~((hist["date"] == row["date"]) & (hist["ticker"] == row["ticker"]))]
    hist = pd.concat([hist, pd.DataFrame([row])], ignore_index=True)
    hist.to_csv(HISTORY_FILE, index=False)
    return hist[hist["ticker"] == row["ticker"]]


def percentile_vs_history(series, value):
    return (series < value).mean() * 100


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------

def plot_skew(chain, F, T, quad, svi_p, metrics, title, out_path):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    puts = chain[chain["type"] == "put"]
    calls = chain[chain["type"] == "call"]
    ax.scatter(puts["k"], puts["iv"] * 100, label="Market IV - OTM puts", color="#c2410c", zorder=3)
    ax.scatter(calls["k"], calls["iv"] * 100, label="Market IV - OTM calls", color="#1d4ed8", zorder=3)

    grid = np.linspace(chain["k"].min() - 0.03, chain["k"].max() + 0.03, 200)
    a, b, c = quad
    ax.plot(grid, (a + b * grid + c * grid**2) * 100, "--", color="#6b7280", label="Quadratic fit")
    ax.plot(grid, svi_iv(grid, T, svi_p) * 100, color="#111827", lw=2, label="SVI fit")

    for K, lab in [(metrics["strike_25d_put"], "25d put"), (metrics["strike_25d_call"], "25d call")]:
        ax.axvline(math.log(K / F), color="#9ca3af", lw=0.8, ls=":")
        ax.text(math.log(K / F), ax.get_ylim()[1], f" {lab}\n K={K:.2f}", va="top", fontsize=8, color="#4b5563")
    ax.axvline(0, color="#9ca3af", lw=0.8)

    ax.set_xlabel("Log-moneyness  k = ln(K / F)      (left = downside, right = upside)")
    ax.set_ylabel("Implied volatility (%)")
    ax.set_title(title)
    txt = (f"ATM IV {metrics['atm_iv']*100:.1f}%   |   25d RR {metrics['rr_25d']*100:+.2f} vol pts   |   "
           f"25d BF {metrics['bf_25d']*100:+.2f}   |   SVI rho {metrics['svi_rho']:+.2f}")
    fig.text(0.5, 0.01, txt, ha="center", fontsize=9)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Volatility skew model")
    ap.add_argument("--ticker", default="XOM", help="Yahoo ticker (default XOM = Exxon Mobil)")
    ap.add_argument("--days", type=int, default=30, help="Target days to expiry (default 30)")
    ap.add_argument("--csv", help="Load chain from CSV instead of Yahoo")
    ap.add_argument("--spot", type=float, help="Underlying/futures price (needed with --csv)")
    ap.add_argument("--expiry", help="Expiry date YYYY-MM-DD (needed with --csv)")
    ap.add_argument("--futures", action="store_true",
                    help="CSV chain is options on a future: treat --spot as the forward")
    ap.add_argument("--rate", type=float, default=0.04,
                    help="Fallback risk-free rate if ^IRX can't be fetched (default 0.04)")
    ap.add_argument("--div", type=float, default=None,
                    help="Dividend yield, e.g. 0.035. Default: pulled from Yahoo (trailing 12 months)")
    ap.add_argument("--max-spread", type=float, default=0.5,
                    help="Drop options whose bid-ask spread exceeds this fraction of mid")
    ap.add_argument("--synthetic", action="store_true", help="Offline demo with fake data")
    args = ap.parse_args()

    # ---- Step 1: inputs --------------------------------------------------
    today = date.today()
    true_params = None
    if args.synthetic:
        r, T, spot, ticker, q = 0.04, 30 / 365, 80.0, "SYNTHETIC", 0.0
        raw, true_params = make_synthetic_chain(spot, T, r)
        expiry = date.fromordinal(today.toordinal() + 30)
        F = spot * math.exp((r - q) * T)
    else:
        r = get_risk_free_rate(args.rate)
        if args.csv:
            if args.spot is None or args.expiry is None:
                raise SystemExit("--csv needs --spot and --expiry")
            raw, spot = load_csv_chain(args.csv), args.spot
            expiry = datetime.strptime(args.expiry, "%Y-%m-%d").date()
            ticker = os.path.splitext(os.path.basename(args.csv))[0]
        else:
            try:
                raw, spot, expiry = fetch_yahoo_chain(args.ticker, args.days)
            except SystemExit:
                raise
            except Exception as e:
                raise SystemExit(f"Couldn't download {args.ticker} from Yahoo Finance "
                                 f"(check your internet, or run 'pip install -U yfinance').\n{e}")
            ticker = args.ticker
        if args.div is not None:
            q = args.div
        elif args.csv or args.futures:
            q = 0.0
        else:
            q = get_dividend_yield(args.ticker, spot)
        T = max((expiry - today).days, 1) / 365
        F = spot if args.futures else spot * math.exp((r - q) * T)

    print(f"\n{ticker}  spot {spot:.2f}  forward {F:.2f}  expiry {expiry}  "
          f"T = {T*365:.0f} days  r = {r*100:.2f}%  div yield = {q*100:.2f}%")

    # ---- Step 2: clean ---------------------------------------------------
    chain = clean_chain(raw, F, args.max_spread)

    # ---- Step 3: implied vols -------------------------------------------
    chain["iv"] = [implied_vol(row.mid, F, row.strike, T, r, row.type == "call")
                   for row in chain.itertuples()]
    chain = chain.dropna(subset=["iv"])
    chain = chain[(chain["iv"] > 0.02) & (chain["iv"] < 3.0)].reset_index(drop=True)
    if len(chain) < 5:
        raise SystemExit(f"Only {len(chain)} usable options after cleaning - try another "
                         f"expiry (--days) or loosen --max-spread.")
    print(f"Usable OTM options: {len(chain)} "
          f"({(chain['type']=='put').sum()} puts, {(chain['type']=='call').sum()} calls)")

    # ---- Step 4: fit -----------------------------------------------------
    chain["k"] = np.log(chain["strike"] / F)
    # Weight tighter (more reliable) quotes more heavily
    rel_spread = (chain["ask"] - chain["bid"]) / chain["mid"]
    weights = 1 / np.maximum(rel_spread, 0.01)
    weights = weights / weights.mean()

    quad = fit_quadratic(chain["k"].values, chain["iv"].values, np.sqrt(weights.values))
    svi_p = fit_svi(chain["k"].values, chain["iv"].values, T, weights.values)

    miss = fit_miss(chain["k"].values, chain["iv"].values, T, svi_p)
    if miss > MAX_MISS:
        print(f"\nWARNING: the SVI curve is {miss:.1f} vol pts away from the quotes near the forward. "
              f"Don't trust the numbers below.")

    # ---- Step 5: metrics -------------------------------------------------
    m = skew_metrics(F, T, svi_p)

    print("\nQuadratic fit   IV(k) = a + b*k + c*k^2")
    print(f"  a (ATM level)  {quad[0]*100:7.2f}%")
    print(f"  b (slope)      {quad[1]:+7.3f}   {'call skew' if quad[1] > 0 else 'put skew'}")
    print(f"  c (curvature)  {quad[2]:+7.3f}")
    print("\nSVI parameters")
    for key, val in svi_p.items():
        extra = f"   (true {true_params[key]:+.4f})" if true_params else ""
        print(f"  {key:<4} {val:+.4f}{extra}")
    print("\nSkew metrics (vol points)")
    print(f"  ATM IV                 {m['atm_iv']*100:6.2f}%")
    print(f"  25d call IV            {m['iv_25d_call']*100:6.2f}%   (strike {m['strike_25d_call']:.2f})")
    print(f"  25d put IV             {m['iv_25d_put']*100:6.2f}%   (strike {m['strike_25d_put']:.2f})")
    print(f"  25d risk reversal      {m['rr_25d']*100:+6.2f}    "
          f"{'calls richer -> call skew' if m['rr_25d'] > 0 else 'puts richer -> put skew'}")
    print(f"  25d butterfly          {m['bf_25d']*100:+6.2f}")
    print(f"  90/110 skew            {m['skew_90_110']*100:+6.2f}")

    # ---- Step 6: track over time ----------------------------------------
    row = {"date": today.isoformat(), "ticker": ticker, "expiry": expiry.isoformat(),
           "days": round(T * 365), "spot": spot, "forward": F,
           **{key: round(val, 6) for key, val in m.items()}}
    if not args.synthetic:
        hist = update_history(row)
        n = len(hist)
        print(f"\nHistory: {n} day(s) saved in {HISTORY_FILE}")
        if n >= 10:
            pct = percentile_vs_history(hist["rr_25d"], m["rr_25d"])
            avg = hist["rr_25d"].mean() * 100
            print(f"  25d RR today {m['rr_25d']*100:+.2f} vs average {avg:+.2f} "
                  f"-> {pct:.0f}th percentile of saved history")
        else:
            print("  Run daily; percentiles appear once 10+ days are saved.")

    out = f"skew_{ticker}_{today.isoformat()}.png"
    plot_skew(chain, F, T, quad, svi_p, m,
              f"{ticker} volatility skew  -  expiry {expiry} ({T*365:.0f} days)", out)
    chain.to_csv(f"chain_{ticker}_{today.isoformat()}.csv", index=False)
    print(f"\nSaved chart  {out}\nSaved data   chain_{ticker}_{today.isoformat()}.csv\n")


if __name__ == "__main__":
    main()
