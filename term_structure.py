"""
term_structure.py - Volatility term structure: how implied vol changes with time to expiry.

It runs the same skew analysis as vol_skew.py on EVERY expiry (not just one),
then lines the results up by time:
  - ATM implied vol per expiry       -> the vol term structure
  - Forward vol between expiries     -> what vol the market expects in each window
  - 25-delta risk reversal per expiry -> the term structure of skew
  - The skew curve for each expiry   -> slices of the volatility surface

Usage (VS Code terminal, with (.venv) active):
  python term_structure.py                    # XOM, all expiries up to ~1 year
  python term_structure.py --max-days 730     # out to ~2 years
  python term_structure.py --ticker SPY       # compare with the S&P 500
  python term_structure.py --synthetic        # offline demo with fake data
"""

import argparse
import json
import math
import os
from datetime import date, datetime

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reuse the building blocks from the skew script (must be in the same folder)
from vol_skew import (bs_price, implied_vol, clean_chain, fit_quadratic, fit_svi, fit_miss, MAX_MISS,
                      svi_iv, svi_total_variance, skew_metrics,
                      get_risk_free_rate, get_dividend_yield)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def fetch_all_expiries(ticker, min_days, max_days):
    """Download the chain for every expiry between min_days and max_days away."""
    import yfinance as yf
    tk = yf.Ticker(ticker)
    spot = float(tk.history(period="1d")["Close"].iloc[-1])
    today = date.today()
    out = []
    for e in tk.options:
        exp = datetime.strptime(e, "%Y-%m-%d").date()
        days = (exp - today).days
        if min_days <= days <= max_days:
            ch = tk.option_chain(e)
            df = pd.concat([ch.calls.assign(type="call"), ch.puts.assign(type="put")])
            out.append((exp, df[["strike", "bid", "ask", "volume", "openInterest", "type"]]))
    return spot, out


def make_synthetic_surface(spot=100.0, r=0.04):
    """Fake surface: upward-sloping vol (calm market) and skew that flattens with time."""
    rng = np.random.default_rng(11)
    today = date.today()
    out = []
    for days in (9, 16, 30, 44, 72, 107, 163, 254, 345):
        T = days / 365
        atm = 0.24 - 0.06 * math.exp(-T / 0.25)      # short end 18%, drifts toward 24%
        tilt = -0.11 / T**0.75                         # skew in vol pts shrinks with expiry
        F = spot * math.exp(r * T)
        rows = []
        width = 0.10 + 0.35 * math.sqrt(T)
        step = 1.0 if days < 60 else 2.5               # tighter strikes near-term, like real chains
        for K in np.arange(round(spot * (1 - width)), round(spot * (1 + width)), step):
            k = math.log(K / F)
            iv = max(atm + tilt * k + 0.3 * k * k / T**0.5, 0.05)
            for is_call in (True, False):
                mid = bs_price(F, K, T, r, iv, is_call) * (1 + rng.normal(0, 0.01))
                half = max(0.02, 0.03 * mid)
                rows.append(dict(strike=K, bid=max(mid - half, 0), ask=mid + half,
                                 volume=50, openInterest=100,
                                 type="call" if is_call else "put"))
        out.append((date.fromordinal(today.toordinal() + days), pd.DataFrame(rows)))
    return spot, out


# ---------------------------------------------------------------------------
# One expiry -> one row of the term structure
# ---------------------------------------------------------------------------

def analyze_expiry(raw, spot, expiry, r, q, max_spread, min_options):
    today = date.today()
    T = max((expiry - today).days, 1) / 365
    F = spot * math.exp((r - q) * T)

    chain = clean_chain(raw, F, max_spread)
    chain["iv"] = [implied_vol(row.mid, F, row.strike, T, r, row.type == "call")
                   for row in chain.itertuples()]
    chain = chain.dropna(subset=["iv"])
    chain = chain[(chain["iv"] > 0.02) & (chain["iv"] < 3.0)].reset_index(drop=True)
    if len(chain) < min_options:
        return None, f"only {len(chain)} usable options"

    chain["k"] = np.log(chain["strike"] / F)
    rel_spread = (chain["ask"] - chain["bid"]) / chain["mid"]
    weights = 1 / np.maximum(rel_spread, 0.01)
    weights = (weights / weights.mean()).values

    quad = fit_quadratic(chain["k"].values, chain["iv"].values, np.sqrt(weights))
    svi_p = fit_svi(chain["k"].values, chain["iv"].values, T, weights)
    m = skew_metrics(F, T, svi_p)

    # Skew curve to draw for this expiry (in % of forward, so expiries line up)
    grid = np.linspace(chain["k"].min(), chain["k"].max(), 60)
    curve = [dict(m=round(math.exp(g) * 100, 2), iv=round(float(svi_iv(g, T, svi_p)) * 100, 2))
             for g in grid]

    row = dict(expiry=expiry.isoformat(), days=round(T * 365), T=T, forward=F,
               n_options=len(chain), atm_iv=m["atm_iv"], rr_25d=m["rr_25d"],
               bf_25d=m["bf_25d"], skew_90_110=m["skew_90_110"], svi_rho=m["svi_rho"],
               svi_s=svi_p["s"],
               fit_miss=fit_miss(chain["k"].values, chain["iv"].values, T, svi_p))
    # Raw market points, in % of forward, for plotting on the surface
    mkt = [dict(m=round(math.exp(kk) * 100, 2), iv=round(v * 100, 2))
           for kk, v in zip(chain["k"], chain["iv"])]
    return dict(row=row, curve=curve, svi=svi_p, T=T, mkt=mkt), None


def add_forward_vols(df):
    """Forward vol between consecutive expiries, using:
         total variance = IV^2 * T   (this adds up over time)
         fwd vol = sqrt( (IV2^2*T2 - IV1^2*T1) / (T2 - T1) )
    """
    tv = df["atm_iv"] ** 2 * df["T"]
    fwd = [df["atm_iv"].iloc[0]]  # first window: from today to first expiry
    for i in range(1, len(df)):
        dv, dt = tv.iloc[i] - tv.iloc[i - 1], df["T"].iloc[i] - df["T"].iloc[i - 1]
        fwd.append(math.sqrt(dv / dt) if dv > 0 and dt > 0 else np.nan)
    df["total_var"] = tv
    df["fwd_vol"] = fwd
    return df


def describe_shape(df):
    short = df["atm_iv"].iloc[0]
    long_ = df["atm_iv"].iloc[-1]
    diff = (long_ - short) * 100
    if diff > 1:
        return f"Upward sloping (contango): long-dated vol is {diff:.1f} pts above short-dated - a calm-market shape."
    if diff < -1:
        return f"Inverted (backwardation): short-dated vol is {-diff:.1f} pts above long-dated - a stress shape."
    return "Roughly flat: short- and long-dated vol are within 1 pt of each other."


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def plot_png(df, curves, ticker, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    ax = axes[0]
    ax.plot(df["days"], df["atm_iv"] * 100, "o-", color="#111827", lw=2, label="ATM implied vol")
    ax.step(df["days"], df["fwd_vol"] * 100, where="pre", color="#6b7280", ls="--", label="Forward vol (between expiries)")
    ax.set_title("Vol term structure")
    ax.set_xlabel("Days to expiry"); ax.set_ylabel("Implied volatility (%)")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(df["days"], df["rr_25d"] * 100, "o-", color="#c2410c", lw=2)
    ax.axhline(0, color="#9ca3af", lw=0.8)
    ax.set_title("Skew term structure (25d risk reversal)")
    ax.set_xlabel("Days to expiry"); ax.set_ylabel("Call IV - put IV (vol pts)")
    ax.grid(alpha=0.25)

    ax = axes[2]
    cmap = plt.get_cmap("viridis")
    for i, (d, cv) in enumerate(curves):
        ax.plot([p["m"] for p in cv], [p["iv"] for p in cv], color=cmap(i / max(len(curves) - 1, 1)),
                lw=1.6, label=f"{d}d")
    ax.axvline(100, color="#9ca3af", lw=0.8)
    ax.set_title("Skew curve for each expiry")
    ax.set_xlabel("Strike as % of forward"); ax.set_ylabel("Implied volatility (%)")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.25)

    fig.suptitle(f"{ticker} volatility term structure - {date.today().isoformat()}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_html(df, curves, ticker, shape_text, spot, out_path):
    data = dict(
        days=df["days"].tolist(),
        expiry=df["expiry"].tolist(),
        atm=[round(v * 100, 2) for v in df["atm_iv"]],
        fwd=[None if pd.isna(v) else round(v * 100, 2) for v in df["fwd_vol"]],
        rr=[round(v * 100, 2) for v in df["rr_25d"]],
        n=df["n_options"].tolist(),
        curves=[dict(days=d, pts=cv) for d, cv in curves],
    )
    first, last = df.iloc[0], df.iloc[-1]
    stats = [
        ("Shortest expiry ATM vol", f"{first['atm_iv']*100:.1f}%  ({first['days']}d)"),
        ("Longest expiry ATM vol", f"{last['atm_iv']*100:.1f}%  ({last['days']}d)"),
        ("Short 25d RR", f"{first['rr_25d']*100:+.2f}"),
        ("Long 25d RR", f"{last['rr_25d']*100:+.2f}"),
        ("Expiries used", f"{len(df)}"),
    ]
    stat_html = "".join(f'<div class="stat"><div class="lbl">{l}</div><div class="val">{v}</div></div>'
                        for l, v in stats)

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{ticker} Term Structure</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
:root{{--bg:#fafaf9;--card:#fff;--ink:#1c1917;--mute:#78716c;--line:#e7e5e4;--a:#1c1917;--b:#78716c;--c:#c2410c;}}
@media (prefers-color-scheme:dark){{:root{{--bg:#0c0a09;--card:#1c1917;--ink:#f5f5f4;--mute:#a8a29e;--line:#292524;--a:#f5f5f4;--b:#a8a29e;--c:#fb923c;}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;}}
.wrap{{max-width:1000px;margin:0 auto;padding:24px 16px;}}
h1{{font-size:22px;margin:0 0 2px}} .sub{{color:var(--mute);margin-bottom:18px}}
.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin-bottom:16px}}
.stat{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}}
.lbl{{font-size:12px;color:var(--mute)}} .val{{font-size:19px;font-weight:600;font-variant-numeric:tabular-nums}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin-bottom:14px}}
.bar{{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px}}
.verdict{{font-weight:600}}
button{{border:1px solid var(--line);background:var(--bg);color:var(--ink);border-radius:8px;padding:6px 12px;cursor:pointer;font:inherit;font-size:13px}}
button.on{{background:var(--ink);color:var(--bg)}}
.chart{{position:relative;height:440px}}
.note{{color:var(--mute);font-size:13px;margin-top:12px}}
</style></head><body><div class="wrap">
<h1>{ticker} volatility term structure</h1>
<div class="sub">Spot ${spot:.2f} &middot; run {date.today().isoformat()}</div>
<div class="stats">{stat_html}</div>
<div class="card">
  <div class="bar"><div class="verdict" id="v">{shape_text}</div>
  <div><button data-v="atm" class="on">Vol term structure</button>
  <button data-v="rr">Skew term structure</button>
  <button data-v="surf">Skew by expiry</button></div></div>
  <div class="chart"><canvas id="c"></canvas></div>
  <div class="note" id="note"></div>
</div></div>
<script>
const D={json.dumps(data)};
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const notes={{
 atm:'Solid line: at-the-money implied vol for each expiry. Dashed steps: forward vol, the vol the market expects only between one expiry and the next (from total variance = IV squared x time). A step that jumps up marks a window containing an event, like earnings. Hover a point for its expiry date.',
 rr:'25-delta risk reversal (25d call IV minus 25d put IV) for each expiry. Below zero means puts are pricier (put skew). It is usually most negative at short expiries and moves toward zero as expiry gets longer.',
 surf:'The fitted skew curve for every expiry, on one chart. Strikes are shown as % of each expiry\\'s forward price so curves line up. Short expiries (lighter) tend to be steeper; long ones (darker) flatter and higher. Click an expiry in the legend to hide it.'
}};
let chart, view='atm';
function shade(i,n){{const t=n>1?i/(n-1):0; const l=78-t*50; return `hsl(24,85%,${{l}}%)`;}}
function build(){{
  if(chart) chart.destroy();
  document.getElementById('note').textContent=notes[view];
  const grid={{color:css('--line')}}, tick={{color:css('--mute')}};
  let cfg;
  if(view==='atm'){{
    cfg={{type:'line',data:{{datasets:[
      {{label:'ATM implied vol',data:D.days.map((d,i)=>({{x:d,y:D.atm[i]}})),borderColor:css('--a'),backgroundColor:css('--a'),borderWidth:2.5,pointRadius:4}},
      {{label:'Forward vol',data:D.days.map((d,i)=>({{x:d,y:D.fwd[i]}})),borderColor:css('--b'),borderDash:[6,4],stepped:'before',pointRadius:0,borderWidth:1.5,spanGaps:true}}]}},
      options:{{scales:{{x:{{type:'linear',title:{{display:true,text:'Days to expiry',color:css('--mute')}},ticks:tick,grid}},
        y:{{title:{{display:true,text:'Implied volatility (%)',color:css('--mute')}},ticks:tick,grid}}}}}}}};
  }} else if(view==='rr'){{
    cfg={{type:'line',data:{{datasets:[
      {{label:'25d risk reversal',data:D.days.map((d,i)=>({{x:d,y:D.rr[i]}})),borderColor:css('--c'),backgroundColor:css('--c'),borderWidth:2.5,pointRadius:4}}]}},
      options:{{scales:{{x:{{type:'linear',title:{{display:true,text:'Days to expiry',color:css('--mute')}},ticks:tick,grid}},
        y:{{title:{{display:true,text:'Call IV minus put IV (vol pts)',color:css('--mute')}},ticks:tick,grid}}}}}}}};
  }} else {{
    const n=D.curves.length;
    cfg={{type:'line',data:{{datasets:D.curves.map((c,i)=>({{label:c.days+'d',data:c.pts.map(p=>({{x:p.m,y:p.iv}})),
        borderColor:shade(i,n),pointRadius:0,borderWidth:2}}))}},
      options:{{scales:{{x:{{type:'linear',title:{{display:true,text:'Strike as % of forward   (left = downside)',color:css('--mute')}},ticks:tick,grid}},
        y:{{title:{{display:true,text:'Implied volatility (%)',color:css('--mute')}},ticks:tick,grid}}}}}}}};
  }}
  cfg.options.maintainAspectRatio=false; cfg.options.animation=false;
  cfg.options.interaction={{mode:'nearest',intersect:false}};
  cfg.options.plugins={{legend:{{labels:{{color:css('--ink')}}}},tooltip:{{callbacks:{{
    title:it=>view==='surf'?`${{it[0].dataset.label}} expiry, strike ${{it[0].parsed.x}}% of forward`:
      (()=>{{const i=D.days.indexOf(it[0].parsed.x);return `${{D.expiry[i]}} (${{it[0].parsed.x}} days, ${{D.n[i]}} options)`;}})()
  }}}}}};
  chart=new Chart(document.getElementById('c'),cfg);
}}
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{{
  document.querySelectorAll('button').forEach(x=>x.classList.remove('on'));b.classList.add('on');view=b.dataset.v;build();}});
build();
</script></body></html>"""
    with open(out_path, "w") as f:
        f.write(html)


def std_moneyness(m_pct, T, atm_iv):
    """How many standard deviations a strike is from the forward:
         z = ln(K / F) / (ATM vol * sqrt(T))
    A 9-day option and a 1-year option at z = -1 are equally 'far' out of the
    money once you account for how much the stock can move in that time."""
    return math.log(m_pct / 100) / (atm_iv * math.sqrt(T))


def surface_grid(results, z_lo=-2.0, z_hi=2.0, n=41):
    """Evaluate each expiry's fitted SVI curve on a common grid.

    x = standardized moneyness z (-2 = two std devs below the forward),
    y = days to expiry, value = implied vol (%).
    Points beyond the strikes that actually traded for an expiry are left blank.
    Also returns the strike (% of forward) at each grid point, for hover text.
    """
    zs_axis = np.linspace(z_lo, z_hi, n)
    days, ivs, strikes = [], [], []
    for res in results:
        T, atm = res["T"], res["row"]["atm_iv"]
        ks = zs_axis * atm * math.sqrt(T)
        iv = svi_iv(ks, T, res["svi"]) * 100
        zmk = [std_moneyness(p["m"], T, atm) for p in res["mkt"]]
        lo, hi = min(zmk) - 0.1, max(zmk) + 0.1   # small margin past the outermost quote
        days.append(res["row"]["days"])
        ivs.append([round(float(v), 2) if lo <= z <= hi else None for z, v in zip(zs_axis, iv)])
        strikes.append([round(math.exp(k) * 100, 1) for k in ks])
    return zs_axis, days, ivs, strikes


def market_points_std(results, z_lo=-2.0, z_hi=2.0):
    out = dict(x=[], y=[], z=[], m=[])
    for res in results:
        T, atm = res["T"], res["row"]["atm_iv"]
        for p in res["mkt"]:
            z = std_moneyness(p["m"], T, atm)
            if z_lo - 0.1 <= z <= z_hi + 0.1:
                out["x"].append(round(z, 3)); out["y"].append(res["row"]["days"])
                out["z"].append(p["iv"]); out["m"].append(p["m"])
    return out


def plot_surface_png(results, ticker, out_path):
    xs, days, zs, _ = surface_grid(results)
    X, Y = np.meshgrid(xs, days)
    Z = np.ma.masked_invalid(np.array(zs, dtype=float))
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, Z, cmap="viridis", edgecolor="none", alpha=0.9)
    pts = market_points_std(results)
    ax.scatter(pts["x"], pts["y"], pts["z"], color="#c2410c", s=6)
    ax.set_xlabel("Std devs from forward  (left = downside)")
    ax.set_ylabel("Days to expiry")
    ax.set_zlabel("Implied vol (%)")
    ax.view_init(elev=25, azim=-125)
    ax.set_title(f"{ticker} volatility surface - {date.today().isoformat()}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_surface_html(results, ticker, spot, out_path):
    xs, days, zs, strikes = surface_grid(results)
    pts = market_points_std(results)
    data = dict(x=[round(v, 2) for v in xs], y=days, z=zs, k=strikes,
                mx=pts["x"], my=pts["y"], mz=pts["z"], mm=pts["m"])
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{ticker} Vol Surface</title>
<!-- 3D library: try the local copy in this folder first, then two online sources -->
<script src="plotly.min.js"></script>
<script>if(!window.Plotly)document.write('<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"><\\/script>');</script>
<script>if(!window.Plotly)document.write('<script src="https://unpkg.com/plotly.js-dist-min@2.35.2/plotly.min.js"><\\/script>');</script>
<style>
:root{{--bg:#fafaf9;--card:#fff;--ink:#1c1917;--mute:#78716c;--line:#e7e5e4;}}
@media (prefers-color-scheme:dark){{:root{{--bg:#0c0a09;--card:#1c1917;--ink:#f5f5f4;--mute:#a8a29e;--line:#292524;}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;}}
.wrap{{max-width:1050px;margin:0 auto;padding:24px 16px;}}
h1{{font-size:22px;margin:0 0 2px}} .sub{{color:var(--mute);margin-bottom:14px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px}}
#s{{height:640px}}
.bar{{display:flex;gap:8px;flex-wrap:wrap;margin:0 4px 6px}}
button{{border:1px solid var(--line);background:var(--bg);color:var(--ink);border-radius:8px;padding:6px 12px;cursor:pointer;font:inherit;font-size:13px}}
.note{{color:var(--mute);font-size:13px;margin-top:12px;line-height:1.6}}
</style></head><body><div class="wrap">
<h1>{ticker} volatility surface</h1>
<div class="sub">Spot ${spot:.2f} &middot; {len(results)} expiries &middot; run {date.today().isoformat()}</div>
<div class="card">
  <div class="bar">
    <button id="v1">3D view</button><button id="v2">Look along strikes (skew)</button>
    <button id="v3">Look along time (term structure)</button><button id="dots">Hide market points</button>
  </div>
  <div id="s"></div>
</div>
<div class="note">
<b>How to read it.</b> Each point on the surface is the implied vol for one strike and one expiry.
Drag to rotate, scroll to zoom, hover for exact values.<br>
&bull; <b>Left to right</b>: strikes, measured in standard deviations from the forward price, ln(K/F) / (ATM vol x sqrt(T)).
This puts a 1-week and a 1-year option on the same scale; hover to see the actual strike. Roughly, -1 is near the 15-delta put
region, 0 is at the money, +1 near the 15-delta call. Higher on the left means downside puts are pricier: the smirk.<br>
&bull; <b>Front to back</b> (days to expiry): the term structure. Rising toward longer expiries is the calm-market shape.<br>
&bull; Steep at short expiries, flatter at long ones: skew fades with time.<br>
&bull; Orange dots are the actual market implied vols; the surface is the fitted SVI curve for each expiry, joined across expiries.
Each expiry is drawn only across the strikes that actually traded, so short expiries cover a narrow band and long ones a wide band.
</div></div>
<script>
const D={json.dumps(data)};
window.onerror=(m)=>{{fail('The chart hit an error: '+m);}};
function fail(msg){{document.getElementById('s').innerHTML='<div style="padding:40px;color:#b91c1c;line-height:1.6">'+msg+
  '<br><br>The same surface is saved as <b>surface_{ticker}_{date.today().isoformat()}.png</b> in your vol_skew folder.</div>';}}
const gl=(()=>{{try{{const c=document.createElement('canvas');return !!(c.getContext('webgl')||c.getContext('experimental-webgl'));}}catch(e){{return false;}}}})();
if(!window.Plotly) fail('The 3D chart library (Plotly) could not be loaded. Make sure plotly.min.js is in the same folder as this page, or check your internet connection, then reload.');
else if(!gl) fail('Your browser has WebGL turned off, which 3D charts need. Try opening this file in Chrome.');
else {{
const dark=matchMedia('(prefers-color-scheme: dark)').matches;
const ink=dark?'#f5f5f4':'#1c1917', grid=dark?'#3f3a36':'#d6d3d1';
const ax=t=>({{title:{{text:t,font:{{color:ink}}}},tickfont:{{color:ink}},gridcolor:grid,zerolinecolor:grid,backgroundcolor:'rgba(0,0,0,0)'}});
const surf={{type:'surface',x:D.x,y:D.y,z:D.z,customdata:D.k,colorscale:'Viridis',opacity:0.92,connectgaps:false,
  colorbar:{{title:{{text:'IV %',font:{{color:ink}}}},tickfont:{{color:ink}},len:0.6}},
  contours:{{x:{{show:true,color:grid,width:1}},y:{{show:true,color:grid,width:1}}}},
  hovertemplate:'Strike %{{customdata}}% of forward  (%{{x:.1f}} std devs)<br>%{{y}} days<br>IV %{{z:.1f}}%<extra>SVI fit</extra>'}};
const dots={{type:'scatter3d',mode:'markers',x:D.mx,y:D.my,z:D.mz,customdata:D.mm,marker:{{size:3,color:'#ea580c'}},
  name:'Market IV',hovertemplate:'Strike %{{customdata}}% of forward<br>%{{y}} days<br>IV %{{z:.1f}}%<extra>market</extra>'}};
const cams={{v1:{{eye:{{x:-1.6,y:-1.6,z:0.9}}}},v2:{{eye:{{x:0,y:-2.4,z:0.25}}}},v3:{{eye:{{x:2.4,y:0,z:0.25}}}}}};
const layout={{paper_bgcolor:'rgba(0,0,0,0)',margin:{{l:0,r:0,t:0,b:0}},showlegend:false,
  scene:{{xaxis:ax('Std devs from forward (left = downside)'),yaxis:ax('Days to expiry'),zaxis:ax('Implied vol (%)'),camera:cams.v1,
    aspectmode:'manual',aspectratio:{{x:1.2,y:1.2,z:0.7}}}}}};
Plotly.newPlot('s',[surf,dots],layout,{{responsive:true,displaylogo:false}});
['v1','v2','v3'].forEach(id=>document.getElementById(id).onclick=()=>Plotly.relayout('s',{{'scene.camera':cams[id]}}));
let shown=true; document.getElementById('dots').onclick=e=>{{shown=!shown;Plotly.restyle('s',{{visible:shown}},[1]);
  e.target.textContent=shown?'Hide market points':'Show market points';}};
}}
</script></body></html>"""
    with open(out_path, "w") as f:
        f.write(html)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Volatility term structure")
    ap.add_argument("--ticker", default="XOM")
    ap.add_argument("--min-days", type=int, default=7, help="Skip expiries sooner than this")
    ap.add_argument("--max-days", type=int, default=400, help="Skip expiries later than this")
    ap.add_argument("--rate", type=float, default=0.04, help="Fallback risk-free rate")
    ap.add_argument("--div", type=float, default=None, help="Dividend yield; default from Yahoo")
    ap.add_argument("--max-spread", type=float, default=0.5)
    ap.add_argument("--min-options", type=int, default=8,
                    help="Skip an expiry with fewer usable options than this")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    if args.synthetic:
        ticker, r, q = "SYNTHETIC", 0.04, 0.0
        spot, expiries = make_synthetic_surface(r=r)
    else:
        ticker = args.ticker
        try:
            spot, expiries = fetch_all_expiries(ticker, args.min_days, args.max_days)
        except Exception as e:
            raise SystemExit(f"Couldn't download {ticker} from Yahoo Finance.\n{e}")
        r = get_risk_free_rate(args.rate)
        q = args.div if args.div is not None else get_dividend_yield(ticker, spot)

    print(f"\n{ticker}  spot {spot:.2f}  r = {r*100:.2f}%  div yield = {q*100:.2f}%")
    print(f"Found {len(expiries)} expiries between {args.min_days} and {args.max_days} days.\n")

    rows, curves, results = [], [], []
    for expiry, raw in expiries:
        res, why = analyze_expiry(raw, spot, expiry, r, q, args.max_spread, args.min_options)
        days = (expiry - date.today()).days
        if res is None:
            print(f"  skip {expiry} ({days}d): {why}")
            continue
        rows.append(res["row"])
        curves.append((res["row"]["days"], res["curve"]))
        results.append(res)
    results.sort(key=lambda r_: r_["row"]["days"])

    if len(rows) < 2:
        raise SystemExit("Need at least 2 usable expiries. Run during market hours, "
                         "or loosen --max-spread / --min-options.")

    df = add_forward_vols(pd.DataFrame(rows).sort_values("days").reset_index(drop=True))
    shape = describe_shape(df)

    print(f"\n{'Expiry':<12}{'Days':>6}{'Opts':>6}{'ATM IV':>9}{'Fwd vol':>9}{'25d RR':>9}{'25d BF':>9}")
    for r_ in df.itertuples():
        fv = "   n/a" if pd.isna(r_.fwd_vol) else f"{r_.fwd_vol*100:7.2f}%"
        flag = "  *thin fit" if r_.svi_s <= 0.0011 else ""
        if r_.fit_miss > MAX_MISS:
            flag += "  !bad fit"
        print(f"{r_.expiry:<12}{r_.days:>6}{r_.n_options:>6}{r_.atm_iv*100:8.2f}%{fv:>9}"
              f"{r_.rr_25d*100:+9.2f}{r_.bf_25d*100:+9.2f}{flag}")
    print(f"\n{shape}")
    if df["fwd_vol"].isna().any():
        print("n/a forward vol: total variance fell between two expiries - usually noisy quotes.")
    if (df["fit_miss"] > MAX_MISS).any():
        print(f"!bad fit: the curve is over {MAX_MISS:g} vol pt from the quotes near the forward; don't trust that row.")
    if (df["svi_s"] <= 0.0011).any():
        print("*thin fit: few points, SVI curve has a kink; trust the RR less for that expiry.")

    stamp = date.today().isoformat()
    png, html, csv = (f"term_{ticker}_{stamp}.png", f"term_{ticker}_{stamp}.html",
                      f"term_{ticker}_{stamp}.csv")
    surf_png, surf_html = f"surface_{ticker}_{stamp}.png", f"surface_{ticker}_{stamp}.html"
    plot_png(df, curves, ticker, png)
    write_html(df, curves, ticker, shape, spot, html)
    plot_surface_png(results, ticker, surf_png)
    write_surface_html(results, ticker, spot, surf_html)
    df.drop(columns=["T"]).to_csv(csv, index=False)
    print(f"\nSaved charts  {png}, {surf_png}"
          f"\nSaved interactive  {html}  (term structure)"
          f"\n                   {surf_html}  (3D surface)"
          f"\nSaved data   {csv}\n")
    if not args.no_open:
        import webbrowser
        webbrowser.open("file://" + os.path.abspath(html))
        webbrowser.open("file://" + os.path.abspath(surf_html))


if __name__ == "__main__":
    main()
