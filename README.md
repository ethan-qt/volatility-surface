# Volatility Surface

Measures a stock's volatility skew, term structure and full 3D volatility
surface (default: XOM). It backs out implied vol at each strike, fits a
quadratic and an SVI curve, computes the 25-delta risk reversal and butterfly,
and saves the numbers daily so you can see whether skew is rich or cheap versus
its own history. Data comes free from Yahoo Finance.

## Setup (one time)

1. Clone the repo and open the folder in VS Code (or any editor):
   ```
   git clone https://github.com/ethan-qt/volatility-surface.git
   cd volatility-surface
   ```
2. Open a terminal (in VS Code: **Terminal > New Terminal**).
3. Create a virtual environment and install the packages:

   Mac:
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   Windows:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   If VS Code asks "use this environment for the workspace?", click Yes.

## Running it

```
python vol_skew.py --synthetic      # test first: offline fake data
python vol_skew.py                  # live XOM options, expiry ~30 days out
python vol_skew.py --days 60        # pick a different expiry
python vol_skew.py --ticker SPY     # S&P 500, to compare
python vol_skew.py --ticker USO     # oil ETF, to compare
```

Each run prints the fit and metrics, and saves:
- `skew_<ticker>_<date>.html` - interactive chart; opens in your browser automatically
  (hover a dot for its strike, bid and ask; switch the x-axis between $ strike and
  log-moneyness). Add `--no-open` to stop it opening.
- `skew_<ticker>_<date>.png` - the same chart as a static image, for slides
- `chain_<ticker>_<date>.csv` - the cleaned options with their implied vols
- `skew_history.csv` - one row per ticker per day (live runs only)

Run it once a day during market hours (9:30am-4pm Eastern, ideally midday) for a few weeks. After 10+ saved
days it tells you which percentile today's risk reversal sits in.

## Reading the output

```
25d risk reversal   < 0   puts richer than calls  -> put skew  (normal for stocks)
                    > 0   calls richer than puts  -> call skew
25d butterfly       how much both wings are bid vs ATM (fat tails priced in)
SVI rho             tilt of the curve, -1 to +1 (sign matches the skew direction)
quadratic b         slope; quadratic c = curvature
```

## Things to keep in mind

- **This is Exxon's stock skew, not oil's.** Expect equity-style put skew:
  investors fear the share price falling. Comparing XOM, USO and SPY on the same
  day is a good way to see how skew differs between a stock, a commodity and an
  index.
- **Earnings:** if an earnings date falls before your expiry, both wings get
  bid and the curve looks more like a smile. Check XOM's earnings calendar.
- **Dividends:** XOM pays a quarterly dividend, so the script pulls its trailing
  12-month dividend yield to compute the forward. Override with `--div 0.035`.
- **Rates:** pulled from the 13-week T-bill yield (^IRX); falls back to `--rate`
  (default 4%).
- **American options:** XOM options can be exercised early, which Black-Scholes
  ignores. Using only out-of-the-money options keeps that error small.
- **Market hours:** Yahoo's bid/ask can be zero or stale when markets are closed,
  leaving few usable strikes. If you see "Only N usable options", rerun during
  market hours or loosen `--max-spread 0.8`.

## Term structure (all expiries at once)

`term_structure.py` runs the skew analysis on every expiry and lines them up by
time. It needs `vol_skew.py` in the same folder.

```
python term_structure.py --synthetic     # offline test
python term_structure.py                 # XOM, expiries from 7 days to ~1 year
python term_structure.py --max-days 730  # out to ~2 years
python term_structure.py --ticker SPY    # compare with the S&P 500
```

It prints a table (one row per expiry) and saves:
- `term_<ticker>_<date>.html` - interactive page with three views: vol term
  structure (ATM IV and forward vol), skew term structure (25d risk reversal),
  and the skew curve for each expiry on one chart
- `term_<ticker>_<date>.png` - the same three charts as one image
- `term_<ticker>_<date>.csv` - the table
- `surface_<ticker>_<date>.html` - 3D volatility surface you can rotate (opens
  automatically). Buttons switch to a straight-on skew view or term structure view.
- `surface_<ticker>_<date>.png` - the surface as a static image

On the surface, strikes are measured in standard deviations from the forward,
ln(K/F) / (ATM vol x sqrt(T)), so short and long expiries share one scale.
Hover any point to see its actual strike.

Expiries with too few usable options are skipped and listed as "skip".

## Tests

```
python -m unittest test_fit
```

Checks that the SVI fit recovers known curves, including short-dated steep ones
that an earlier version of the search got wrong. The scripts also warn you when a
fitted curve is more than 1 vol point away from the quotes near the forward.

## Example output (XOM, November 2026)

Volatility surface:

![XOM volatility surface](examples/xom_surface.png)

Term structure of vol and skew:

![XOM term structure](examples/xom_term_structure.png)
