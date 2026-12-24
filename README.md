# Does cointegration pairs trading work on US large caps?

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)

A 20-year walk-forward study of 497 same-sector stock pairs, with placebo tests.

**Short answer: no.** After costs, the result cannot be told apart from zero. The reason is visible in the data: a pair that was cointegrated over the last two years is hardly more likely than any other pair to be cointegrated over the next two.

| Question | Result |
|---|---|
| Are there more cointegrated pairs than chance would give? | Some: 8.7% of pairs pass a 5% test, against 5.2% when nothing is there to find |
| Does cointegration persist? | Barely: 9.0% of cointegrated pairs pass again two years later, against 8.5% of the others |
| Does the strategy make money after costs? | No: net Sharpe of −0.03 or 0.13 depending on the rule, with t-statistics below 1 |
| Does it beat pairs picked at random? | Not clearly: it beats 37% or 91% of random portfolios depending on the rule |

## Results

### 1. Cointegration does not persist

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/1_persistence_dark.png">
  <img alt="Share of pairs passing the test over the following two years" src="figures/1_persistence.png">
</picture>

Trading a pair assumes that the relationship found in the past will hold. On real pairs, having been cointegrated adds 0.5 percentage points to the chance of being cointegrated next (95% confidence interval: −0.9 to +2.2, block bootstrap).

A negative result only counts if the test is able to find something. So I ran the same test on simulated pairs that are truly cointegrated: 29% to 99% of them are found again, depending on how fast the spread reverts.

### 2. Most "cointegrated" pairs are false positives

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/2_false_positives_dark.png">
  <img alt="Share of pairs passing the test in each window, against shuffled data" src="figures/2_false_positives.png">
</picture>

I shuffled the order of the days, using the same shuffle for every stock. This keeps the correlations between stocks but destroys any mean reversion, so every pair that still passes the test is luck. Luck accounts for about 60% of the pairs found in the real data.

### 3. The strategy earns nothing after costs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/3_strategy_vs_random_dark.png">
  <img alt="Growth of one dollar, and Sharpe ratio against random pairs" src="figures/3_strategy_vs_random.png">
</picture>

| Spread measured against | Sharpe before costs | After 5 bps | After 10 bps | Random pairs, after 5 bps |
|---|---|---|---|---|
| its 60-day rolling mean | 0.15 | −0.03 | −0.21 | 0.03 ± 0.17 |
| its mean over the formation period | 0.25 | 0.13 | 0.01 | −0.12 ± 0.19 |

I also varied the formation period (1, 2, 3 years) and the trading period (3, 6 months). Over these 12 configurations the net Sharpe goes from −0.33 to 0.48. The best one has a t-statistic of 2.13 and would look significant on its own, but the best of 12 strategies with no skill would already reach 0.38 on average.

### 4. The first version's star backtest could be luck

The first version of this project showcased a much prettier result: Visa against Mastercard, with a Sharpe of 1.12 before costs over 3.6 years. It was one of at least 40 configurations I had tried. Over the same length of time, the best of 40 strategies with no skill at all is expected to reach 1.16. The deflated Sharpe ratio is 0.47, where 0.95 is the usual bar.

## Method

- **Data:** 94 US large caps in 9 sectors, daily closes adjusted for dividends and splits, 2004 to 2026 (Yahoo Finance).
- **Walk-forward:** pairs are selected and hedge ratios fixed on 2 years of data, then traded over the next 6 months. This is repeated 41 times.
- **Selection:** Engle-Granger test at 5% (one lag, first stock regressed on the second), spread half-life between 2 and 40 days, positive hedge ratio, each stock used in one pair only, 20 pairs at most.
- **Trading rule:** enter when the spread is 2 standard deviations away from its mean, exit at 0.5, stop at 3.5. A position decided at the close earns from the next day.
- **Costs:** 5 basis points on every amount bought or sold.

## Mistakes I found in my first version

- **Hidden 21x leverage.** Returns were divided by 1 + β instead of 1 + |β|. One pair with β = −0.91 was therefore leveraged 21 times and lost everything. It took the volatility of a 12-pair portfolio from 3.8% to 25%, and I had blamed poor risk management.
- **A stop-loss that did nothing.** The day after a stop, the spread was still beyond the entry threshold, so the position was reopened. This happened after 52 stops out of 53.
- **Missing data without a warning.** Yahoo drops tickers when too many are requested at once, so results could change from one run to the next. The program now stops if a single ticker is missing.

Each of them now has a test that fails if the mistake comes back. Another test changes future prices and checks that no past trade moves.

## Limits

- **Survivorship bias.** The universe is made of today's large caps, so companies that collapsed are absent. This should flatter the strategy, which makes the negative result more convincing, not less.
- **Slow relationships are hard to see.** With a 30-day half-life, two years of data reveal only 27% of truly cointegrated pairs. A weak and slow effect could exist without showing up here.
- **Costs are optimistic.** Stock-borrowing fees, market impact and the small daily rebalancing of the two legs are not included.
- **One market, daily prices.** The study says nothing about intraday trading or less liquid markets.

## Next step

The best of the 12 configurations uses 3 years of formation and a fixed mean. Choosing it now would be fitting the past. The fair test is to fix it in advance and run it once on data never used here, for example European stocks.

## Run it

```bash
pip install -r requirements.txt      # Python 3.12
python run_study.py                  # downloads the data the first time, then takes about 40 s
python -m unittest discover tests    # 17 tests
```

Every number on this page is printed by `run_study.py`, except those about the first version's mistakes.

## Code

```
run_study.py            the six questions of the study, one function each
src/data.py             download, cache and check prices
src/cointegration.py    Engle-Granger test on all pairs at once (matches statsmodels)
src/strategy.py         z-score, positions, returns and costs
src/walk_forward.py     test, select, trade, roll forward
src/controls.py         shuffled days, simulated pairs, random portfolios
src/stats.py            Sharpe, t-statistic, deflated Sharpe ratio
src/figures.py          the three figures above, for light and dark themes
tests/                  17 tests
```

Comments in the code are in French.

---

Research project, not investment advice.
