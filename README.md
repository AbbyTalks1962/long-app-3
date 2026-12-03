# Equity Screening Lab

Streamlit equity-screening application using the JANalytics SEC-derived US listed company dataset for the company universe and financial fundamentals, with Yahoo Finance prices for valuation ratios and historical price analysis.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data sources and coverage

- **Company universe and fundamentals:** [JANalytics/us-stock-universe](https://github.com/JANalytics/us-stock-universe), loaded from its published `us_listed_companies.csv` file. The full available US-listed company dataset is loaded; the app does not truncate the universe based on Yahoo price availability.
- **Current share prices:** Yahoo Finance via `yfinance`. The sidebar controls how many companies receive current-price lookups (default 1,500). This affects price-dependent metrics only; all JANalytics companies remain in the database.
- **Historical share prices:** Yahoo Finance via `yfinance`, used by the historical-price/backtest functions.
- Data is cached for up to 12 hours. Use **Refresh JANalytics + Yahoo data** to clear the cached dataset and price lookups.
- Missing values are not replaced with zero. Rows remain visible when SEC fundamentals or Yahoo prices are missing.

## Calculated measures

- **STA:** (net income − operating cash flow) / total assets.
- **SNOA:** estimated from operating assets and operating liabilities. Where a comparable total-liabilities field is not supplied, total liabilities are approximated as total assets less shareholders' equity; treat SNOA as an estimate.
- **GPA:** gross profit / total assets.
- **CFOA:** operating cash flow / total assets.
- **P/E:** market capitalization / positive net income.
- **P/B:** market capitalization / positive shareholders' equity.
- **Enterprise Yield:** operating income (EBIT) / enterprise value, where enterprise value = market capitalization + total debt − cash and investments.
- **Market capitalization:** latest Yahoo close × JANalytics shares outstanding. The share count and accounting inputs are SEC-derived and may be stale relative to the latest price.
- **Estimated Altman-style Z-score:** calculated only when required inputs are present. It is a screening estimate, not a definitive credit assessment, and may not be appropriate for financial firms.

## Screening strategies

- **Long Strategy:** removes the highest-STA portion of companies with calculable STA, then ranks lower P/E, higher Enterprise Yield, lower P/B, higher GPA, and higher CFOA.
- **Short Strategy:** retains the staged accounting-quality / risk screen and BUY/SELL recommendation workflow.
- Missing values remain missing and are ranked last for ranking metrics. Companies without enough data for a stage remain in the source universe and are identified as unranked rather than silently deleted.

## Historical analysis and limitations

- The app retains the existing Piotroski F-score / Beneish M-score calculations and quarterly historical-price backtest. These calculations require consecutive, comparable annual statement observations. JANalytics publishes a useful current-year and prior-year set of selected fields, but not every line item for enough years to calculate every quality score. The app therefore reports unavailable scores honestly; the quarterly quality-score backtest may not run when there are no complete annual pairs.
- Historical price returns use Yahoo adjusted prices. The present-day company universe is not a survivorship-bias-free historical universe, and delisted companies or past membership changes may be missing. Historical results should be treated as an educational simulation, not evidence that a strategy will outperform.
- JANalytics data is SEC-derived and subject to filing/tag coverage differences. Banks, insurers, REITs and other specialized issuers may not report comparable revenue or gross-profit fields. Annual fiscal periods differ by company; inspect the source period/date fields when comparing companies.
- Yahoo Finance access through `yfinance` is unofficial and may be delayed, incomplete or rate-limited. Current price lookup is batched and cached; companies without a returned price remain in the universe but cannot receive price-dependent valuation metrics.
- Historical prices, accounting data, and market capitalization can have timing mismatches. No taxes, market impact, or full portfolio rebalancing mechanics are modelled.

This app is an educational screening tool, not personalized investment advice. Review the data sources' terms and limitations before relying on any output.
