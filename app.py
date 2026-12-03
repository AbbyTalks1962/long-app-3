import yfinance as yf
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Equity Screening Lab", page_icon="📊", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:1.2rem;padding-bottom:2rem;max-width:1700px}
[data-testid="stMetric"]{background:rgba(120,140,160,.09);border:1px solid rgba(120,140,160,.28);padding:14px 16px;border-radius:12px;min-height:112px}
[data-testid="stMetricValue"]{font-weight:750}
[data-testid="stMetricLabel"]{font-weight:600}
h1,h2,h3{letter-spacing:-.025em}
[data-testid="stSidebar"]{border-right:1px solid #e8ebf0}
</style>
""", unsafe_allow_html=True)

JANALYTICS_CSV = "https://raw.githubusercontent.com/JANalytics/us-stock-universe/main/us_listed_companies.csv"
JANALYTICS_REPO = "https://github.com/JANalytics/us-stock-universe"
YAHOO_PRICE_SOURCE = "https://finance.yahoo.com/"

# Stable, distinct colours used for each sector across all charts and highlighted tables.
_SECTOR_PALETTE = (px.colors.qualitative.Dark24 + px.colors.qualitative.Set3 + px.colors.qualitative.Pastel1)

def sector_color_map(sectors):
    names = sorted(str(s) for s in sectors if pd.notna(s))
    return {name: _SECTOR_PALETTE[i % len(_SECTOR_PALETTE)] for i, name in enumerate(names)}

def style_sector_cells(frame, color_map):
    if frame is None or frame.empty or "Sector" not in frame.columns:
        return frame
    def _sector_style(value):
        color = color_map.get(str(value), "#f3f4f6")
        return f"background-color: {color}; color: #172033; font-weight: 600"
    return frame.style.map(_sector_style, subset=["Sector"])

def _norm_col(value):
    return "".join(ch.lower() for ch in str(value) if ch.isalnum())

def _pick_column(frame, candidates):
    lookup = {_norm_col(c): c for c in frame.columns}
    for candidate in candidates:
        key = _norm_col(candidate)
        if key in lookup:
            return lookup[key]
    # Allow common unit suffixes and small naming differences.
    for candidate in candidates:
        key = _norm_col(candidate)
        for normalized, original in lookup.items():
            if normalized.startswith(key) or key.startswith(normalized):
                return original
    return None

def _numeric_column(frame, candidates, default=np.nan):
    col = _pick_column(frame, candidates)
    if col is None:
        return pd.Series(default, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[col], errors="coerce")

def _money_millions(frame, display_candidates, raw_candidates):
    """Read a display column already in USD millions, or convert raw USD to millions."""
    display_col = _pick_column(frame, display_candidates)
    if display_col is not None:
        return pd.to_numeric(frame[display_col], errors="coerce")
    raw_col = _pick_column(frame, raw_candidates)
    if raw_col is not None:
        return pd.to_numeric(frame[raw_col], errors="coerce") / 1_000_000
    return pd.Series(np.nan, index=frame.index, dtype="float64")

@st.cache_data(ttl=12*60*60, show_spinner=False)
def load_janalytics_universe():
    """Load the full SEC-derived JANalytics US listed company dataset."""
    frame = pd.read_csv(JANALYTICS_CSV, low_memory=False)
    if frame.empty:
        raise RuntimeError("JANalytics returned an empty company dataset.")
    ticker_col = _pick_column(frame, ["Ticker", "Symbol", "Trading Symbol"])
    if ticker_col is None:
        raise RuntimeError("Could not identify the ticker column in the JANalytics CSV.")
    frame["Ticker"] = frame[ticker_col].astype(str).str.strip().str.upper()
    frame = frame[frame["Ticker"].notna() & frame["Ticker"].ne("") & frame["Ticker"].ne("NAN")].copy()
    company_col = _pick_column(frame, ["Issuer", "Company", "Company Name", "Name"])
    sector_col = _pick_column(frame, ["Sector", "GICS Sector"])
    industry_col = _pick_column(frame, ["SIC Industry", "Industry", "SIC Description", "Industry Name"])
    frame["Company"] = frame[company_col].fillna(frame["Ticker"]).astype(str) if company_col else frame["Ticker"]
    frame["Sector"] = frame[sector_col].fillna("Unclassified").astype(str) if sector_col else "Unclassified"
    frame["Industry"] = frame[industry_col].fillna("Unclassified").astype(str) if industry_col else "Unclassified"

    # JANalytics' display financial columns are in USD millions. Ratios are unit invariant.
    assets = _money_millions(frame, ["Total Assets ($M)"], ["Assets", "TotalAssets"])
    revenue = _money_millions(frame, ["Revenue ($M)"], ["Revenue", "TotalRevenue"])
    revenue_1 = _money_millions(frame, ["Revenue FY-1 ($M)", "Revenue FY 1 ($M)"], ["Revenue FY-1", "Revenue FY 1", "Revenue Previous FY"])
    revenue_2 = _money_millions(frame, ["Revenue FY-2 ($M)", "Revenue FY 2 ($M)"], ["Revenue FY-2", "Revenue FY 2"])
    net_income = _money_millions(frame, ["Net Income ($M)"], ["NetIncome", "Net Income"])
    net_income_1 = _money_millions(frame, ["NetIncome FY-1 ($M)", "Net Income FY-1 ($M)"], ["NetIncome FY-1", "Net Income FY-1", "Net Income Previous FY"])
    gross_profit = _money_millions(frame, ["Gross Profit ($M)"], ["GrossProfit", "Gross Profit"])
    ebit = _money_millions(frame, ["Operating Income ($M)"], ["OperatingIncome", "Operating Income"])
    ocf = _money_millions(frame, ["Operating Cash Flow ($M)"], ["OCF", "Operating Cash Flow"])
    capex = _money_millions(frame, ["CapEx ($M)"], ["CapEx", "Capital Expenditures"])
    equity = _money_millions(frame, ["Shareholders Equity ($M)"], ["Equity", "Shareholders Equity"])
    cash = _money_millions(frame, ["Cash & Investments ($M)"], ["Cash", "CashAndInvestments"])
    debt = _money_millions(frame, ["Total Debt ($M)"], ["TotalDebt", "Total Debt"])
    current_assets = _money_millions(frame, ["Current Assets ($M)"], ["AssetsCurrent", "Current Assets"])
    current_liabilities = _money_millions(frame, ["Current Liabilities ($M)"], ["LiabilitiesCurrent", "Current Liabilities"])
    retained = _money_millions(frame, ["Retained Earnings ($M)"], ["RetainedEarnings", "Retained Earnings"])
    shares_m = _money_millions(frame, ["Shares Outstanding (M)", "SharesOutstanding (M)"], ["SharesOutstanding"])
    diluted_shares_m = _numeric_column(frame, ["Diluted Shares (M)", "DilutedShares (M)", "DilutedShares"])
    public_float_m = _numeric_column(frame, ["Public Float ($M)", "PublicFloat"])

    frame["TotalAssets"] = assets
    frame["TotalRevenue"] = revenue
    frame["NetIncome"] = net_income
    frame["GrossProfit"] = gross_profit
    frame["EBIT"] = ebit
    frame["OperatingCashFlow"] = ocf
    frame["CapitalExpenditures"] = capex
    frame["StockholdersEquity"] = equity
    frame["CashAndEquivalents"] = cash
    frame["TotalDebt"] = debt
    frame["CurrentAssets"] = current_assets
    frame["CurrentLiabilities"] = current_liabilities
    frame["RetainedEarnings"] = retained
    frame["SharesOutstanding_M"] = shares_m
    frame["PublicFloat_M"] = public_float_m

    frame["STA"] = (net_income - ocf) / assets.where(assets.ne(0))
    # SNOA requires total liabilities. JANalytics exposes assets and equity, so this
    # is an explicitly labelled balance-sheet residual estimate, not a reported tag.
    total_liabilities_est = assets - equity
    frame["TotalLiabilities"] = total_liabilities_est
    frame["SNOA"] = ((assets - cash) - (total_liabilities_est - debt)) / assets.where(assets.ne(0))
    frame["GPA"] = gross_profit / assets.where(assets.ne(0))
    frame["CFOA"] = ocf / assets.where(assets.ne(0))
    frame["GrossMargin"] = gross_profit / revenue.where(revenue.ne(0))
    frame["RevenueGrowth"] = revenue / revenue_1.where(revenue_1.ne(0)) - 1
    frame["RevenueCAGR2Y"] = (revenue / revenue_2.where(revenue_2.gt(0))).pow(0.5) - 1
    frame["Revenue_M"] = revenue
    frame["Assets_M"] = assets
    frame["MarketCap"] = np.nan
    frame["EnterpriseValue"] = np.nan
    frame["CurrentPrice"] = np.nan
    frame["PE"] = np.nan
    frame["PB"] = np.nan
    frame["BTM"] = np.nan
    frame["EnterpriseYield"] = np.nan
    frame["Z_Score"] = np.nan
    frame["DataSource"] = "JANalytics SEC company dataset"
    frame["DataDate"] = "Latest reported SEC financial data"

    # Keep the source's original columns, and add a compact two-period history for
    # quality-score calculations where the available fields support it.
    history = []
    for idx, row in frame.iterrows():
        current = {
            "fye": row.get(_pick_column(frame, ["Revenue Period End", "Fiscal Year End", "Latest Filing Date"]), "") if _pick_column(frame, ["Revenue Period End", "Fiscal Year End", "Latest Filing Date"]) else "",
            "sales": row.get("TotalRevenue", np.nan), "net_income": row.get("NetIncome", np.nan),
            "gross_profit": row.get("GrossProfit", np.nan), "ebit": row.get("EBIT", np.nan),
            "total_assets": row.get("TotalAssets", np.nan), "current_assets": row.get("CurrentAssets", np.nan),
            "current_liab": row.get("CurrentLiabilities", np.nan), "cfo": row.get("OperatingCashFlow", np.nan),
            "total_debt": row.get("TotalDebt", np.nan), "cash": row.get("CashAndEquivalents", np.nan),
            "shares": row.get("SharesOutstanding_M", np.nan),
        }
        previous = {
            "fye": "prior fiscal year", "sales": revenue_1.loc[idx], "net_income": net_income_1.loc[idx],
            "gross_profit": np.nan, "ebit": np.nan, "total_assets": np.nan, "current_assets": np.nan,
            "current_liab": np.nan, "cfo": np.nan, "total_debt": np.nan, "cash": np.nan, "shares": np.nan,
        }
        entries = [current]
        if pd.notna(previous["sales"]) or pd.notna(previous["net_income"]): entries.append(previous)
        history.append(json.dumps(entries, default=str))
    frame["AnnualHistory"] = history
    frame["NetIncome_FY0"] = net_income
    frame["NetIncome_FY1"] = net_income_1
    frame["TotalRevenue_FY0"] = revenue
    frame["TotalRevenue_FY1"] = revenue_1

    # The whole company universe is retained even when Yahoo cannot provide a price.
    frame["PriceDataStatus"] = "Not requested"
    core = ["STA", "SNOA", "GPA", "CFOA", "GrossMargin", "TotalAssets", "TotalRevenue", "NetIncome", "OperatingCashFlow"]
    frame["FinancialFieldsAvailable"] = frame[core].notna().sum(axis=1)
    frame["Data Completeness %"] = (frame["FinancialFieldsAvailable"] / len(core) * 100).round(1)
    frame["DataStatus"] = np.select(
        [frame["FinancialFieldsAvailable"] >= 7, frame["FinancialFieldsAvailable"] >= 4],
        ["Good coverage", "Partial coverage"], default="Limited / no statement data")
    frame = frame.drop_duplicates("Ticker").reset_index(drop=True)
    return frame

@st.cache_data(ttl=6*60*60, show_spinner=False)
def fetch_yahoo_prices(symbols):
    """Fetch recent closes in moderate batches; failed symbols remain in the universe."""
    symbols = [str(x).strip().upper() for x in symbols if str(x).strip()]
    out = {}
    for offset in range(0, len(symbols), 100):
        chunk = symbols[offset:offset+100]
        try:
            prices = yf.download(chunk, period="5d", interval="1d", auto_adjust=False,
                                 progress=False, threads=False, group_by="column")
            if prices is None or prices.empty:
                continue
            if isinstance(prices.columns, pd.MultiIndex):
                level0 = prices.columns.get_level_values(0)
                level1 = prices.columns.get_level_values(1)
                if "Close" in level0:
                    close = prices["Close"]
                elif "Close" in level1:
                    close = prices.xs("Close", axis=1, level=1)
                else:
                    continue
                if isinstance(close, pd.Series):
                    close = close.to_frame(name=chunk[0])
                latest = close.ffill().iloc[-1]
                out.update({str(k).upper(): float(v) for k, v in latest.items() if pd.notna(v)})
            elif len(chunk) == 1 and "Close" in prices:
                value = pd.to_numeric(prices["Close"], errors="coerce").dropna()
                if len(value): out[chunk[0]] = float(value.iloc[-1])
        except Exception:
            continue
    return out

@st.cache_data(ttl=6*60*60, show_spinner=False)
def fetch_janalytics_dataset(price_limit=1500):
    data = load_janalytics_universe().copy()
    # Retrieve current prices for a capped group ordered by available public float.
    # This cap affects only price-dependent ratios; it never removes companies.
    float_col = _pick_column(data, ["Public Float ($M)", "PublicFloat"])
    if float_col:
        price_targets = data.sort_values(float_col, ascending=False, na_position="last")["Ticker"].head(int(price_limit)).tolist()
    else:
        price_targets = data["Ticker"].head(int(price_limit)).tolist()
    prices = fetch_yahoo_prices(tuple(price_targets))
    data["CurrentPrice"] = data["Ticker"].map(prices)
    data["PriceDataStatus"] = np.where(data["CurrentPrice"].notna(), "Price available", "Price unavailable / not queried")
    data["MarketCap"] = data["CurrentPrice"] * data["SharesOutstanding_M"]
    data["EnterpriseValue"] = data["MarketCap"] + data["TotalDebt"] - data["CashAndEquivalents"]
    data["PE"] = data["MarketCap"] / data["NetIncome"].where(data["NetIncome"] > 0)
    data["PB"] = data["MarketCap"] / data["StockholdersEquity"].where(data["StockholdersEquity"] > 0)
    data["BTM"] = data["StockholdersEquity"] / data["MarketCap"].where(data["MarketCap"] > 0)
    data["EnterpriseYield"] = data["EBIT"] / data["EnterpriseValue"].where(data["EnterpriseValue"] > 0)
    # Public-company Altman-style estimate; unavailable when core inputs are missing.
    liabilities = data["TotalLiabilities"]
    wc = data["CurrentAssets"] - data["CurrentLiabilities"]
    valid_z = (data["TotalAssets"].gt(0) & liabilities.gt(0) & data["MarketCap"].gt(0))
    data.loc[valid_z, "Z_Score"] = (
        1.2 * wc / data["TotalAssets"] + 1.4 * data["RetainedEarnings"] / data["TotalAssets"] +
        3.3 * data["EBIT"] / data["TotalAssets"] + 0.6 * data["MarketCap"] / liabilities +
        data["TotalRevenue"] / data["TotalAssets"])[valid_z]
    price_fields = ["PE", "PB", "EnterpriseYield"]
    data["PriceMetricsAvailable"] = data[price_fields].notna().sum(axis=1)
    data["DataSource"] = "JANalytics SEC fundamentals + Yahoo Finance prices"
    return data

def run_long_screen(data, sta_elimination=50, shortlist_pct=15, demean=False, weights=None):
    """Keep all companies visible; rank companies with usable STA and separately
    report those that cannot enter the STA elimination step because STA is missing.
    """
    weights = weights or {"PE": 1.0, "EnterpriseYield": 1.0, "PB": 1.0, "GPA": 1.0, "CFOA": 1.0}
    metrics = ["PE", "EnterpriseYield", "PB", "GPA", "CFOA"]
    direction = {"PE": False, "EnterpriseYield": True, "PB": False, "GPA": True, "CFOA": True}
    all_rows = data.copy()
    all_rows["STA_Screen_Status"] = np.where(pd.to_numeric(all_rows["STA"], errors="coerce").notna(), "Eligible for STA screen", "Not ranked: STA unavailable")
    unranked = all_rows[pd.to_numeric(all_rows["STA"], errors="coerce").isna()].copy()
    pool = all_rows[pd.to_numeric(all_rows["STA"], errors="coerce").notna()].copy()
    pool["STA_Rank"] = pool["STA"].rank(method="first", ascending=True)
    n_remove = int(np.ceil(len(pool) * sta_elimination / 100))
    pool = pool.sort_values(["STA", "Ticker"], ascending=[True, True]).iloc[:max(0, len(pool)-n_remove)].copy()
    for metric in metrics:
        values = pd.to_numeric(pool[metric], errors="coerce")
        if demean:
            values = values - values.groupby(pool["Industry"].fillna("Unclassified")).transform("mean")
        rank_col = f"{metric}_Rank"
        values_rank = values.rank(method="average", ascending=not direction[metric], na_option="bottom")
        pool[rank_col] = values_rank.where(values.notna(), len(pool) + 1)
    active_weights = {m: max(0.0, float(weights.get(m, 1.0))) for m in metrics}
    weight_sum = sum(active_weights.values())
    if weight_sum == 0:
        active_weights = {m: 1.0 for m in metrics}
        weight_sum = float(len(metrics))
    pool["Long_Score"] = sum(pool[f"{m}_Rank"] * active_weights[m] for m in metrics) / weight_sum
    pool["Long_Rank"] = pool["Long_Score"].rank(method="min", ascending=True)
    selected_n = max(1, int(np.ceil(len(pool) * shortlist_pct / 100))) if len(pool) else 0
    pool["Selection"] = np.where(pool["Long_Rank"] <= selected_n, "Selected", "Not selected")
    selected = pool[pool["Selection"] == "Selected"].sort_values(["Long_Rank", "Ticker"]).copy()
    pool["STA_Screen_Status"] = "Passed STA screen"
    return pool, selected, unranked


def rank_metric(s, high_good):
    x = pd.to_numeric(s, errors="coerce")
    n = len(x)
    # Missing metrics are ranked last, not treated as zero.
    ranks = x.rank(method="average", ascending=high_good is False, na_option="bottom")
    ranks = ranks.where(x.notna(), n + 1)
    return ranks


def adjusted_values(df, metrics, demean):
    """Create the exact values used for ranking; industry demeaning subtracts each
    industry's mean for that metric while preserving missing values as missing.
    """
    out = df.copy()
    if "Industry" not in out.columns:
        out["Industry"] = "Unclassified"
    industries = out["Industry"].fillna("Unclassified").astype(str)
    for m in metrics:
        values = pd.to_numeric(out[m], errors="coerce")
        if demean:
            industry_means = values.groupby(industries).transform("mean")
            adjusted = values - industry_means
            # If an industry has no usable observations, leave the values missing;
            # never silently replace missing ratios with zero.
            out[m + "_IndustryMean"] = industry_means
            out[m + "_Adj"] = adjusted
        else:
            out[m + "_IndustryMean"] = np.nan
            out[m + "_Adj"] = values
    return out


def add_rank_block(df, metrics, high_good, weights, demean, prefix):
    out = adjusted_values(df, metrics, demean)
    rank_cols = []
    for metric in metrics:
        col = f"R_{metric}"
        out[col] = rank_metric(out[metric + "_Adj"], high_good[metric])
        rank_cols.append(col)
    wsum = sum(max(0, weights.get(m, 1.0)) for m in metrics)
    if wsum == 0: wsum = 1.0
    out[prefix + "_Score"] = sum(out[f"R_{m}"] * max(0, weights.get(m, 1.0)) for m in metrics) / wsum
    out[prefix + "_Rank"] = out[prefix + "_Score"].rank(method="min", ascending=True)
    return out


def rerank_previous(df, weights, demean_flags):
    x = add_rank_block(df, ["STA", "SNOA", "Z_Score"], {"STA": False, "SNOA": False, "Z_Score": True}, weights, demean_flags[1], "Stage1")
    # Stage 2 uses the available JANalytics annual fields: 1-year revenue growth,
    # 2-year revenue CAGR and gross margin. This is a shorter-horizon proxy, not 7-year MS/MG.
    x = add_rank_block(x, ["RevenueGrowth", "RevenueCAGR2Y", "GrossMargin"], {"RevenueGrowth": True, "RevenueCAGR2Y": True, "GrossMargin": True}, weights, demean_flags[2], "Stage2Metrics")
    x["Cumulative12"] = x["Stage1_Score"] + x["Stage2Metrics_Score"]
    x["Cumulative12_Rank"] = x["Cumulative12"].rank(method="min", ascending=True)
    x = add_rank_block(x, ["GPA", "BTM", "CFOA"], {"GPA": True, "BTM": True, "CFOA": True}, weights, demean_flags[3], "Stage3")
    x["FinalScore"] = x["Stage1_Score"] + x["Stage2Metrics_Score"] + x["Stage3_Score"]
    x["Final_Rank"] = x["FinalScore"].rank(method="min", ascending=True)
    return x


def run_screen(df, cuts, weights, demean_flags):
    current = df.copy()
    stages, audit = {}, []
    for stage, pct in [(1, cuts[1]), (2, cuts[2]), (3, cuts[3])]:
        # Recalculate every stage's rankings for the currently surviving population before each elimination.
        ranked = rerank_previous(current, weights, demean_flags)
        if stage == 1:
            score_col = "Stage1_Score"
        elif stage == 2:
            score_col = "Cumulative12"
        else:
            score_col = "FinalScore"
        ranked = ranked.sort_values([score_col, "Ticker"], ascending=[True, True]).reset_index(drop=True)
        ranked[f"Stage{stage}_CurrentRank"] = np.arange(1, len(ranked) + 1)
        n_remove = int(np.ceil(len(ranked) * pct / 100)) if pct else 0
        # Highest (worst) cumulative scores are eliminated.
        removed = ranked.tail(n_remove)["Ticker"].tolist() if n_remove else []
        removed_set = set(removed)
        ranked["Status"] = np.where(ranked["Ticker"].isin(removed_set), f"Removed at Stage {stage}", "Survived")
        stages[stage] = ranked.copy()
        audit.extend(ranked[ranked["Ticker"].isin(removed_set)][["Ticker", "Company", "Sector", "Industry", "Status"]].to_dict("records"))
        generated_cols = ["Stage1_Score", "Stage1_Rank", "Stage2Metrics_Score", "Stage2Metrics_Rank", "Stage3_Score", "Stage3_Rank", "Cumulative12", "Cumulative12_Rank", "FinalScore", "Final_Rank", "Status", f"Stage{stage}_CurrentRank"]
        current = ranked[~ranked["Ticker"].isin(removed_set)].drop(columns=[c for c in ranked.columns if c.startswith("R_") or c.endswith("_Adj") or c in generated_cols], errors="ignore").copy()
    final = rerank_previous(current, weights, demean_flags).sort_values(["Final_Rank", "Ticker"]).reset_index(drop=True)
    return stages, final, pd.DataFrame(audit)



# -----------------------------------------------------------------------------
# Piotroski F-score, Beneish M-score and point-in-time historical backtest.
# Adapted from the user's supplied screener.py. Available annual fundamentals are retained
# by fiscal period so the app can score historical observations rather than
# applying today's ratios to past returns.
# -----------------------------------------------------------------------------
HISTORY_FIELDS = {
    "sales": ("income", ["Total Revenue", "Operating Revenue", "Revenue"]),
    "cogs": ("income", ["Cost Of Revenue", "Reconciled Cost Of Revenue"]),
    "gross_profit": ("income", ["Gross Profit"]),
    "sga": ("income", ["Selling General And Administration", "Selling General And Administrative"]),
    "net_income": ("income", ["Net Income", "Net Income Common Stockholders",
                              "Net Income From Continuing Operation Net Minority Interest",
                              "Net Income From Continuing Operations"]),
    "ebit": ("income", ["EBIT", "Operating Income"]),
    "dep_inc": ("income", ["Reconciled Depreciation", "Depreciation And Amortization"]),
    "total_assets": ("balance", ["Total Assets"]),
    "current_assets": ("balance", ["Current Assets"]),
    "current_liab": ("balance", ["Current Liabilities"]),
    "receivables": ("balance", ["Accounts Receivable", "Receivables", "Gross Accounts Receivable"]),
    "ppe": ("balance", ["Net PPE", "Property Plant Equipment Net"]),
    "lt_debt": ("balance", ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"]),
    "total_debt": ("balance", ["Total Debt"]),
    "cash": ("balance", ["Cash Cash Equivalents And Short Term Investments",
                         "Cash And Cash Equivalents", "Cash And Cash Equivalents And Short Term Investments"]),
    "shares": ("balance", ["Ordinary Shares Number", "Share Issued"]),
    "cfo": ("cashflow", ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities",
                         "Total Cash From Operating Activities", "Net Cash Provided By Operating Activities"]),
    "dep_cf": ("cashflow", ["Depreciation And Amortization", "Depreciation Amortization Depletion"]),
}

def _statement_value_at(frame, names, period):
    if frame is None or frame.empty:
        return np.nan
    target = pd.to_datetime(period, errors="coerce")
    for col in frame.columns:
        if pd.to_datetime(col, errors="coerce") == target:
            lookup = _normalise_statement_index(frame)
            for name in names:
                key = "".join(ch for ch in name.lower() if ch.isalnum())
                if key in lookup:
                    value = pd.to_numeric(pd.Series([frame.loc[lookup[key], col]]), errors="coerce").iloc[0]
                    if pd.notna(value):
                        return float(value)
            # fuzzy match for source statement labels
            for name in names:
                key = "".join(ch for ch in name.lower() if ch.isalnum())
                for existing, original in lookup.items():
                    if key in existing or existing in key:
                        value = pd.to_numeric(pd.Series([frame.loc[original, col]]), errors="coerce").iloc[0]
                        if pd.notna(value):
                            return float(value)
            return np.nan
    return np.nan

def _safe_div(a, b):
    if pd.isna(a) or pd.isna(b) or b == 0:
        return np.nan
    return a / b

def _gross_profit(record):
    if pd.notna(record.get("gross_profit")):
        return record["gross_profit"]
    if pd.notna(record.get("sales")) and pd.notna(record.get("cogs")):
        return record["sales"] - record["cogs"]
    return np.nan

def _compare(a, b, comparator):
    if pd.isna(a) or pd.isna(b):
        return None
    return int(comparator(a, b))

def _piotroski(current, previous):
    roa_c = _safe_div(current.get("net_income"), current.get("total_assets"))
    roa_p = _safe_div(previous.get("net_income"), previous.get("total_assets"))
    lev_c = _safe_div(current.get("lt_debt"), current.get("total_assets"))
    lev_p = _safe_div(previous.get("lt_debt"), previous.get("total_assets"))
    cr_c = _safe_div(current.get("current_assets"), current.get("current_liab"))
    cr_p = _safe_div(previous.get("current_assets"), previous.get("current_liab"))
    gm_c = _safe_div(_gross_profit(current), current.get("sales"))
    gm_p = _safe_div(_gross_profit(previous), previous.get("sales"))
    at_c = _safe_div(current.get("sales"), current.get("total_assets"))
    at_p = _safe_div(previous.get("sales"), previous.get("total_assets"))
    cfo_ta = _safe_div(current.get("cfo"), current.get("total_assets"))
    tests = [
        _compare(roa_c, 0, lambda a,b: a > b),
        _compare(current.get("cfo"), 0, lambda a,b: a > b),
        _compare(roa_c, roa_p, lambda a,b: a > b),
        _compare(cfo_ta, roa_c, lambda a,b: a > b),
        _compare(lev_c, lev_p, lambda a,b: a < b),
        _compare(cr_c, cr_p, lambda a,b: a > b),
        _compare(current.get("shares"), previous.get("shares"), lambda a,b: a <= b),
        _compare(gm_c, gm_p, lambda a,b: a > b),
        _compare(at_c, at_p, lambda a,b: a > b),
    ]
    available = sum(v is not None for v in tests)
    return (float(sum(v for v in tests if v is not None)) if available == 9 else np.nan, available)

def _beneish(current, previous):
    gm = lambda r: _safe_div(_gross_profit(r), r.get("sales"))
    dsri = _safe_div(_safe_div(current.get("receivables"), current.get("sales")),
                     _safe_div(previous.get("receivables"), previous.get("sales")))
    gmi = _safe_div(gm(previous), gm(current))
    aqi = _safe_div(1 - _safe_div(current.get("current_assets", np.nan) + current.get("ppe", np.nan), current.get("total_assets")),
                    1 - _safe_div(previous.get("current_assets", np.nan) + previous.get("ppe", np.nan), previous.get("total_assets")))
    sgi = _safe_div(current.get("sales"), previous.get("sales"))
    dep_c = current.get("dep_cf") if pd.notna(current.get("dep_cf")) else current.get("dep_inc")
    dep_p = previous.get("dep_cf") if pd.notna(previous.get("dep_cf")) else previous.get("dep_inc")
    depi = _safe_div(_safe_div(dep_p, dep_p + previous.get("ppe")) if pd.notna(dep_p) and pd.notna(previous.get("ppe")) else np.nan,
                     _safe_div(dep_c, dep_c + current.get("ppe")) if pd.notna(dep_c) and pd.notna(current.get("ppe")) else np.nan)
    sgai = _safe_div(_safe_div(current.get("sga"), current.get("sales")),
                     _safe_div(previous.get("sga"), previous.get("sales")))
    lvgi = _safe_div(_safe_div(current.get("current_liab") + current.get("lt_debt"), current.get("total_assets")),
                     _safe_div(previous.get("current_liab") + previous.get("lt_debt"), previous.get("total_assets")))
    tata = _safe_div(current.get("net_income") - current.get("cfo"), current.get("total_assets"))
    parts = [dsri, gmi, aqi, sgi, depi, sgai, lvgi, tata]
    if any(pd.isna(x) for x in parts):
        return np.nan
    return (-4.84 + .920*dsri + .528*gmi + .404*aqi + .892*sgi +
            .115*depi - .172*sgai + 4.679*tata - .327*lvgi)

def _history_scores(data):
    """Calculate quality scores only from valid, chronologically comparable annual records.

    JANalytics may contain blank or non-date fiscal-period fields.  Never sort raw
    values (which can mix strings, None and timestamps); parse dates first and
    discard records that do not have a usable fiscal year end.
    """
    records = []
    for _, company in data.iterrows():
        raw_history = company.get("AnnualHistory", "[]")
        try:
            history = json.loads(raw_history) if isinstance(raw_history, str) else raw_history
        except (TypeError, ValueError, json.JSONDecodeError):
            history = []
        if isinstance(history, dict):
            history = list(history.values())
        if not isinstance(history, (list, tuple)):
            continue

        dated_history = []
        for item in history:
            if not isinstance(item, dict):
                continue
            fye = pd.to_datetime(item.get("fye"), errors="coerce", utc=True)
            if pd.isna(fye):
                continue
            clean_item = dict(item)
            clean_item["_parsed_fye"] = fye
            dated_history.append(clean_item)
        dated_history.sort(key=lambda item: item["_parsed_fye"])

        for i in range(1, len(dated_history)):
            current, previous = dated_history[i], dated_history[i-1]
            fye_c, fye_p = current["_parsed_fye"], previous["_parsed_fye"]
            day_gap = (fye_c - fye_p).days
            if not 330 <= day_gap <= 400:
                continue
            f_score, tests_ok = _piotroski(current, previous)
            records.append({
                "Ticker": company.get("Ticker"),
                "Company": company.get("Company", company.get("Ticker")),
                "Sector": company.get("Sector", "Unclassified"), "FYE": fye_c.tz_convert(None),
                "F_Score": f_score, "F_Tests_Available": tests_ok,
                "M_Score": _beneish(current, previous),
                "EBIT": current.get("ebit"), "NetIncome": current.get("net_income"),
                "TotalDebt": current.get("total_debt"), "Cash": current.get("cash"),
                "Shares": current.get("shares"),
            })
    return pd.DataFrame(records)

def run_integrated_backtest(data, years=3, top_n=25, min_f=7, max_m=-1.78,
                            lag_days=90, cost_bps=10):
    """Quarterly point-in-time rebalance using historical annual scores and Yahoo prices.
    Current JANalytics universe only: survivorship bias remains and is disclosed in the UI.
    """
    scores = _history_scores(data)
    if scores.empty:
        raise ValueError("No consecutive annual statement pairs were available to calculate F-scores.")
    symbols = sorted(set(scores["Ticker"].dropna().astype(str)))
    start = (pd.Timestamp.today().normalize() - pd.Timedelta(days=365*years+40)).date().isoformat()
    raw_parts, adj_parts = [], []
    for offset in range(0, len(symbols), 80):
        chunk = symbols[offset:offset+80]
        prices = yf.download(chunk, start=start, auto_adjust=False, progress=False,
                             group_by="column", threads=False)
        if prices is None or prices.empty:
            continue
        if isinstance(prices.columns, pd.MultiIndex):
            if "Close" in prices.columns.get_level_values(0):
                raw_parts.append(prices["Close"])
            if "Adj Close" in prices.columns.get_level_values(0):
                adj_parts.append(prices["Adj Close"])
        elif len(chunk) == 1 and {"Close", "Adj Close"}.issubset(prices.columns):
            raw_parts.append(prices[["Close"]].rename(columns={"Close": chunk[0]}))
            adj_parts.append(prices[["Adj Close"]].rename(columns={"Adj Close": chunk[0]}))
    if not raw_parts or not adj_parts:
        raise ValueError("Yahoo did not return enough price history for the backtest.")
    raw = pd.concat(raw_parts, axis=1)
    adj = pd.concat(adj_parts, axis=1)
    raw = raw.loc[:, ~raw.columns.duplicated()].sort_index()
    adj = adj.loc[:, ~adj.columns.duplicated()].sort_index()
    scores["AvailableDate"] = scores["FYE"] + pd.Timedelta(days=lag_days)
    dates = list(pd.date_range(raw.index.min(), raw.index.max(), freq="QS"))
    trading_dates = []
    for d in dates:
        pos = raw.index.searchsorted(d)
        if pos < len(raw.index):
            trading_dates.append(raw.index[pos])
    trading_dates = sorted(set(trading_dates))
    if len(trading_dates) < 2:
        raise ValueError("Not enough overlapping price history to form quarterly backtest periods.")
    results, pick_rows = [], []
    for d0, d1 in zip(trading_dates[:-1], trading_dates[1:]):
        known = scores[scores["AvailableDate"] <= d0].sort_values(["Ticker", "AvailableDate"]).groupby("Ticker").tail(1)
        known = known[known["FYE"] >= d0 - pd.Timedelta(days=550)].copy()
        if d0 not in raw.index or d1 not in adj.index or d0 not in adj.index:
            continue
        px0 = raw.loc[d0]
        known["Price"] = known["Ticker"].map(px0)
        known["MarketCap"] = known["Price"] * known["Shares"]
        known["EV"] = known["MarketCap"] + known["TotalDebt"] - known["Cash"]
        known = known[(known["MarketCap"] > 0) & (known["EV"] > 0)]
        known["EnterpriseYield"] = known["EBIT"] / known["EV"]
        known["PE"] = known["MarketCap"] / known["NetIncome"].where(known["NetIncome"] > 0)
        returns = adj.loc[d1] / adj.loc[d0] - 1
        known["Return"] = known["Ticker"].map(returns)
        known = known.dropna(subset=["Return", "EnterpriseYield"])
        if known.empty:
            continue
        eligible = known[(known["F_Score"] >= min_f) & (known["M_Score"] < max_m) & (known["EnterpriseYield"] > 0)]
        selected = eligible.sort_values("EnterpriseYield", ascending=False).head(int(top_n))
        strategy_return = selected["Return"].mean() - cost_bps/10000 if len(selected) else 0.0
        results.append({"Start": d0, "End": d1, "Universe": len(known), "Holdings": len(selected),
                        "Strategy": strategy_return, "Benchmark": known["Return"].mean()})
        for _, row in selected.iterrows():
            pick_rows.append({"Rebalance": d0, "Ticker": row["Ticker"], "EnterpriseYield": row["EnterpriseYield"],
                              "PE": row["PE"], "F_Score": row["F_Score"], "M_Score": row["M_Score"],
                              "ForwardReturn": row["Return"]})
    periods = pd.DataFrame(results)
    if periods.empty:
        raise ValueError("No backtest periods produced results. Try a longer period or check data coverage.")
    picks = pd.DataFrame(pick_rows)
    return periods, picks


st.title("Equity Screening Lab")
st.caption("Accounting-based stock screening · staged company analysis · final portfolio · BUY / SELL")

strategy = st.radio("Choose a screening strategy", ["Long Strategy", "Short Strategy"], horizontal=True, index=0, help="Long screens for potentially undervalued, higher-quality companies. Short retains the original risk-focused screening workflow.")

with st.sidebar:
    st.header("Data settings")
    price_limit = st.select_slider("Companies to look up for current prices", options=[500, 1000, 1500, 2500, 3500, 5000], value=1500,
                                   help="The full JANalytics company universe and its SEC fundamentals are always loaded. This setting only limits Yahoo price lookups used for P/E, P/B and Enterprise Yield.")
    if st.button("Refresh JANalytics + Yahoo data", use_container_width=True):
        load_janalytics_universe.clear()
        fetch_janalytics_dataset.clear()
        fetch_yahoo_prices.clear()
    st.caption("JANalytics supplies the full US-listed company universe and SEC fundamentals. Yahoo Finance supplies current and historical share prices only.")
    if price_limit >= 2500:
        st.info("A large price lookup can take several minutes and Yahoo may rate-limit some batches. Companies are never removed if a price is unavailable.")
    if strategy == "Short Strategy":
        st.divider()
        st.header("Short-screen settings")
        cuts = {1: st.slider("Stage 1 elimination (%)", 0, 50, 10, 5), 2: st.slider("Stage 2 elimination (%)", 0, 50, 10, 5), 3: st.slider("Stage 3 elimination (%)", 0, 50, 10, 5)}
        st.divider()
        st.subheader("Industry demeaning")
        st.caption("When enabled, each ratio is adjusted by subtracting the average for its industry before companies are ranked.")
        demean_flags = {
            1: st.checkbox("Demean Stage 1 by industry", value=True, key="demean_stage1"),
            2: st.checkbox("Demean Stage 2 by industry", value=False, key="demean_stage2"),
            3: st.checkbox("Demean Stage 3 by industry", value=False, key="demean_stage3"),
        }
        st.divider()
        st.subheader("Ratio weights")
        weights = {}
        for m in ["STA", "SNOA", "Z_Score", "RevenueGrowth", "RevenueCAGR2Y", "GrossMargin", "GPA", "BTM", "CFOA"]:
            weights[m] = st.slider(f"{m} weight", 0.0, 5.0, 1.0, 0.25, key=f"w_{m}")

try:
    with st.spinner("Loading the full JANalytics company universe and retrieving current Yahoo prices…"):
        data = fetch_janalytics_dataset(int(price_limit))
except Exception as e:
    st.error("The JANalytics company dataset could not be loaded. Check your internet connection or try refreshing later.")
    st.code(str(e))
    st.markdown(f"JANalytics source: [{JANALYTICS_REPO}]({JANALYTICS_REPO})")
    st.stop()

st.caption(f"Fundamentals: [JANalytics SEC company dataset]({JANALYTICS_REPO}) · Current prices: [Yahoo Finance]({YAHOO_PRICE_SOURCE}) · {len(data):,} companies in the full universe · data cached for up to 12 hours")
coverage_good = int(data["DataStatus"].eq("Good coverage").sum())
coverage_partial = int(data["DataStatus"].eq("Partial coverage").sum())
coverage_limited = int(data["DataStatus"].eq("Limited / no statement data").sum())
summary_cols = st.columns(5)
summary_cols[0].metric("Companies in universe", f"{len(data):,}")
summary_cols[1].metric("Good SEC coverage", f"{coverage_good:,}")
summary_cols[2].metric("Partial SEC coverage", f"{coverage_partial:,}")
summary_cols[3].metric("Limited / no statements", f"{coverage_limited:,}")
summary_cols[4].metric("Current prices available", f"{int(data['CurrentPrice'].notna().sum()):,}")

# Calculate the supplied script's Piotroski and Beneish metrics from annual
# yfinance statement history. Scores are unavailable unless the required inputs
# are complete; the app does not silently replace missing financial data with zero.
quality_history = _history_scores(data)
if not quality_history.empty:
    latest_quality = (quality_history.sort_values("FYE").groupby("Ticker").tail(1)
                      [["Ticker", "F_Score", "F_Tests_Available", "M_Score", "FYE"]])
    data = data.merge(latest_quality, on="Ticker", how="left")
else:
    data["F_Score"] = np.nan
    data["F_Tests_Available"] = 0
    data["M_Score"] = np.nan
    data["FYE"] = pd.NaT

with st.expander("Piotroski F-score, Beneish M-score and historical backtest", expanded=False):
    st.write("This adds the fundamental-quality tests from your supplied screener.py. Piotroski F-score is calculated only when all nine tests are available; Beneish M-score requires all eight inputs.")
    q1, q2, q3 = st.columns(3)
    q1.metric("Companies with F-score", f"{int(data['F_Score'].notna().sum()):,}")
    q2.metric("Companies with M-score", f"{int(data['M_Score'].notna().sum()):,}")
    q3.metric("Historical company-years", f"{len(quality_history):,}")
    quality_cols = ["Ticker", "Company", "Sector", "FYE", "F_Score", "F_Tests_Available", "M_Score"]
    st.dataframe(data[[c for c in quality_cols if c in data]], use_container_width=True, hide_index=True)
    st.download_button("Download Piotroski / Beneish scores",
                       quality_history.to_csv(index=False).encode("utf-8"),
                       "piotroski_beneish_scores.csv", "text/csv")
    st.caption("F-score: nine Piotroski profitability, leverage/liquidity, dilution and operating-efficiency tests. M-score: eight-variable Beneish model; values above approximately -1.78 are commonly treated as a manipulation-risk flag, not proof of manipulation.")
    st.markdown("**Quarterly backtest settings**")
    bt1, bt2, bt3, bt4 = st.columns(4)
    bt_years = bt1.select_slider("Price history (years)", options=[2, 3, 4, 5], value=3, key="fund_bt_years")
    bt_top_n = bt2.number_input("Maximum holdings", min_value=5, max_value=100, value=25, step=5, key="fund_bt_topn")
    bt_min_f = bt3.slider("Minimum F-score", 0, 9, 7, key="fund_bt_minf")
    bt_max_m = bt4.number_input("Maximum M-score", value=-1.78, step=0.05, format="%.2f", key="fund_bt_maxm")
    bt_lag = st.number_input("Reporting lag (days)", min_value=30, max_value=180, value=90, step=15, key="fund_bt_lag")
    bt_cost = st.number_input("Transaction cost (basis points per rebalance)", min_value=0, max_value=100, value=10, step=5, key="fund_bt_cost")
    if st.button("Run Piotroski / Beneish quarterly backtest", type="primary", key="run_fundamental_backtest"):
        with st.spinner("Downloading historical Yahoo prices and constructing quarterly portfolios…"):
            try:
                bt_periods, bt_picks = run_integrated_backtest(
                    data, years=int(bt_years), top_n=int(bt_top_n), min_f=int(bt_min_f),
                    max_m=float(bt_max_m), lag_days=int(bt_lag), cost_bps=float(bt_cost))
                for col in ["Strategy", "Benchmark"]:
                    bt_periods[f"{col}_Growth"] = (1 + bt_periods[col]).cumprod()
                strategy_cum = bt_periods["Strategy_Growth"].iloc[-1] - 1
                benchmark_cum = bt_periods["Benchmark_Growth"].iloc[-1] - 1
                days = (pd.to_datetime(bt_periods["End"].iloc[-1]) - pd.to_datetime(bt_periods["Start"].iloc[0])).days
                strategy_cagr = (1 + strategy_cum) ** (365 / days) - 1 if days > 0 else np.nan
                benchmark_cagr = (1 + benchmark_cum) ** (365 / days) - 1 if days > 0 else np.nan
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Strategy cumulative return", f"{strategy_cum:.1%}")
                m2.metric("Benchmark cumulative return", f"{benchmark_cum:.1%}")
                m3.metric("Strategy annualized return", f"{strategy_cagr:.1%}")
                m4.metric("Quarterly periods", f"{len(bt_periods):,}")
                chart_data = bt_periods.set_index("End")[["Strategy_Growth", "Benchmark_Growth"]]
                chart_data.columns = ["Piotroski / Beneish strategy", "Equal-weight universe"]
                st.line_chart(chart_data, use_container_width=True)
                st.dataframe(bt_periods, use_container_width=True, hide_index=True)
                st.download_button("Download backtest periods", bt_periods.to_csv(index=False).encode(),
                                   "backtest_periods.csv", "text/csv")
                if not bt_picks.empty:
                    st.download_button("Download historical portfolio holdings", bt_picks.to_csv(index=False).encode(),
                                       "backtest_picks.csv", "text/csv")
                st.warning("This backtest uses the current JANalytics company universe, so delisted companies and historical universe membership are not fully represented. JANalytics annual data and Yahoo price history also have coverage limitations. Treat it as an educational historical simulation, not evidence that the strategy will outperform.")
            except Exception as exc:
                st.error(f"Backtest could not be completed: {exc}")

if strategy == "Long Strategy":
    st.header("Long Strategy · Value and quality screen")
    st.write("This strategy first removes the highest-STA half of the universe, then ranks the remaining companies using valuation and quality measures. Lower P/E and P/B are preferred; higher Enterprise Yield, GPA and CFOA are preferred.")
    lf1, lf2, lf3, lf4 = st.columns([1, 1, 1.2, 1])
    long_sectors = sorted(data["Sector"].dropna().unique().tolist())
    chosen_long_sectors = lf1.multiselect("Sector", long_sectors, default=long_sectors, key="long_sector_filter")
    long_industries = sorted(data.loc[data["Sector"].isin(chosen_long_sectors), "Industry"].dropna().unique().tolist()) if chosen_long_sectors else []
    chosen_long_industries = lf2.multiselect("Industry", long_industries, default=long_industries, key="long_industry_filter")
    long_search = lf3.text_input("Company / ticker", placeholder="Search a name or ticker", key="long_company_search")
    long_min_data = lf4.slider("Minimum data completeness (%)", 0, 100, 0, 10, key="long_min_completeness")
    long_data = data[data["Sector"].isin(chosen_long_sectors) & data["Industry"].isin(chosen_long_industries)].copy()
    if long_search.strip():
        long_data = long_data[long_data["Company"].str.contains(long_search, case=False, na=False) | long_data["Ticker"].str.contains(long_search, case=False, na=False)]
    long_data = long_data[pd.to_numeric(long_data["Data Completeness %"], errors="coerce").fillna(0) >= long_min_data]
    l1, l2, l3 = st.columns(3)
    sta_elimination = l1.slider("Eliminate highest STA (%)", 0, 90, 50, 5, help="Removes companies with the highest scaled total accruals. Missing STA values are excluded from this first-pass survivor group because they cannot be ranked reliably.")
    shortlist_pct = l2.slider("Select top percentage", 5, 40, 15, 5)
    demean_long = l3.checkbox("Rank valuation and quality relative to industry", value=False)
    long_metrics = ["PE", "EnterpriseYield", "PB", "GPA", "CFOA"]
    long_weights = {}
    with st.expander("Adjust long-screen metric weights", expanded=False):
        c = st.columns(len(long_metrics))
        for i, metric in enumerate(long_metrics):
            long_weights[metric] = c[i].slider(metric, 0.0, 5.0, 1.0, 0.25, key=f"long_weight_{metric}")
    # Apply the same transparent rules in a reusable function so the ranking can be tested independently.
    long_pool, selected, sta_unranked = run_long_screen(long_data, sta_elimination, shortlist_pct, demean_long, long_weights)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Companies in universe", f"{len(data):,}")
    k2.metric("Companies with STA", f"{len(long_data[long_data['STA'].notna()]):,}")
    k3.metric("STA unavailable", f"{len(sta_unranked):,}")
    k4.metric("Long shortlist", f"{len(selected):,}")
    st.subheader("Long shortlist")
    long_cols = ["Long_Rank", "Ticker", "Company", "Sector", "Industry", "STA", "PE", "EnterpriseYield", "PB", "GPA", "CFOA", "Long_Score", "Data Completeness %"]
    st.dataframe(selected[[c for c in long_cols if c in selected]], use_container_width=True, hide_index=True)
    st.download_button("Download long-screen results CSV", long_pool.to_csv(index=False).encode(), "long_strategy_screen.csv", "text/csv")
    if not sta_unranked.empty:
        with st.expander(f"Companies retained but not ranked because STA is unavailable ({len(sta_unranked)})"):
            st.caption("These companies remain in the JANalytics universe. They cannot enter the STA elimination step because one or more required SEC financial inputs are unavailable.")
            show_unranked = [c for c in ["Ticker", "Company", "Sector", "Industry", "NetIncome", "OperatingCashFlow", "TotalAssets", "FetchError", "DataStatus"] if c in sta_unranked]
            st.dataframe(sta_unranked[show_unranked], use_container_width=True, hide_index=True)
            st.download_button("Download companies missing STA", sta_unranked.to_csv(index=False).encode(), "companies_missing_sta.csv", "text/csv")
    st.subheader("Data coverage")
    coverage_metrics = ["STA", "PE", "EnterpriseYield", "PB", "GPA", "CFOA", "Z_Score", "SNOA", "RevenueGrowth", "GrossMargin"]
    coverage = pd.DataFrame({"Metric": coverage_metrics, "Companies with data": [int(long_data[m].notna().sum()) for m in coverage_metrics], "Coverage (%)": [round(long_data[m].notna().mean()*100, 1) if len(long_data) else 0 for m in coverage_metrics]})
    st.dataframe(coverage, use_container_width=True, hide_index=True)
    errors = long_data[long_data.get("FetchError", pd.Series(index=long_data.index, dtype=object)).notna()]
    if not errors.empty:
        with st.expander(f"Company data retrieval issues ({len(errors)})"):
            st.dataframe(errors[[c for c in ["Ticker", "Company", "FetchError"] if c in errors]], use_container_width=True, hide_index=True)

    st.subheader("Historical price performance check")
    st.caption("This checks how today's selected companies performed historically. It is not a point-in-time backtest: today's fundamentals and company list are applied retrospectively, so look-ahead and survivorship bias are possible.")
    years_back = st.select_slider("Historical period", options=[1, 2, 3, 5], value=3)
    if st.button("Run historical performance check", type="primary", disabled=selected.empty):
        tickers = selected["Ticker"].dropna().astype(str).tolist()
        if tickers:
            with st.spinner("Downloading adjusted monthly prices for selected companies and SPY…"):
                try:
                    prices = yf.download(tickers=list(dict.fromkeys(tickers + ["SPY"])), period=f"{years_back}y", interval="1mo", auto_adjust=True, group_by="ticker", progress=False, threads=True)
                    close = pd.DataFrame()
                    if isinstance(prices.columns, pd.MultiIndex):
                        for ticker in tickers + ["SPY"]:
                            if ticker in prices.columns.get_level_values(0):
                                sub = prices[ticker]
                                if "Close" in sub: close[ticker] = sub["Close"]
                    elif "Close" in prices:
                        close[tickers[0]] = prices["Close"]
                    monthly_returns = close.sort_index().pct_change().dropna(how="all")
                    available = [t for t in tickers if t in monthly_returns.columns and monthly_returns[t].notna().any()]
                    if not available:
                        st.warning("Yahoo did not return usable historical prices for the selected companies.")
                    else:
                        portfolio_returns = monthly_returns[available].mean(axis=1, skipna=True).dropna()
                        benchmark = monthly_returns["SPY"].reindex(portfolio_returns.index) if "SPY" in monthly_returns else pd.Series(dtype=float)
                        growth = (1 + portfolio_returns).cumprod()
                        portfolio_cagr = growth.iloc[-1] ** (12 / max(1, len(portfolio_returns))) - 1
                        portfolio_vol = portfolio_returns.std() * np.sqrt(12)
                        drawdown = growth / growth.cummax() - 1
                        a, b, c = st.columns(3)
                        a.metric("Equal-weight CAGR", f"{portfolio_cagr:.1%}")
                        b.metric("Annualized volatility", f"{portfolio_vol:.1%}" if pd.notna(portfolio_vol) else "N/A")
                        c.metric("Maximum drawdown", f"{drawdown.min():.1%}")
                        chart = pd.DataFrame({"Selected companies": growth})
                        if benchmark.notna().any(): chart["SPY benchmark"] = (1 + benchmark.fillna(0)).cumprod()
                        st.line_chart(chart, use_container_width=True)
                        st.caption(f"Price history available for {len(available)} of {len(tickers)} selected companies. Equal-weight monthly returns use available price observations; transaction costs, taxes and rebalancing costs are not included.")
                        perf = pd.DataFrame({"Portfolio monthly return": portfolio_returns, "SPY monthly return": benchmark})
                        st.download_button("Download monthly return series", perf.to_csv().encode(), "historical_performance.csv", "text/csv")
                except Exception as exc:
                    st.error(f"Historical price download failed: {exc}")
    st.info("**Metric definitions:** STA = (net income − operating cash flow) ÷ total assets; P/E and P/B use current Yahoo share prices and JANalytics SEC fundamentals; Enterprise Yield = EBIT ÷ enterprise value; GPA = gross profit ÷ total assets; CFOA = operating cash flow ÷ total assets. A missing value is left blank and ranked last, never treated as zero. Enterprise Yield is an EBIT/EV yield, so a higher positive value indicates more operating earnings relative to enterprise value.")
    st.warning("yfinance is an unofficial community library, and Yahoo data may be delayed, rate-limited or incomplete; statement labels vary by company. This educational screen is not a forecast or personalized investment advice.")
    st.stop()

st.subheader("Filter the company universe")
f1, f2, f3, f4 = st.columns([1, 1, 1.25, 1])
sector_values = sorted(data["Sector"].unique().tolist())
selected_sectors = f1.multiselect("Sector", sector_values, default=sector_values)
industry_values = sorted(data.loc[data["Sector"].isin(selected_sectors), "Industry"].unique().tolist()) if selected_sectors else []
selected_industries = f2.multiselect("Industry", industry_values, default=industry_values)
search = f3.text_input("Company / ticker", placeholder="Search a name or ticker")
min_completeness = f4.slider("Minimum data completeness (%)", 0, 100, 0, 10, help="Filters out companies whose source-data completeness score is below this percentage. It measures how much data is available, not how financially strong the company is. Set to 0% to include companies regardless of completeness.")
filtered = data[data["Sector"].isin(selected_sectors) & data["Industry"].isin(selected_industries)].copy()
if search.strip():
    filtered = filtered[filtered["Company"].str.contains(search, case=False, na=False) | filtered["Ticker"].str.contains(search, case=False, na=False)]
if "Data Completeness %" in filtered:
    filtered = filtered[pd.to_numeric(filtered["Data Completeness %"], errors="coerce").fillna(0) >= min_completeness]
SECTOR_COLORS = sector_color_map(data["Sector"].dropna().unique())
if filtered.empty:
    st.warning("No companies match these filters. Widen your filters to continue.")
    st.stop()

stages, final, audit = run_screen(filtered, cuts, weights, demean_flags)
s1, s2, s3 = stages[1], stages[2], stages[3]
removed1 = int((s1.Status == 'Removed at Stage 1').sum())
removed2 = int((s2.Status == 'Removed at Stage 2').sum())
removed3 = int((s3.Status == 'Removed at Stage 3').sum())

# The recommended portfolio is a ranked shortlist of companies that survived all stages.
# It intentionally does not assign target investment weights.
portfolio = final.copy()

# Three clear top-level destinations: overview, full stage analysis, and portfolio actions.
overview_tab, analysis_tab, recommendations_tab = st.tabs(["Overview", "Stage Analysis", "Buy / Sell Recommendations"])

with overview_tab:
    st.header("Screening overview")
    st.caption("A snapshot of the selected company universe and the results of your current screening settings.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Companies screened", f"{len(filtered):,}", help="Companies matching the current sector, industry and completeness filters.", border=True)
    k2.metric("After Stage 1", f"{max(0, len(s1) - removed1):,}", delta=f"−{removed1} removed" if removed1 else "No removals", help="Companies remaining after the safety screen.", border=True)
    k3.metric("After Stage 2", f"{max(0, len(s2) - removed2):,}", delta=f"−{removed2} removed" if removed2 else "No removals", help="Companies remaining after the growth and margin screen.", border=True)
    k4.metric("Recommended portfolio", f"{len(final):,}", delta=f"−{removed3} removed in Stage 3" if removed3 else "Final survivors", help="Companies that survived all three stages.", border=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Sectors represented", f"{filtered['Sector'].nunique():,}", border=True)
    m2.metric("Industries represented", f"{filtered['Industry'].nunique():,}", border=True)
    valid_z = pd.to_numeric(final.get("Z_Score", pd.Series(dtype=float)), errors="coerce").dropna()
    m3.metric("Average final Z-score", f"{valid_z.mean():.2f}" if len(valid_z) else "N/A", help="Mean of available estimated Z-scores among final survivors.", border=True)
    left, right = st.columns([1.25, 1])
    with left:
        sector_chart = filtered.groupby("Sector", as_index=False).size().sort_values("size", ascending=False)
        st.plotly_chart(px.bar(sector_chart, x="Sector", y="size", color="Sector", color_discrete_map=SECTOR_COLORS, title="Starting universe by sector", labels={"size": "Companies"}), use_container_width=True)
    with right:
        stage_summary = pd.DataFrame({"Stage": ["Starting universe", "After Stage 1", "After Stage 2", "Final portfolio"], "Companies": [len(filtered), max(0, len(s1)-removed1), max(0, len(s2)-removed2), len(final)]})
        st.plotly_chart(px.line(stage_summary, x="Stage", y="Companies", markers=True, title="Companies remaining after each stage"), use_container_width=True)
    st.subheader("Current top-ranked companies")
    top_cols = ["Final_Rank", "Ticker", "Company", "Sector", "Industry", "FinalScore", "STA", "SNOA", "Z_Score", "GPA", "BTM", "CFOA"]
    top_view = final[[c for c in top_cols if c in final]].head(20)
    st.dataframe(style_sector_cells(top_view, SECTOR_COLORS), use_container_width=True, hide_index=True)
    with st.expander("Browse the company database"):
        show_cols = ["Ticker", "Company", "Sector", "Industry", "STA", "SNOA", "Z_Score", "RevenueGrowth", "RevenueCAGR2Y", "GrossMargin", "GPA", "BTM", "CFOA", "PE", "PB", "EnterpriseYield", "DataDate", "DataStatus", "FinancialFieldsAvailable"]
        st.dataframe(data[[c for c in show_cols if c in data]], use_container_width=True, hide_index=True)
        st.download_button("Download company database CSV", data.to_csv(index=False).encode(), "company_universe.csv", "text/csv", key="overview_download_database")
        with st.expander("Underlying JANalytics SEC financial fields"):
            raw_fields = [c for c in data.columns if c in ["NetIncome", "OperatingCashFlow", "GrossProfit", "TotalAssets", "StockholdersEquity", "TotalLiabilities", "CashAndEquivalents", "TotalDebt", "CurrentAssets", "CurrentLiabilities", "RetainedEarnings", "TotalRevenue", "CostOfRevenue", "SellingGeneralAdministrative", "CapitalExpenditures", "DepreciationAndAmortization"] or "_FY" in c]
            raw_view = data[[c for c in ["Ticker", "Company"] + raw_fields if c in data.columns]]
            st.dataframe(raw_view, use_container_width=True, hide_index=True)
            st.download_button("Download underlying statement fields", raw_view.to_csv(index=False).encode(), "yahoo_statement_fields.csv", "text/csv")
    st.info("**Data-method note:** Yahoo does not provide eight annual gross-margin observations for every company. Stage 2 therefore uses available one-year revenue growth, two-year revenue CAGR and gross margin as transparent proxies, rather than presenting them as seven-year MS/MG. The Z-score uses current market capitalization with available statement fields, so it is an estimate rather than a definitive standard Altman Z-score. Missing values are not fabricated.")

with analysis_tab:
    st.header("Stage analysis & recommended portfolio")
    st.caption("Each stage ranks the surviving population again. The final portfolio is formed from companies that survive all three stages.")
    st1_tab, st2_tab, st3_tab, portfolio_tab, audit_tab = st.tabs(["Stage 1 · Safety", "Stage 2 · Growth & margins", "Stage 3 · Profitability", "Recommended Portfolio", "Elimination Audit"])
    with st1_tab:
        st.markdown("""
        ### What Stage 1 measures: safety and accounting quality
        - **STA (scaled total accruals)** = (net income − operating cash flow) ÷ total assets. It compares accounting earnings with cash generated by operations. Higher values can mean earnings are less supported by cash, so **lower is preferred** in this screen.
        - **SNOA (scaled net operating assets)** = [(total assets − cash) − (total liabilities − debt)] ÷ total assets. It estimates net operating assets relative to the asset base. Higher values can be associated with more accrual-heavy operating assets, so **lower is preferred** as a screening signal.
        - **Estimated Altman Z-score** = 1.2 × working capital/assets + 1.4 × retained earnings/assets + 3.3 × operating income/assets + 0.6 × market capitalization/total liabilities + revenue/assets. **Higher is generally better**; a low score can indicate distress risk. This is an estimate based on current market capitalization and available statement fields, not a definitive standard Z-score.

        Each metric is ranked in the preferred direction and combined using the selected weights. If industry demeaning is enabled, the metric is adjusted relative to its industry's average before ranking. The weakest composite ranks are eliminated. These ratios are screening signals, not proof of fraud or a guarantee of safety.
        """)
        st.caption("Industry demeaning is **ON** for Stage 1." if demean_flags[1] else "Industry demeaning is **OFF** for Stage 1; raw ratio values are ranked.")
        if demean_flags[1] and len(s1):
            preview = adjusted_values(s1, ["STA", "SNOA", "Z_Score"], True)
            preview_cols = ["Ticker", "Industry", "STA", "STA_IndustryMean", "STA_Adj", "SNOA", "SNOA_IndustryMean", "SNOA_Adj", "Z_Score", "Z_Score_IndustryMean", "Z_Score_Adj"]
            with st.expander("Check how Stage 1 demeaning changes the values"):
                st.caption("Adjusted value = raw ratio − that industry's average. These adjusted values are what the rank calculations use.")
                st.dataframe(preview[[c for c in preview_cols if c in preview]], use_container_width=True, hide_index=True)
        cols = ["Stage1_CurrentRank", "Ticker", "Company", "Sector", "Industry", "STA", "SNOA", "Z_Score", "Stage1_Score", "Status"]
        st.dataframe(style_sector_cells(s1[[c for c in cols if c in s1]], SECTOR_COLORS), use_container_width=True, hide_index=True)
        st.download_button("Download Stage 1 results", s1.to_csv(index=False).encode(), "stage1_safety.csv", "text/csv")
    with st2_tab:
        st.markdown("""
        ### What Stage 2 measures: growth and margins
        - **One-year revenue growth** = the percentage change in revenue between the latest two available annual JANalytics financial data. Higher growth is preferred, although unusually high growth is not automatically sustainable.
        - **Two-year revenue CAGR** = the compound annual revenue growth rate calculated from the latest and third-latest available JANalytics revenue figures. It summarizes the annualized growth pace across that period.
        - **Gross margin** = gross profit ÷ revenue. It shows how much revenue remains after the direct costs of goods or services, before operating expenses. Higher margin is preferred in this screen, but margins differ by industry.

        JANalytics does not provide consistent seven-year annual margin histories for every company, so this stage uses these clearly labelled shorter-horizon proxies rather than claiming to calculate seven-year MS/MG. These growth/margin metrics are ranked in the preferred direction and combined with the refreshed Stage 1 score; the weakest cumulative ranks are eliminated.
        """)
        st.caption("Industry demeaning is **ON** for Stage 2." if demean_flags[2] else "Industry demeaning is **OFF** for Stage 2; raw ratio values are ranked.")
        if demean_flags[2] and len(s2):
            preview = adjusted_values(s2, ["RevenueGrowth", "RevenueCAGR2Y", "GrossMargin"], True)
            preview_cols = ["Ticker", "Industry", "RevenueGrowth", "RevenueGrowth_IndustryMean", "RevenueGrowth_Adj", "RevenueCAGR2Y", "RevenueCAGR2Y_IndustryMean", "RevenueCAGR2Y_Adj", "GrossMargin", "GrossMargin_IndustryMean", "GrossMargin_Adj"]
            with st.expander("Check how Stage 2 demeaning changes the values"):
                st.caption("Adjusted value = raw ratio − that industry's average. These adjusted values are what the rank calculations use.")
                st.dataframe(preview[[c for c in preview_cols if c in preview]], use_container_width=True, hide_index=True)
        cols = ["Ticker", "Company", "Sector", "Industry", "RevenueGrowth", "RevenueCAGR2Y", "GrossMargin", "Stage1_Score", "Stage2Metrics_Score", "Cumulative12", "Status"]
        st.dataframe(style_sector_cells(s2[[c for c in cols if c in s2]], SECTOR_COLORS), use_container_width=True, hide_index=True)
        st.download_button("Download Stage 2 results", s2.to_csv(index=False).encode(), "stage2_growth_margins.csv", "text/csv")
    with st3_tab:
        st.markdown("""
        ### What Stage 3 measures: profitability, value and cash generation
        - **GPA (gross profitability to assets)** = gross profit ÷ total assets. It measures gross profit generated per dollar of assets. Higher is preferred.
        - **BTM (book-to-market)** = book shareholders' equity ÷ current market capitalization. A higher value can indicate that book equity is high relative to market capitalization, which this screen treats as a potential value signal. It is a simplified market-value measure; interpret it cautiously and consistently with your course's methodology.
        - **CFOA (cash flow from operations to assets)** = operating cash flow ÷ total assets. It measures operating cash generated per dollar of assets. Higher is preferred.

        The three ratios are ranked separately in the preferred direction, then combined using the selected weights. Missing observations are ranked last rather than replaced with zero. The final portfolio consists of the companies that survive all three stages.
        """)
        st.caption("Industry demeaning is **ON** for Stage 3." if demean_flags[3] else "Industry demeaning is **OFF** for Stage 3; raw ratio values are ranked.")
        if demean_flags[3] and len(final):
            preview = adjusted_values(final, ["GPA", "BTM", "CFOA"], True)
            preview_cols = ["Ticker", "Industry", "GPA", "GPA_IndustryMean", "GPA_Adj", "BTM", "BTM_IndustryMean", "BTM_Adj", "CFOA", "CFOA_IndustryMean", "CFOA_Adj"]
            with st.expander("Check how Stage 3 demeaning changes the values"):
                st.caption("Adjusted value = raw ratio − that industry's average. These adjusted values are what the rank calculations use.")
                st.dataframe(preview[[c for c in preview_cols if c in preview]], use_container_width=True, hide_index=True)
        cols = ["Final_Rank", "Ticker", "Company", "Sector", "Industry", "GPA", "BTM", "CFOA", "Stage1_Score", "Stage2Metrics_Score", "Stage3_Score", "FinalScore", "Status"]
        st.dataframe(style_sector_cells(final[[c for c in cols if c in final]], SECTOR_COLORS), use_container_width=True, hide_index=True)
        st.download_button("Download final survivors", final.to_csv(index=False).encode(), "stage3_survivors.csv", "text/csv")
    with portfolio_tab:
        st.subheader("Recommended portfolio")
        st.caption("This is a ranked shortlist of companies that survived all three screening stages. It does not assign investment amounts or target portfolio weights.")
        if len(portfolio):
            st.metric("Companies that passed all three stages", f"{len(portfolio):,}")
            portfolio_cols = ["Final_Rank", "Ticker", "Company", "Sector", "Industry", "FinalScore", "STA", "SNOA", "Z_Score", "RevenueGrowth", "RevenueCAGR2Y", "GrossMargin", "GPA", "BTM", "CFOA"]
            portfolio_view = portfolio[[c for c in portfolio_cols if c in portfolio]].sort_values("Final_Rank")
            st.dataframe(style_sector_cells(portfolio_view, SECTOR_COLORS), use_container_width=True, hide_index=True)
            st.download_button("Download recommended portfolio", portfolio.to_csv(index=False).encode(), "recommended_portfolio.csv", "text/csv")
        else:
            st.warning("No companies survived the current screening settings.")


    with audit_tab:
        if audit.empty:
            st.write("No companies were eliminated under the current settings.")
        else:
            st.dataframe(audit, use_container_width=True, hide_index=True)
            st.download_button("Download elimination audit", audit.to_csv(index=False).encode(), "elimination_audit.csv", "text/csv")
with recommendations_tab:
    st.header("Buy / Sell recommendations")
    st.caption("SELL decisions focus on accrual-quality red flags. BUY decisions focus on profitability and value. Z-score is a separate financial-distress context flag, not a flipped BUY/SELL rule.")

    with st.expander("Methodology: what makes a BUY or SELL?", expanded=True):
        st.markdown("""
        ### SELL: accrual-quality red flags
        **STA** is calculated here as `(net income − operating cash flow) ÷ total assets`. A higher value means accounting earnings exceed operating cash flow by more relative to assets, which can be a warning sign about earnings quality. **SNOA** is calculated as `[(total assets − cash) − (total liabilities − debt)] ÷ total assets`; higher values indicate more net operating assets relative to the asset base. These are screening indicators, not proof of manipulation.

        A company is flagged for an **accrual red flag** when either STA or SNOA is in the worst 20% of the current filtered portfolio, or when both measures are above their respective medians. The cut-off can be adjusted below. The Z-score does **not** by itself trigger SELL.

        ### BUY: profitability and value ranks
        **GPA** = gross profit ÷ total assets; higher is preferred because the company generates more gross profit per dollar of assets. **CFOA** = operating cash flow ÷ total assets; higher is preferred because operations generate more cash relative to assets. **BTM** = book equity ÷ market capitalization; higher is treated as a value signal in this screen, but it is an imperfect proxy and should be interpreted carefully.

        BUY decisions use **only GPA, BTM and CFOA**. Each metric is ranked across the current final portfolio, with missing values placed last rather than replaced with zero. The profitability/value score is the average rank of these three metrics (rank 1 is best). A company receives BUY if its combined rank falls within the selected top percentile. STA and SNOA do not affect this BUY calculation.

        ### SELL: accrual-quality red flags
        **STA** is `(net income − operating cash flow) ÷ total assets`; a higher value can indicate that accounting earnings are less supported by operating cash. **SNOA** is `[(total assets − cash) − (total liabilities − debt)] ÷ total assets`; higher values are treated as an accrual-quality warning signal. These measures are screening indicators, not proof of manipulation. A company receives a SELL if it falls outside the selected BUY profitability/value threshold; the SELL explanation separately identifies when an STA/SNOA accrual flag is present. STA and SNOA do not change a company's BUY eligibility.
        

        ### Z-score: a separate risk check, not the recommendation switch
        The app shows the estimated Altman Z-score and a separate review flag. A low Z-score may suggest financial distress and deserves investigation, but it does not automatically determine BUY or SELL. The estimate uses current market capitalization and available statement fields, so it may differ from a definitive standard-model result.

        ### Other screening metrics and data quality
        The overall survivor portfolio still reflects all three stages: STA, SNOA and estimated Z-score; Stage 2 revenue growth, two-year revenue CAGR and gross margin; and Stage 3 GPA, BTM and CFOA. JANalytics does not provide consistent seven-year margin histories for all companies, so Stage 2 uses explicitly labelled shorter-horizon proxies instead of claiming to calculate the requested seven-year MS/MG. Missing financial inputs remain missing; metric ranks put missing observations last. Companies without STA remain visible in the retrieved universe and are listed separately rather than silently disappearing from the app.
        """)

    if len(portfolio):
        # Signals are intentionally NOT a simple inversion of Z-score or the overall composite.
        signal_controls_1, signal_controls_2 = st.columns(2)
        buy_pct = signal_controls_1.slider("BUY: top percentile of profitability/value ranks", 5, 80, 40, 5, key="buy_threshold")
        accrual_cut = signal_controls_2.slider("Accrual red-flag threshold (worst percentile)", 10, 40, 20, 5, key="accrual_flag_threshold")

        recs = portfolio.copy().sort_values(["Final_Rank", "Ticker"]).reset_index(drop=True)
        # Build directional metric ranks independently of the full screening score.
        for metric in ["STA", "SNOA"]:
            vals = pd.to_numeric(recs[metric], errors="coerce")
            # For accrual flags, larger values are worse; percentile is 0..100.
            recs[f"{metric}_BadPct"] = vals.rank(method="average", pct=True) * 100
        sta_bad = recs["STA_BadPct"] >= (100 - accrual_cut)
        snoa_bad = recs["SNOA_BadPct"] >= (100 - accrual_cut)
        both_above_median = (pd.to_numeric(recs["STA"], errors="coerce") > pd.to_numeric(recs["STA"], errors="coerce").median()) & (pd.to_numeric(recs["SNOA"], errors="coerce") > pd.to_numeric(recs["SNOA"], errors="coerce").median())
        recs["Accrual_Red_Flag"] = (sta_bad | snoa_bad | both_above_median).fillna(False)

        # Higher GPA, BTM and CFOA are preferred for the BUY-side profitability/value score.
        value_profit_rank_cols = []
        for metric in ["GPA", "BTM", "CFOA"]:
            vals = pd.to_numeric(recs[metric], errors="coerce")
            rank_col = f"{metric}_GoodRank"
            # Missing values are explicitly ranked last.
            recs[rank_col] = vals.rank(method="average", ascending=False, na_option="bottom")
            recs.loc[vals.isna(), rank_col] = len(recs) + 1
            value_profit_rank_cols.append(rank_col)
        recs["Profitability_Value_Score"] = recs[value_profit_rank_cols].mean(axis=1)
        recs["Profitability_Value_Rank"] = recs["Profitability_Value_Score"].rank(method="min", ascending=True)
        recs["Strong_Profitability_Value"] = recs["Profitability_Value_Rank"] <= max(1, int(np.ceil(len(recs) * buy_pct / 100)))

        # BUY eligibility is determined ONLY by GPA, BTM and CFOA. STA/SNOA are
        # used to explain SELL-side accrual warnings, never to override a BUY.
        recs["Signal"] = np.where(recs["Strong_Profitability_Value"], "BUY", "SELL")
        recs["Recommendation_Reason"] = np.select(
            [recs["Strong_Profitability_Value"], recs["Accrual_Red_Flag"]],
            ["BUY: qualifies on combined GPA, BTM and CFOA ranks; STA/SNOA do not affect BUY eligibility.", "SELL: outside the selected BUY profitability/value threshold; also has an STA/SNOA accrual-quality flag."],
            default="SELL: does not meet the selected GPA, BTM and CFOA BUY threshold."
        )
        recs["Z_Score_Review_Flag"] = np.where(pd.to_numeric(recs["Z_Score"], errors="coerce").lt(1.81), "Review: low estimated Z-score", "")

        buy_count = int((recs["Signal"] == "BUY").sum())
        sell_count = int((recs["Signal"] == "SELL").sum())
        red_flag_count = int(recs["Accrual_Red_Flag"].sum())
        a, b, c, d = st.columns(4)
        a.metric("BUY recommendations", f"{buy_count:,}", help="Qualifies based only on the combined GPA, BTM and CFOA rank. STA/SNOA do not affect BUY eligibility.", border=True)
        b.metric("SELL recommendations", f"{sell_count:,}", help="Companies outside the selected GPA/BTM/CFOA BUY threshold; accrual flags are shown separately as context.", border=True)
        c.metric("Accrual red flags", f"{red_flag_count:,}", help="Flagged from STA and/or SNOA relative to the current final portfolio.", border=True)
        d.metric("Low Z-score review flags", f"{int(recs['Z_Score_Review_Flag'].ne('').sum()):,}", help="Separate review flag only; Z-score does not directly decide BUY/SELL.", border=True)

        signal_chart = recs["Signal"].value_counts().reindex(["BUY", "SELL"], fill_value=0).rename_axis("Signal").reset_index(name="Companies")
        st.plotly_chart(px.bar(signal_chart, x="Signal", y="Companies", color="Signal", color_discrete_map={"BUY": "#2E8B57", "SELL": "#C94C4C"}, title="BUY / SELL recommendations"), use_container_width=True)

        def build_case(row, signal):
            pieces = []
            def fmt(metric, pct=False):
                v = pd.to_numeric(pd.Series([row.get(metric)]), errors="coerce").iloc[0]
                if pd.isna(v): return f"{metric}: unavailable"
                return f"{metric}: {v:.1%}" if pct else f"{metric}: {v:.3f}"
            if signal == "BUY":
                pieces.append(f"Profitability/value rank {int(row['Profitability_Value_Rank'])} of {len(recs)}")
                pieces.append(fmt("GPA")); pieces.append(fmt("BTM")); pieces.append(fmt("CFOA"))
            else:
                if bool(row["Accrual_Red_Flag"]):
                    flagged = []
                    if bool(sta_bad.loc[row.name]): flagged.append("STA is in the high-accrual tail")
                    if bool(snoa_bad.loc[row.name]): flagged.append("SNOA is in the high-accrual tail")
                    if bool(both_above_median.loc[row.name]): flagged.append("both STA and SNOA exceed their medians")
                    pieces.extend(flagged or ["STA/SNOA accrual-quality flag"])
                else:
                    pieces.append(f"Profitability/value rank {int(row['Profitability_Value_Rank'])} of {len(recs)} does not meet the BUY threshold")
                    pieces.append(fmt("GPA")); pieces.append(fmt("BTM")); pieces.append(fmt("CFOA"))
            z = pd.to_numeric(pd.Series([row.get("Z_Score")]), errors="coerce").iloc[0]
            if pd.notna(z): pieces.append(f"estimated Z-score {z:.2f}" + (" (separate distress review flag)" if z < 1.81 else " (no low-Z review flag)"))
            if pd.isna(row.get("STA")) or pd.isna(row.get("SNOA")) or pd.isna(row.get("GPA")) or pd.isna(row.get("BTM")) or pd.isna(row.get("CFOA")):
                pieces.append("some key inputs are missing; interpret cautiously")
            return "; ".join(pieces) + "."

        st.subheader("Written investment cases")
        buy_cases = recs[recs["Signal"] == "BUY"].sort_values("Profitability_Value_Rank").head(5)
        sell_cases = recs[recs["Signal"] == "SELL"].copy()
        sell_cases["_priority"] = sell_cases["Accrual_Red_Flag"].astype(int)
        sell_cases = sell_cases.sort_values(["_priority", "STA_BadPct", "SNOA_BadPct", "Profitability_Value_Rank"], ascending=[False, False, False, False]).head(5)
        case_col1, case_col2 = st.columns(2)
        with case_col1:
            st.markdown("#### Top BUY cases")
            if buy_cases.empty:
                st.info("No companies currently fall within the selected BUY percentile. Increase the BUY threshold or review the filters.")
            for _, row in buy_cases.iterrows():
                with st.container(border=True):
                    st.markdown(f"**{row['Ticker']} — {row['Company']}**")
                    st.caption(f"{row['Sector']} · {row['Industry']}")
                    st.write(build_case(row, "BUY"))
        with case_col2:
            st.markdown("#### Top SELL cases")
            if sell_cases.empty:
                st.info("No SELL cases in the current filtered portfolio.")
            for _, row in sell_cases.iterrows():
                with st.container(border=True):
                    st.markdown(f"**{row['Ticker']} — {row['Company']}**")
                    st.caption(f"{row['Sector']} · {row['Industry']}")
                    st.write(build_case(row, "SELL"))

        st.subheader("Company-level recommendations")
        recommendation_cols = ["Signal", "Recommendation_Reason", "Final_Rank", "Profitability_Value_Rank", "Ticker", "Company", "Sector", "Industry", "FinalScore", "STA", "SNOA", "Accrual_Red_Flag", "Z_Score", "Z_Score_Review_Flag", "RevenueGrowth", "RevenueCAGR2Y", "GrossMargin", "GPA", "BTM", "CFOA"]
        recommendation_view = recs[[c for c in recommendation_cols if c in recs]]
        st.dataframe(style_sector_cells(recommendation_view, SECTOR_COLORS), use_container_width=True, hide_index=True)
        st.download_button("Download BUY / SELL recommendations", recs.to_csv(index=False).encode(), "buy_sell_recommendations.csv", "text/csv")
        st.caption("Filters above apply before screening and recommendations, so changing sector, industry, search or completeness changes the companies being ranked and flagged. BUY/SELL labels are educational screening outputs, not predictions of future returns.")
    else:
        st.warning("No companies survived the screening process, so there are no portfolio recommendations to display.")

st.caption("Sources: JANalytics SEC company dataset and Yahoo Finance prices. Financial fields may be blank when SEC filings do not provide comparable data. This educational tool does not provide personalized investment advice.")
