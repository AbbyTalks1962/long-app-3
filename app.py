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
            if normalized == key:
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
                                 progress=False, threads=4, group_by="column")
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


# Educational research interface. Missing inputs are never scored as zero.
METRICS = {
 'STA':('Scaled total accruals','Earnings minus operating cash flow, divided by assets.',False),
 'SNOA':('Scaled net operating assets','Estimated operating assets less operating liabilities, relative to assets.',False),
 'Z_Score':('Altman Z-score','Original manufacturing-company financial distress model; not appropriate for all industries.',True),
 'PMAN':('Probability of manipulation','Published manipulation probability model; requires additional historical inputs.',False),
 'PFD':('Probability of financial distress','Published distress probability model; requires additional historical market and accounting inputs.',False),
 'F_Score':('Piotroski F-score','Nine accounting tests of financial strength; all nine must be available.',True),
 'M_Score':('Beneish M-score','Eight-variable earnings manipulation indicator, not proof of fraud.',False),
 'GPA':('Gross profitability','Gross profit divided by assets.',True),
 'CFOA':('Cash flow on assets','Operating cash flow divided by assets.',True),
 'BTM':('Book-to-market','Book equity divided by market capitalization.',True),
 'PE':('Price-to-earnings','Market capitalization divided by positive annual earnings. Lower means cheaper relative to earnings.',False),
 'PB':('Price-to-book','Market capitalization divided by positive book equity.',False),
 'EnterpriseYield':('EBIT enterprise yield','Operating income divided by enterprise value.',True),
 'CFYield':('Operating cash flow yield','Operating cash flow divided by market capitalization.',True),
 'FCFYield':('Free cash flow yield','Operating cash flow less capital expenditure, divided by market capitalization.',True),
 'ROA':('Return on assets','Net income divided by assets.',True),
 'ROC':('Return on capital','EBIT divided by estimated debt plus equity less cash.',True),
 'GrossMargin':('Gross margin','Gross profit divided by revenue.',True),
 'RevenueGrowth':('Revenue growth','Annual revenue change.',True),
 'RevenueCAGR2Y':('Two-year revenue growth','Annualized revenue growth over two years.',True),
 'MS':('Margin stability','Book-specific multi-year margin stability; requires longer comparable history.',True),
 'MG':('Margin growth','Book-specific long-term margin growth; requires longer comparable history.',True),
 'MaxMargin':('Maximum margin rank','Higher percentile of margin stability and growth; requires both measures.',True),
 'LongTermProfitability':('Long-term profitability','Multi-year profitability measure; insufficient history in the snapshot.',True),
}
PERCENT = {'STA','SNOA','GPA','CFOA','BTM','EnterpriseYield','CFYield','FCFYield','ROA','ROC','GrossMargin','RevenueGrowth','RevenueCAGR2Y','PMAN','PFD'}

def enrich(d):
    d=d.copy()
    d['CFYield']=d.OperatingCashFlow/d.MarketCap.where(d.MarketCap>0)
    d['FCFYield']=(d.OperatingCashFlow-d.CapitalExpenditures.abs())/d.MarketCap.where(d.MarketCap>0)
    d['ROA']=d.NetIncome/d.TotalAssets.where(d.TotalAssets>0)
    capital=d.TotalDebt+d.StockholdersEquity-d.CashAndEquivalents
    d['ROC']=d.EBIT/capital.where(capital>0)
    for k in METRICS:
        if k not in d: d[k]=np.nan
        d[k]=pd.to_numeric(d[k],errors='coerce').replace([np.inf,-np.inf],np.nan)
    return d

def rank_sample(d, keys, directions, weights, fraction, completeness=1.0):
    x=d.copy(); keys=[k for k in keys if weights[k]>0]
    if not keys: return x.iloc[:0].copy(), x.iloc[:0].copy()
    values=x[keys].replace([np.inf,-np.inf],np.nan)
    eligible=x.loc[values.notna().mean(axis=1)>=completeness].copy()
    if eligible.empty: return eligible,eligible.copy()
    ranks=pd.DataFrame({k:eligible[k].rank(pct=True,ascending=directions[k]) for k in keys})
    # Missing values receive no score and are not silently rewarded.
    eligible['Research score']=ranks.fillna(0).mul(pd.Series(weights)).sum(axis=1)/sum(weights[k] for k in keys)*100
    eligible=eligible.sort_values(['Research score','Ticker'],ascending=[False,True])
    return eligible,eligible.head(max(1,int(np.ceil(len(eligible)*fraction))))

def glossary(short=False):
    st.dataframe(pd.DataFrame([{'Ratio':v[0], 'Meaning':v[1], 'Preferred in this example':'Higher' if v[2]!=short else 'Lower'} for v in METRICS.values()]),hide_index=True,use_container_width=True)

def show_table(d,keys):
    cols=[k for k in ['Ticker','Company','Sector','Research score']+keys if k in d]
    view=d[cols].rename(columns={k:METRICS[k][0] for k in keys})
    st.dataframe(view,hide_index=True,use_container_width=True)
    st.download_button('Download table (CSV)',view.to_csv(index=False),'research.csv',key='download_'+str(len(cols)))

@st.cache_data(ttl=3600,show_spinner=False)
def company_statements(ticker):
    t=yf.Ticker(ticker.replace('.','-'))
    out={}
    for name,attr in [('Income statement','income_stmt'),('Balance sheet','balance_sheet'),('Cash flow statement','cashflow')]:
        try: out[name]=getattr(t,attr)
        except Exception: out[name]=pd.DataFrame()
    return out

st.title('Equity Screening Lab')
st.caption('Explore accounting information and hypothetical investment strategies. Educational research only.')
with st.sidebar:
    page=st.radio('Explore the app',['Short Strategy','Long Strategy','Individual Stock Analysis','Investing Basics'])
    with st.expander('Data sources and coverage'):
        price_limit=st.selectbox('Companies to request recent prices for',[0,100,500,1500,5000],index=1,help='All companies remain visible. More price requests take longer and may be rate limited.')
        if st.button('Refresh source data'):
            st.cache_data.clear(); st.rerun()
try:
    with st.spinner('Loading company information…'):
        data=enrich(fetch_janalytics_dataset(price_limit))
except Exception as e:
    st.error('The company data could not be loaded. Check the source connection and try refreshing.'); st.caption(str(e)); st.stop()
st.caption(f'{len(data):,} companies · {data.CurrentPrice.notna().sum():,} recent prices · [SEC-derived JANalytics dataset]({JANALYTICS_REPO})')
if page in ['Short Strategy','Long Strategy']:
    short=page=='Short Strategy'
    st.header(page)
    st.write('Explore financial weakness and distress indicators in a hypothetical short screen.' if short else 'Explore financial quality and inexpensive valuations in a hypothetical long screen.')
    if short: st.warning('Short selling can produce losses greater than the original investment. This is a research simulation, not a trading recommendation.')
    available=[k for k in METRICS if data[k].notna().any()]
    defaults=['STA','Z_Score','PMAN','F_Score','M_Score'] if short else ['BTM','STA','Z_Score','PE','F_Score','PMAN','EnterpriseYield','CFYield','GPA']
    with st.sidebar:
        st.subheader('1. Choose financial characteristics')
        keys=st.multiselect('Ratios to compare',available,default=[k for k in defaults if k in available],format_func=lambda k:METRICS[k][0],key=page+'keys')
        st.subheader('2. Choose sample size')
        pct=st.slider('Percentage of eligible companies to highlight',1,50,15,key=page+'pct')
        directions={k:METRICS[k][2]!=short for k in keys}; weights={k:1 for k in keys}
        with st.expander('Advanced ranking and filters'):
            coverage=st.slider('Minimum share of selected ratios available (%)',25,100,100,5,key=page+'coverage')/100
            for k in keys:
                directions[k]=st.radio(METRICS[k][0]+' — preferred direction',['Higher','Lower'],index=0 if directions[k] else 1,key=page+k+'dir')=='Higher'
                weights[k]=st.slider(METRICS[k][0]+' — importance (0 = ignore)',0,5,1,key=page+k+'weight')
            sectors=st.multiselect('Limit to sectors (optional)',sorted(data.Sector.unique()),key=page+'sector')
    pool=data[data.Sector.isin(sectors)] if sectors else data
    eligible,selected=rank_sample(pool,keys,directions,weights,pct/100,coverage)
    overview,results,coverage_tab=st.tabs(['Overview and ratio guide','Screening results','Data availability'])
    with overview:
        a,b,c=st.columns(3); a.metric('Companies in scope',len(pool)); b.metric('Enough data to rank',len(eligible)); c.metric('Highlighted research sample',len(selected))
        funnel=pd.DataFrame({'Stage':['Companies in scope','Enough data to rank','Highlighted sample'],'Companies':[len(pool),len(eligible),len(selected)]})
        st.plotly_chart(px.bar(funnel,x='Companies',y='Stage',orientation='h',text='Companies',title='How many companies remain at each step?'),use_container_width=True)
        st.caption('Companies with insufficient information remain in the universe but may not qualify for this ranking.')
        glossary(short)
    with results:
        if selected.empty: st.info('No companies meet the current data requirements. Choose fewer ratios or request more prices.')
        else:
            st.subheader('Hypothetical research sample'); show_table(selected,keys)
            counts=selected.Sector.value_counts().rename_axis('Sector').reset_index(name='Companies')
            st.plotly_chart(px.bar(counts,x='Companies',y='Sector',color='Sector',color_discrete_map=sector_color_map(data.Sector),title='Which sectors appear in the sample?'),use_container_width=True)
        with st.expander('All eligible companies'): st.dataframe(eligible[['Ticker','Company','Research score']+keys] if 'Research score' in eligible else eligible[['Ticker','Company']],hide_index=True)
    with coverage_tab:
        st.dataframe(pd.DataFrame([{'Ratio':v[0],'Companies with data':int(data[k].notna().sum()),'Coverage (%)':round(data[k].notna().mean()*100,1)} for k,v in METRICS.items()]),hide_index=True)
        st.info('PMAN, PFD and long-history measures are not substituted with unrelated scores. Full F- and M-scores require consecutive complete statements; the current snapshot generally cannot supply them.')
elif page=='Individual Stock Analysis':
    st.header(page)
    query=st.text_input('Search ticker or company name',placeholder='e.g. AAPL').strip()
    if query:
        matches=data[data.Ticker.str.contains(query,case=False,regex=False)|data.Company.str.contains(query,case=False,regex=False)]
        if matches.empty: st.info('No matching company in the dataset.')
        else:
            ticker=st.selectbox('Choose company',matches.Ticker.tolist(),format_func=lambda t:t+' — '+matches.loc[matches.Ticker==t,'Company'].iloc[0]); row=matches[matches.Ticker==ticker].iloc[0]
            st.subheader(row.Company+' ('+ticker+')'); st.caption(row.Sector+' · '+row.Industry)
            a,b,c=st.columns(3); a.metric('Annual revenue (USD millions)',f'{row.TotalRevenue:,.1f}' if pd.notna(row.TotalRevenue) else 'Unavailable'); b.metric('Net income (USD millions)',f'{row.NetIncome:,.1f}' if pd.notna(row.NetIncome) else 'Unavailable'); c.metric('Recent share price',f'${row.CurrentPrice:,.2f}' if pd.notna(row.CurrentPrice) else 'Not loaded')
            tabs=st.tabs(['Ratios','Financial statements','Source data','Price history'])
            with tabs[0]:
                st.dataframe(pd.DataFrame([{'Ratio':v[0],'Value':('Unavailable' if pd.isna(row[k]) else f'{row[k]:.2%}' if k in PERCENT else f'{row[k]:.3f}'),'Meaning':v[1]} for k,v in METRICS.items()]),hide_index=True,use_container_width=True)
            with tabs[1]:
                st.caption('JANalytics reported financial highlights, USD millions. Full annual statements are optional Yahoo supplemental data.')
                for name,fields in [('Income statement',['TotalRevenue','GrossProfit','EBIT','NetIncome']),('Balance sheet',['TotalAssets','TotalLiabilities','StockholdersEquity','TotalDebt','CashAndEquivalents']),('Cash flow',['OperatingCashFlow','CapitalExpenditures'])]:
                    st.write('**'+name+'**'); st.dataframe(pd.DataFrame({'Line item':fields,'USD millions':[row[k] for k in fields]}),hide_index=True)
                if st.checkbox('Load supplemental annual statements from Yahoo Finance'):
                    for name,frame in company_statements(ticker).items():
                        st.write('**'+name+' (USD)**'); st.dataframe(frame) if not frame.empty else st.caption('Unavailable')
            with tabs[2]: st.dataframe(row.drop(labels=['AnnualHistory'],errors='ignore').astype(str).rename('Reported value'))
            with tabs[3]:
                if st.button('Load three years of historical prices'):
                    try:
                        p=yf.Ticker(ticker.replace('.','-')).history(period='3y',auto_adjust=True)
                        if p.empty: st.info('No price history returned.')
                        else: st.line_chart(p.Close,y_label='Adjusted price (USD)',x_label='Date'); st.caption('Adjusted prices reflect splits and distributions; historical performance is not predictive.')
                    except Exception: st.warning('Price history could not be loaded.')
else:
    st.header('Investing Basics')
    learn,examples,test=st.tabs(['Learn the concepts','Example strategies','Historical strategy laboratory'])
    with learn:
        st.write('A long position gains when its price rises; a short position gains when its price falls, before costs. Short positions can have unlimited losses. Value research compares prices with financial fundamentals. Diversification can reduce company-specific risk but cannot eliminate losses.')
        glossary()
    with examples:
        st.dataframe(pd.DataFrame([('Deep value','High book-to-market and enterprise yield'),('Quality','High gross profitability and low accruals'),('Financial weakness','High accruals and low financial health'),('Cash flow value','High cash flow yield and cash flow on assets')],columns=['Example','Characteristics']),hide_index=True)
    with test:
        st.warning('Only about three years of partial annual financial history may be available. Past performance does not predict future results. Current-universe survivorship bias and incomplete historical filing dates limit this exercise.')
        st.write('A valid historical test must use only financial statements known at the time. The current JANalytics snapshot does not provide complete point-in-time records for the full ratio set. Instead, this laboratory demonstrates historical price outcomes for a user-selected sample without pretending that current ratios were known in the past.')
        st.caption('Retrospective price illustration — not a valid predictive strategy backtest.')
        choices=[k for k in METRICS if data[k].notna().any()]
        keys=st.multiselect('Current characteristics for the illustrative sample',choices,default=['STA'] if 'STA' in choices else [],format_func=lambda k:METRICS[k][0])
        side=st.radio('Hypothetical position',['Long','Short'],horizontal=True)
        pct=st.slider('Sample percentage',1,50,10)
        years=st.slider('Historical price window (years)',1,3,3)
        limit=st.slider('Maximum sample companies to illustrate',5,50,20)
        if st.button('Run historical price illustration'):
            _,sample=rank_sample(data,keys,{k:METRICS[k][2]!=(side=='Short') for k in keys},{k:1 for k in keys},pct/100)
            symbols=sample.Ticker.head(limit).tolist()
            if not symbols: st.info('No eligible sample.')
            else:
                try:
                    p=yf.download(symbols+['SPY'],period=f'{years}y',auto_adjust=True,progress=False,threads=4)['Close']
                    if isinstance(p,pd.Series): p=p.to_frame()
                    p=p.dropna(axis=1,how='all').sort_index(); usable=[k for k in symbols if k in p and pd.notna(p[k].iloc[0]) and pd.notna(p[k].iloc[-1])]
                    if not usable: st.info('No complete price series for the selected sample.')
                    else:
                        normalized=p[usable]/p[usable].iloc[0]; value=normalized.mean(axis=1,skipna=False); value=2-value if side=='Short' else value
                        result=pd.DataFrame({'Illustrative sample':value*100})
                        if 'SPY' in p and pd.notna(p.SPY.iloc[0]): result['S&P 500 ETF benchmark']=p.SPY/p.SPY.iloc[0]*100
                        st.line_chart(result,y_label='Value of hypothetical $100',x_label='Date'); st.caption(f'{len(usable)} complete price series of {len(symbols)} requested. Fixed initial equal allocation; excludes trading and borrowing costs, margin calls and delisted companies. Selection uses current information, so look-ahead bias is unavoidable.')
                except Exception as e: st.warning('Historical prices unavailable. Try a smaller sample.'); st.caption(str(e))
