import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# ==============================================================================
# PAGE CONFIG
# ==============================================================================
st.set_page_config(
    page_title="Portfolio Risk Analytics",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# CUSTOM STYLING
# ==============================================================================
st.markdown("""
<style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: #1a1f2e; border: 1px solid #2d3548;
        border-radius: 10px; padding: 16px 12px; box-shadow: 0 2px 8px rgba(0,0,0,0.3);
    }
    div[data-testid="stMetricLabel"] { font-size: 13px; color: #8b93a7; font-weight: 500; }
    div[data-testid="stMetricValue"] { font-size: 26px; font-weight: 700; }
    h1 {
        font-weight: 800;
        background: linear-gradient(90deg, #4C9AFF, #7C5CFF);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        padding-bottom: 8px;
    }
    h2, h3 { color: #E6E9F0; font-weight: 600; margin-top: 1.5rem; }
    section[data-testid="stSidebar"] { background-color: #12151f; border-right: 1px solid #2d3548; }
    div[data-testid="stButton"] button {
        background: linear-gradient(90deg, #4C9AFF, #7C5CFF);
        color: white; border: none; border-radius: 8px; font-weight: 600; padding: 8px 0;
    }
    div[data-testid="stButton"] button:hover { opacity: 0.9; }
    div[data-testid="stDataFrame"], div[data-testid="stDataEditor"] { border-radius: 8px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# HEADER
# ==============================================================================
st.markdown("# Portfolio Risk & Performance Analytics")
st.markdown(
    "<p style='color:#8b93a7; font-size:16px; margin-top:-10px;'>"
    "Search any public company, build a multi-currency portfolio, and analyze risk-adjusted performance in real time."
    "</p>",
    unsafe_allow_html=True
)
st.divider()

# ==============================================================================
# CURRENCY HELPERS
# ==============================================================================
CURRENCY_SYMBOLS = {
    'USD': '$', 'EUR': '\u20ac', 'GBP': '\u00a3', 'JPY': '\u00a5', 'INR': '\u20b9', 'CNY': '\u00a5',
    'CHF': 'CHF ', 'CAD': 'C$', 'AUD': 'A$', 'HKD': 'HK$', 'KRW': '\u20a9', 'SGD': 'S$'
}
SUPPORTED_OUTPUT_CURRENCIES = ['USD', 'EUR', 'GBP', 'JPY', 'INR', 'CNY', 'CHF', 'CAD', 'AUD', 'HKD']

def currency_symbol(ccy):
    return CURRENCY_SYMBOLS.get(ccy, ccy + ' ')

@st.cache_data(show_spinner=False)
def get_fx_series(from_ccy, to_ccy, start, end):
    """Fetch a daily FX conversion series (1 unit of from_ccy -> to_ccy). Tries direct pair,
    then inverse pair, then bridges through USD if needed."""
    if from_ccy == to_ccy:
        return None

    for pair, invert in [(f"{from_ccy}{to_ccy}=X", False), (f"{to_ccy}{from_ccy}=X", True)]:
        try:
            fx = yf.download(pair, start=start, end=end, progress=False)['Close']
            if isinstance(fx, pd.DataFrame):
                fx = fx.iloc[:, 0]
            fx = fx.dropna()
            if len(fx) > 0:
                return (1 / fx) if invert else fx
        except Exception:
            continue

    if from_ccy != 'USD' and to_ccy != 'USD':
        fx1 = get_fx_series(from_ccy, 'USD', start, end)
        fx2 = get_fx_series('USD', to_ccy, start, end)
        if fx1 is not None and fx2 is not None:
            common_idx = fx1.index.intersection(fx2.index)
            if len(common_idx) > 0:
                return fx1.loc[common_idx] * fx2.loc[common_idx]

    return None

def convert_series_to_currency(price_series, from_ccy, to_ccy, start, end):
    if from_ccy == to_ccy:
        return price_series
    fx = get_fx_series(from_ccy, to_ccy, start, end)
    if fx is None:
        st.warning(f"No FX rate found for {from_ccy} to {to_ccy}. Left {from_ccy} prices unconverted -- treat results with caution.")
        return price_series
    fx = fx.reindex(price_series.index).ffill().bfill()
    return price_series * fx

@st.cache_data(show_spinner=False)
def lookup_currency(symbol):
    try:
        info = yf.Ticker(symbol).fast_info
        ccy = info.get('currency', None)
        return ccy if ccy else 'USD'
    except Exception:
        return 'USD'

# ==============================================================================
# SUGGESTIONS ENGINE
# ==============================================================================
def generate_suggestions(sharpe, sortino, beta, alpha, mdd, var_95, holding_df):
    suggestions = []

    if sharpe >= 2.0:
        suggestions.append(("positive", f"Sharpe ratio of {sharpe:.2f} indicates strong risk-adjusted returns. The portfolio is being well compensated for the risk it carries."))
    elif sharpe >= 1.0:
        suggestions.append(("info", f"Sharpe ratio of {sharpe:.2f} is reasonable. There may be room to improve the risk-return tradeoff by trimming lower-performing, higher-volatility holdings."))
    else:
        suggestions.append(("warning", f"Sharpe ratio of {sharpe:.2f} is low, meaning the portfolio is not being well compensated for the risk taken. Consider reducing exposure to highly volatile positions or reassessing the overall allocation."))

    if not np.isnan(sortino) and (sortino - sharpe) > 1.0:
        suggestions.append(("info", "The gap between Sortino and Sharpe ratios suggests much of the portfolio's volatility comes from upside moves rather than downside risk, which is a favorable pattern."))

    if beta > 1.3:
        suggestions.append(("warning", f"Beta of {beta:.2f} means the portfolio is meaningfully more volatile than the benchmark. In a market downturn, losses may be amplified. Consider adding lower-beta or defensive holdings."))
    elif beta < 0.6:
        suggestions.append(("info", f"Beta of {beta:.2f} indicates a defensive portfolio that moves less than the market. This can reduce downside risk but may also cause the portfolio to lag during strong market rallies."))

    if alpha > 0.03:
        suggestions.append(("positive", f"Annualized alpha of {alpha*100:.2f}% suggests the portfolio has generated meaningful excess return beyond what its market exposure alone would explain."))
    elif alpha < -0.03:
        suggestions.append(("warning", f"Annualized alpha of {alpha*100:.2f}% is negative, meaning the portfolio has underperformed what would be expected given its market risk. Consider reviewing holdings that may be dragging on performance."))

    if mdd < -0.25:
        suggestions.append(("warning", f"Maximum drawdown of {mdd*100:.1f}% represents a significant peak-to-trough decline. Consider whether this level of loss is consistent with the intended risk tolerance."))
    elif mdd > -0.10:
        suggestions.append(("positive", f"Maximum drawdown of {mdd*100:.1f}% is relatively contained, suggesting the portfolio has held up well during adverse periods."))

    if var_95 < -0.03:
        suggestions.append(("warning", f"95% daily Value at Risk of {var_95*100:.2f}% means that on the worst 5% of days, losses have historically exceeded this threshold. This is a meaningful single-day risk level worth monitoring."))

    if len(holding_df) > 0:
        max_weight_row = holding_df.loc[holding_df['Weight'].idxmax()]
        if max_weight_row['Weight'] > 0.35:
            suggestions.append(("warning", f"{max_weight_row['Ticker']} makes up {max_weight_row['Weight']*100:.1f}% of the portfolio. This level of concentration increases single-stock risk; diversifying further could reduce reliance on any one holding."))

    if len(holding_df) < 5:
        suggestions.append(("info", f"The portfolio holds only {len(holding_df)} position(s). Adding more holdings across sectors could reduce idiosyncratic risk."))

    return suggestions

# ==============================================================================
# SESSION STATE -- PORTFOLIO STORAGE
# ==============================================================================
if "portfolio" not in st.session_state:
    st.session_state.portfolio = pd.DataFrame({
        "Ticker": ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM"],
        "Company": ["Apple Inc.", "Microsoft Corp.", "Alphabet Inc.", "Amazon.com Inc.", "JPMorgan Chase & Co."],
        "Currency": ["USD", "USD", "USD", "USD", "USD"],
        "Weight (%)": [20.0, 20.0, 20.0, 20.0, 20.0]
    })

# ==============================================================================
# SIDEBAR -- SEARCH & ADD COMPANIES
# ==============================================================================
st.sidebar.header("Portfolio Setup")
st.sidebar.markdown("**Search for a company by name or ticker**")

search_query = st.sidebar.text_input(
    "Search", placeholder="e.g. Tesla, Coca-Cola, Toyota...", label_visibility="collapsed"
)

if search_query:
    try:
        search_results = yf.Search(search_query, max_results=8).quotes
    except Exception:
        search_results = []

    options = {}
    for r in search_results:
        symbol = r.get("symbol")
        name = r.get("shortname") or r.get("longname") or symbol
        qtype = r.get("quoteType", "")
        exch = r.get("exchDisp", "")
        ccy = r.get("currency", "")
        if symbol and qtype in ("EQUITY", "ETF"):
            label = f"{name}  -  {symbol}  -  {exch}" + (f"  -  {ccy}" if ccy else "")
            options[label] = (symbol, name, ccy)

    if options:
        selected_label = st.sidebar.selectbox("Matching results", list(options.keys()))
        if st.sidebar.button("Add to portfolio", width='stretch'):
            symbol, name, ccy = options[selected_label]
            existing = st.session_state.portfolio["Ticker"].values
            if symbol in existing:
                st.sidebar.info(f"{symbol} is already in your portfolio.")
            else:
                if not ccy:
                    ccy = lookup_currency(symbol)
                new_row = pd.DataFrame([{
                    "Ticker": symbol, "Company": name, "Currency": ccy, "Weight (%)": 10.0
                }])
                st.session_state.portfolio = pd.concat(
                    [st.session_state.portfolio, new_row], ignore_index=True
                ).reset_index(drop=True)
                st.rerun()
    else:
        st.sidebar.warning("No matching companies found. Try a different search term.")

st.sidebar.divider()
st.sidebar.markdown("**Your portfolio** -- edit weights or delete a row to remove")

st.session_state.portfolio = st.session_state.portfolio.reset_index(drop=True)

if len(st.session_state.portfolio) > 0:
    edited_df = st.sidebar.data_editor(
        st.session_state.portfolio,
        num_rows="dynamic",
        column_config={
            "Ticker": st.column_config.TextColumn("Ticker", disabled=True),
            "Company": st.column_config.TextColumn("Company", disabled=True),
            "Currency": st.column_config.TextColumn("Ccy", disabled=True, width="small"),
            "Weight (%)": st.column_config.NumberColumn(
                "Weight (%)", min_value=0.0, max_value=100.0, step=1.0
            ),
        },
        hide_index=True,
        width='stretch',
        key="portfolio_editor"
    )
    edited_df = edited_df.reset_index(drop=True)
    st.session_state.portfolio = edited_df
else:
    st.sidebar.info("Search and add companies above to build your portfolio.")
    edited_df = st.session_state.portfolio

edited_df = edited_df[edited_df["Ticker"].notna() & (edited_df["Ticker"].astype(str).str.strip() != "")]

total_weight = edited_df["Weight (%)"].sum() if len(edited_df) > 0 else 0

if len(edited_df) == 0:
    st.sidebar.error("Your portfolio is empty. Add at least one company.")
elif abs(total_weight - 100.0) > 0.01:
    st.sidebar.warning(f"Weights sum to {total_weight:.1f}%, not 100%. They'll be auto-normalized.")

st.sidebar.divider()
output_currency = st.sidebar.selectbox(
    "Display currency", SUPPORTED_OUTPUT_CURRENCIES, index=0,
    help="All holdings will be converted into this currency before returns and risk metrics are calculated."
)

investment_amount = st.sidebar.number_input(
    f"Total amount invested ({output_currency})",
    min_value=100.0,
    value=100000.0,
    step=1000.0,
    format="%.2f",
    help="This is the amount used to translate percentage returns into currency terms in the ROI Summary tab."
)

benchmark = st.sidebar.selectbox("Benchmark", ["SPY", "QQQ", "DIA", "IWM"], index=0)
start_date = st.sidebar.date_input("Start date", value=pd.to_datetime("2022-01-01"))
end_date = st.sidebar.date_input("End date", value=pd.to_datetime("today"))

run_button = st.sidebar.button("Run Analysis", width='stretch')

# ==============================================================================
# MAIN -- RUN ANALYSIS
# ==============================================================================
if run_button:

    tickers = edited_df["Ticker"].dropna().unique().tolist()

    if len(tickers) == 0 or total_weight == 0:
        st.error("Please add at least one ticker with a non-zero weight before running analysis.")
        st.stop()

    weights = {t: w / total_weight for t, w in zip(edited_df["Ticker"], edited_df["Weight (%)"])}
    company_names = dict(zip(edited_df["Ticker"], edited_df["Company"]))
    native_currency = dict(zip(edited_df["Ticker"], edited_df["Currency"]))

    all_tickers = tickers + [benchmark]

    with st.spinner("Fetching market data..."):
        try:
            raw_data = yf.download(all_tickers, start=start_date, end=end_date)['Close']
        except Exception as e:
            st.error(f"Error fetching data: {e}")
            st.stop()

    if raw_data.empty:
        st.error("No data returned. Check your tickers and date range.")
        st.stop()

    raw_data = raw_data.dropna(how='all')
    valid_cols = [c for c in raw_data.columns if raw_data[c].notna().sum() > 0]
    dropped = [t for t in all_tickers if t not in valid_cols]
    if dropped:
        st.warning(f"No data available for: {', '.join(dropped)}. They were excluded from the analysis.")
    raw_data = raw_data[valid_cols]
    tickers = [t for t in tickers if t in valid_cols]

    if len(tickers) == 0 or benchmark not in valid_cols:
        st.error("Not enough valid data to run the analysis.")
        st.stop()

    benchmark_currency = lookup_currency(benchmark)

    currencies_in_play = set(native_currency.get(t, 'USD') for t in tickers) | {benchmark_currency}
    with st.spinner(f"Converting all holdings to {output_currency}..."):
        data = pd.DataFrame(index=raw_data.index)
        for t in tickers:
            src_ccy = native_currency.get(t, 'USD')
            data[t] = convert_series_to_currency(raw_data[t], src_ccy, output_currency, start_date, end_date)
        data[benchmark] = convert_series_to_currency(raw_data[benchmark], benchmark_currency, output_currency, start_date, end_date)

    if len(currencies_in_play) > 1:
        ccy_list = ", ".join(sorted(currencies_in_play))
        st.info(f"Portfolio spans multiple currencies ({ccy_list}). All figures below are shown in {output_currency}.")

    st.success(f"Fetched data for {len(tickers)} tickers + benchmark ({benchmark})")

    daily_returns = data.pct_change().dropna()
    active_weights = {t: weights[t] for t in tickers}
    weight_sum = sum(active_weights.values())
    active_weights = {t: w / weight_sum for t, w in active_weights.items()}

    daily_returns['portfolio_return'] = sum(daily_returns[t] * active_weights[t] for t in tickers)
    daily_returns.rename(columns={benchmark: 'benchmark_return'}, inplace=True)

    risk_free_annual = 0.03
    risk_free_daily = risk_free_annual / 252
    periods = 252

    port_r = daily_returns['portfolio_return']
    bench_r = daily_returns['benchmark_return']

    def sharpe_ratio(r):
        excess = r - risk_free_daily
        return (excess.mean() / excess.std()) * np.sqrt(periods)

    def sortino_ratio(r):
        excess = r - risk_free_daily
        downside = excess[excess < 0]
        if downside.std() == 0 or len(downside) == 0:
            return np.nan
        return (excess.mean() / downside.std()) * np.sqrt(periods)

    def historical_var(r, confidence):
        return r.quantile(1 - confidence)

    def max_drawdown_series(r):
        cum = (1 + r).cumprod()
        rolling_max = cum.cummax()
        return (cum - rolling_max) / rolling_max

    sharpe = sharpe_ratio(port_r)
    sortino = sortino_ratio(port_r)
    var_95 = historical_var(port_r, 0.95)
    var_99 = historical_var(port_r, 0.99)
    dd_series = max_drawdown_series(port_r)
    mdd = dd_series.min()
    vol = port_r.std() * np.sqrt(periods)

    covariance = np.cov(port_r, bench_r)[0][1]
    benchmark_variance = np.var(bench_r)
    beta = covariance / benchmark_variance

    port_annual_return = port_r.mean() * periods
    bench_annual_return = bench_r.mean() * periods
    expected_return = risk_free_annual + beta * (bench_annual_return - risk_free_annual)
    alpha = port_annual_return - expected_return

    cum_returns = (1 + daily_returns[['portfolio_return', 'benchmark_return']]).cumprod() - 1

    assumed_aum = investment_amount
    portfolio_value = assumed_aum * (1 + cum_returns['portfolio_return'].iloc[-1])
    benchmark_value = assumed_aum * (1 + cum_returns['benchmark_return'].iloc[-1])
    dollar_alpha = portfolio_value - benchmark_value

    sym = currency_symbol(output_currency)

    holding_stats = []
    for t in tickers:
        r = daily_returns[t]
        holding_stats.append({
            "Ticker": t,
            "Company": company_names.get(t, t),
            "Native Ccy": native_currency.get(t, 'USD'),
            "Annualized Return": r.mean() * periods,
            "Annualized Volatility": r.std() * np.sqrt(periods),
            "Weight": active_weights[t]
        })
    holding_df = pd.DataFrame(holding_stats)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Performance", "Risk Analysis", "Portfolio Detail", "ROI Summary", "Suggestions"]
    )

    with tab1:
        st.subheader("Key Metrics")
        col1, col2, col3, col4, col5, col6 = st.columns(6)
        col1.metric("Sharpe Ratio", f"{sharpe:.2f}")
        col2.metric("Sortino Ratio", f"{sortino:.2f}" if not np.isnan(sortino) else "N/A")
        col3.metric("Alpha (Annual)", f"{alpha*100:.2f}%")
        col4.metric("Beta", f"{beta:.2f}")
        col5.metric("Max Drawdown", f"{mdd*100:.2f}%")
        col6.metric("Volatility (Annual)", f"{vol*100:.2f}%")

        st.markdown(f"### Cumulative Return: Portfolio vs. Benchmark (in {output_currency})")
        fig_cum = go.Figure()
        fig_cum.add_trace(go.Scatter(
            x=cum_returns.index, y=cum_returns['portfolio_return'],
            name='Portfolio', line=dict(color='#4C9AFF', width=2.5)
        ))
        fig_cum.add_trace(go.Scatter(
            x=cum_returns.index, y=cum_returns['benchmark_return'],
            name=benchmark, line=dict(color='#8b93a7', width=2, dash='dot')
        ))
        fig_cum.update_layout(
            yaxis_tickformat='.1%', template='plotly_dark', height=450,
            margin=dict(t=20, b=20, l=20, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_cum, width='stretch')

    with tab2:
        st.subheader("Value at Risk")
        vcol1, vcol2 = st.columns(2)
        vcol1.metric("VaR 95%", f"{var_95*100:.2f}%")
        vcol2.metric("VaR 99%", f"{var_99*100:.2f}%")

        st.markdown("### Drawdown (Underwater Curve)")
        fig_dd = go.Figure()
        fig_dd.add_trace(go.Scatter(
            x=dd_series.index, y=dd_series, fill='tozeroy',
            line=dict(color='#FF5C5C', width=1.5), fillcolor='rgba(255,92,92,0.3)'
        ))
        fig_dd.update_layout(
            yaxis_tickformat='.1%', template='plotly_dark', height=350,
            margin=dict(t=20, b=20, l=20, r=20)
        )
        st.plotly_chart(fig_dd, width='stretch')

        st.markdown("### Risk-Return by Holding")
        fig_scatter = go.Figure()
        fig_scatter.add_trace(go.Scatter(
            x=holding_df['Annualized Volatility'], y=holding_df['Annualized Return'],
            mode='markers+text', text=holding_df['Ticker'], textposition='top center',
            marker=dict(
                size=holding_df['Weight'] * 100,
                sizemode='area',
                sizeref=2. * max(holding_df['Weight'] * 100, default=1) / (40. ** 2),
                sizemin=8, color=holding_df['Annualized Return'],
                colorscale='Blues', showscale=False, line=dict(width=1, color='white')
            )
        ))
        fig_scatter.update_layout(
            xaxis_title='Annualized Volatility', yaxis_title='Annualized Return',
            xaxis_tickformat='.0%', yaxis_tickformat='.0%',
            template='plotly_dark', height=450,
            margin=dict(t=20, b=20, l=20, r=20)
        )
        st.plotly_chart(fig_scatter, width='stretch')

    with tab3:
        st.subheader("Your Portfolio")
        display_df = edited_df.copy()
        display_df["Weight (%)"] = (display_df["Weight (%)"] / total_weight * 100).round(2)
        st.dataframe(display_df, width='stretch', hide_index=True)

        st.subheader(f"Per-Holding Statistics (returns computed in {output_currency})")
        holding_display = holding_df.copy()
        holding_display['Annualized Return'] = (holding_display['Annualized Return'] * 100).round(2).astype(str) + '%'
        holding_display['Annualized Volatility'] = (holding_display['Annualized Volatility'] * 100).round(2).astype(str) + '%'
        holding_display['Weight'] = (holding_display['Weight'] * 100).round(2).astype(str) + '%'
        st.dataframe(holding_display, width='stretch', hide_index=True)

    with tab4:
        st.subheader(f"Value Impact (Amount Invested: {sym}{assumed_aum:,.0f})")
        rcol1, rcol2, rcol3 = st.columns(3)
        rcol1.metric("Portfolio Value", f"{sym}{portfolio_value:,.0f}")
        rcol2.metric("Benchmark Value", f"{sym}{benchmark_value:,.0f}")
        rcol3.metric(
            "Currency Alpha vs. Benchmark",
            f"{sym}{dollar_alpha:,.0f}",
            delta=f"{(dollar_alpha/assumed_aum)*100:.2f}% of invested amount"
        )

        st.markdown("### Summary")
        outcome = "outperformed" if dollar_alpha > 0 else "underperformed"
        st.markdown(
            f"Over the selected period, this portfolio **{outcome}** the {benchmark} benchmark "
            f"by **{sym}{abs(dollar_alpha):,.0f}** on a **{sym}{assumed_aum:,.0f}** investment "
            f"(all figures in **{output_currency}**), generating an annualized alpha of "
            f"**{alpha*100:.2f}%** at a portfolio beta of **{beta:.2f}**."
        )

    with tab5:
        st.subheader("Portfolio Insights")
        st.markdown(
            "<p style='color:#8b93a7; font-size:14px;'>"
            "Automated observations based on the risk and performance metrics calculated above. "
            "These are informational, not investment advice."
            "</p>",
            unsafe_allow_html=True
        )
        suggestions = generate_suggestions(sharpe, sortino, beta, alpha, mdd, var_95, holding_df)
        if suggestions:
            for level, text in suggestions:
                if level == "positive":
                    st.success(text)
                elif level == "warning":
                    st.warning(text)
                else:
                    st.info(text)
        else:
            st.info("No notable flags at this time.")

else:
    st.info("Search for companies in the sidebar, build your portfolio, set your invested amount and display currency, then click Run Analysis to get started.")