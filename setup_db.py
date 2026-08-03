# setup_db.py
import sqlite3

conn = sqlite3.connect('portfolio_analytics.db')
cursor = conn.cursor()

# Dimension: ticker metadata
cursor.execute('''
CREATE TABLE IF NOT EXISTS dim_ticker (
    ticker TEXT PRIMARY KEY,
    name TEXT,
    sector TEXT,
    asset_class TEXT
)
''')

# Fact: raw prices
cursor.execute('''
CREATE TABLE IF NOT EXISTS fact_prices (
    ticker TEXT,
    date TEXT,
    close REAL,
    PRIMARY KEY (ticker, date)
)
''')

# Fact: daily returns (portfolio + benchmark + individual holdings)
cursor.execute('''
CREATE TABLE IF NOT EXISTS fact_daily_returns (
    date TEXT PRIMARY KEY,
    portfolio_return REAL,
    benchmark_return REAL
)
''')

# Mart: risk metrics (populated later, in step 5)
cursor.execute('''
CREATE TABLE IF NOT EXISTS mart_risk_metrics (
    date TEXT,
    sharpe_ratio REAL,
    sortino_ratio REAL,
    var_95 REAL,
    var_99 REAL,
    max_drawdown REAL,
    volatility_annualized REAL,
    PRIMARY KEY (date)
)
''')

# Pipeline log — this is what makes it a "real" pipeline, not a script
cursor.execute('''
CREATE TABLE IF NOT EXISTS pipeline_log (
    run_timestamp TEXT,
    step_name TEXT,
    status TEXT,
    rows_affected INTEGER,
    error_message TEXT
)
''')

conn.commit()
conn.close()
print("Database schema created.")