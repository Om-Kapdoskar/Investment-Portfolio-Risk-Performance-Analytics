# fetch_factors.py
import pandas as pd
import requests
import zipfile
import io

# Ken French's data library — 5-factor model + momentum
url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"

response = requests.get(url)
z = zipfile.ZipFile(io.BytesIO(response.content))
filename = z.namelist()[0]

with z.open(filename) as f:
    # Skip header rows — this file has some junk text before the actual data starts
    df = pd.read_csv(f, skiprows=4)

df.columns = ['date', 'mkt_rf', 'smb', 'hml', 'rf']
df = df[df['date'].astype(str).str.len() == 8]  # filter out footer text rows
df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')

# Convert from percentage points to decimals (Fama-French data is in % like 0.53 = 0.53%)
for col in ['mkt_rf', 'smb', 'hml', 'rf']:
    df[col] = df[col].astype(float) / 100

df = df[df['date'] >= '2022-01-01']
df.to_csv('factor_data.csv', index=False)
print(df.tail())