import yfinance as yf
import os
import pandas as pd

os.makedirs("data/raw", exist_ok=True)

print("\n" + "="*70)
print("DOWNLOADING STOCK DATA FROM YAHOO FINANCE")
print("="*70)

tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "META", "NVDA"]

for i, t in enumerate(tickers, start=1):
    print(f"\n[{i}/{len(tickers)}] Downloading {t} ...")
    print("      Period: 2016-01-01 to 2024-01-01")
    print("      Waiting...")
    try:
        df = yf.download(t, start="2016-01-01", end="2024-01-01", progress=False)
        df.to_csv(f"data/raw/{t}.csv")
        print(f"      ✓ Success! Downloaded {len(df)} trading days")
    except Exception as e:
        print(f"      ✗ Error: {e}")


# ============================================================
# VERIFY DOWNLOADS
# ============================================================
print("\n" + "="*70)
print("VERIFICATION")
print("="*70)

try:
    aapl_check = pd.read_csv("data/raw/AAPL.csv", index_col=0)
    msft_check = pd.read_csv("data/raw/MSFT.csv", index_col=0)

    print(f"\n✓ AAPL data: {len(aapl_check)} rows, {aapl_check.shape[1]} columns")
    print(f"  Columns: {', '.join(aapl_check.columns.tolist())}")
    print(f"  Date range: {aapl_check.index[0]} to {aapl_check.index[-1]}")

    print(f"\n✓ MSFT data: {len(msft_check)} rows, {msft_check.shape[1]} columns")
    print(f"  Columns: {', '.join(msft_check.columns.tolist())}")
    print(f"  Date range: {msft_check.index[0]} to {msft_check.index[-1]}")

    print("\n" + "="*70)
    print("✓ DATA DOWNLOAD COMPLETE!")
    print("="*70)
    print("\nNext step: Run 2_train_baseline.py")

except Exception as e:
    print(f"\n✗ Verification failed: {e}")
