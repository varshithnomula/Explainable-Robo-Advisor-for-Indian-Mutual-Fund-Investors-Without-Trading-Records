from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
DB_PATH = DATA / "funds.db"            # REAL data only (written by roboin.ingest)
SIM_DB_PATH = DATA / "simulated.db"    # simulated data only (written by roboin.simulate)

# Annual risk-free proxy used for Sharpe/Sortino and for cash-like holdings.
# Replace with a T-bill / repo-linked series if you have one.
RF = 0.065

SIMULATED_BANNER = "SIMULATED DATA - NOT REAL INDIAN FUNDS. Results only test the code, not the market."
