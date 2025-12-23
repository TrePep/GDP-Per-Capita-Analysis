
from __future__ import annotations
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "Data"
SRC = DATA_DIR / "infrastructure_spending_pct_gdp.csv"
OUT = DATA_DIR / "infrastructure_pct_gdp_wide.csv"


def main():
    df = pd.read_csv(SRC)
    # Keep only the country, year, and pct columns
    df = df[["country", "year", "pct_gdp_infra_spending"]].copy()
    # Some CSVs may read 'year' as object; ensure integer for sorting
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["year"]).copy()
    # Pivot: rows -> country, columns -> year
    wide = df.pivot_table(index="country", columns="year", values="pct_gdp_infra_spending", aggfunc="first")
    # Sort year columns ascending
    wide = wide.reindex(sorted(wide.columns), axis=1)
    # Optionally round percentages to 3 decimals for readability
    wide = wide.round(3)
    # Reset index so 'country' becomes a column
    wide = wide.reset_index()
    # Save
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    wide.to_csv(OUT, index=False)
    print(f"Saved wide percent-of-GDP table to: {OUT}")


if __name__ == "__main__":
    main()
